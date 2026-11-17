"""WSP-Bench task runner (scripted baseline).

A *task* is a small, reproducible experiment over local weight bundles. The
runner executes a deterministic "scripted" baseline (diff / edit / probe),
scores it against declared expectations and writes an artifact-complete record.

The runner never trains, never executes user code and never downloads models.
Hidden checks keep their expected value out of the exported record unless
``--reveal-hidden`` is passed, which reduces evaluation leakage.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import __version__
from .diff import diff_bundles
from .errors import WspError
from .io import load_bundle
from .probe import probe_bundle
from .util import to_jsonable, utc_now

KINDS = ("diff", "probe", "edit")


@dataclass
class BenchCheck:
    """One expectation to verify in a trial."""

    name: str
    expected: Any
    hidden: bool = False


@dataclass
class BenchTask:
    """A single benchmark task."""

    id: str
    kind: str
    base: str
    twin: Optional[str] = None
    input: Optional[Sequence[Any]] = None
    operator: Optional[str] = None
    parameters: Dict[str, Any] = field(default_factory=dict)
    checks: List[BenchCheck] = field(default_factory=list)
    budget: Dict[str, Any] = field(default_factory=dict)
    description: str = ""
    hidden: bool = False


def builtin_tasks(examples: Optional[Path] = None) -> List[BenchTask]:
    """Return the built-in read/probe suite over the tiny example models."""

    root = examples or (Path(__file__).resolve().parent.parent / "examples")
    base = str(root / "tiny_mlp.json")
    twin = str(root / "tiny_mlp_edited.json")
    return [
        BenchTask(
            id="read-changed-tensor",
            kind="diff",
            base=base,
            twin=twin,
            description="Locate the tensor changed by the contrafactual twin.",
            checks=[BenchCheck("changed_tensor", "layer1.weight")],
            budget={"max_elements": 1_000_000},
        ),
        BenchTask(
            id="read-changed-count",
            kind="diff",
            base=base,
            twin=twin,
            description="Measure how many parameters changed.",
            checks=[BenchCheck("changed_params", 3)],
            budget={"max_elements": 1_000_000},
        ),
        BenchTask(
            id="probe-base-behavior",
            kind="probe",
            base=base,
            input=[1.0, 0.0, -1.0],
            description="Run a bounded forward pass over the base model.",
            checks=[
                BenchCheck("predicted_label", "0"),
                BenchCheck("output_dim", 2),
                BenchCheck("passes_used", 1),
            ],
            budget={"max_tokens": 1, "top_k": 2, "max_passes": 1},
        ),
        BenchTask(
            id="probe-twin-behavior",
            kind="probe",
            base=twin,
            input=[1.0, 0.0, -1.0],
            description="Run a bounded forward pass over the edited twin.",
            checks=[BenchCheck("output_dim", 2), BenchCheck("passes_used", 1)],
            budget={"max_tokens": 1, "top_k": 2, "max_passes": 1},
        ),
    ]


def _parse_check(raw: Any) -> BenchCheck:
    if isinstance(raw, str):
        return BenchCheck(raw, None)
    if not isinstance(raw, dict) or "name" not in raw:
        raise WspError(f"invalid check: {raw!r}")
    return BenchCheck(
        name=str(raw["name"]),
        expected=raw.get("expected"),
        hidden=bool(raw.get("hidden", False)),
    )


def parse_tasks(raw: Any, root: Optional[Path] = None) -> List[BenchTask]:
    """Parse a task suite from a JSON-compatible value."""

    if isinstance(raw, dict):
        items = raw.get("tasks")
    else:
        items = raw
    if not isinstance(items, list) or not items:
        raise WspError("task suite must contain a non-empty 'tasks' list")

    tasks: List[BenchTask] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise WspError(f"task {index} must be an object")
        task_id = str(item.get("id") or f"task-{index + 1}")
        kind = str(item.get("kind", "diff")).lower()
        if kind not in KINDS:
            raise WspError(f"task {task_id}: unknown kind {kind!r}")
        base = item.get("base")
        if not isinstance(base, str) or not base:
            raise WspError(f"task {task_id}: 'base' path is required")

        def _resolve(value: Any) -> str:
            text = str(value)
            if root is not None:
                candidate = (root / text).expanduser()
                if candidate.exists():
                    return str(candidate)
            return text

        checks = item.get("checks", [])
        if not isinstance(checks, list):
            raise WspError(f"task {task_id}: 'checks' must be a list")
        tasks.append(
            BenchTask(
                id=task_id,
                kind=kind,
                base=_resolve(base),
                twin=_resolve(item["twin"]) if item.get("twin") else None,
                input=item.get("input"),
                operator=str(item["operator"]) if item.get("operator") else None,
                parameters=dict(item.get("parameters") or {}),
                checks=[_parse_check(check) for check in checks],
                budget=dict(item.get("budget") or {}),
                description=str(item.get("description", "")),
                hidden=bool(item.get("hidden", False)),
            )
        )
    return tasks


def _observe(task: BenchTask) -> Dict[str, Any]:
    """Run the scripted baseline for one task and return observations."""

    base = load_bundle(task.base)
    observations: Dict[str, Any] = {
        "base_fingerprint": base.fingerprint(),
        "base_parameters": base.total_parameters,
    }

    if task.kind == "diff":
        if not task.twin:
            raise WspError(f"task {task.id}: diff tasks need a 'twin'")
        twin = load_bundle(task.twin)
        report = diff_bundles(base, twin)
        observations["twin_fingerprint"] = twin.fingerprint()
        summary = report.summary
        observations["changed_params"] = int(summary.get("changed_params", 0))
        top = summary.get("top_tensors", [])
        changed = []
        for entry in top:
            if isinstance(entry, dict):
                count = int(entry.get("changed_params", 0))
                if count > 0:
                    changed.append({"name": entry.get("name"), "changed_params": count})
        observations["changed_tensors"] = [item["name"] for item in changed]
        observations["changed_tensor"] = changed[0]["name"] if changed else None

    elif task.kind == "probe":
        if task.input is None:
            raise WspError(f"task {task.id}: probe tasks need an 'input'")
        top_k = int(task.budget.get("top_k", 5))
        result = probe_bundle(
            base,
            task.input,
            top_k=top_k,
            capture=["behavior"],
            use_cache=False,
            max_passes=task.budget.get("max_passes"),
        )
        observations["passes_used"] = int(result.budget_used.get("passes", 0))
        observations["tokens_used"] = int(result.budget_used.get("tokens", 0))
        behavior = result.behavior
        observations["predicted"] = int(behavior["predicted"])
        observations["predicted_label"] = str(behavior["predicted_label"])
        observations["entropy"] = float(behavior["entropy"])
        observations["margin"] = float(behavior["margin"])
        observations["output_dim"] = len(result.logits)

    elif task.kind == "edit":
        # Edit tasks verify that the requested operator is available by applying
        # it through the public API with the declared parameters.
        from .edit import graft, merge, project_out, prune, rank1, scale

        op = task.operator or ""
        twin = load_bundle(task.twin) if task.twin else None
        import numpy as np

        if op == "scale":
            result = scale(
                base,
                str(task.parameters.get("tensor")),
                factor=float(task.parameters.get("factor", 1.0)),
                indices=task.parameters.get("indices"),
                axis=str(task.parameters.get("axis", "rows")),
            )
        elif op == "prune":
            result = prune(
                base,
                str(task.parameters.get("tensor")),
                fraction=float(task.parameters.get("fraction", 0.1)),
            )
        elif op == "project_out":
            direction = np.asarray(task.parameters.get("direction", []), dtype=float)
            result = project_out(
                base,
                str(task.parameters.get("tensor")),
                direction,
                axis=str(task.parameters.get("axis", "output")),
            )
        elif op == "rank1":
            result = rank1(
                base,
                str(task.parameters.get("tensor")),
                np.asarray(task.parameters.get("u", []), dtype=float),
                np.asarray(task.parameters.get("v", []), dtype=float),
                strength=float(task.parameters.get("strength", 1.0)),
            )
        elif op == "merge":
            if twin is None:
                raise WspError(f"task {task.id}: merge needs 'twin'")
            result = merge(
                base,
                twin,
                alpha=float(task.parameters.get("alpha", 0.5)),
                mode=str(task.parameters.get("mode", "interpolate")),
            )
        elif op == "graft":
            if twin is None:
                raise WspError(f"task {task.id}: graft needs 'twin'")
            tensors = task.parameters.get("tensors") or []
            if isinstance(tensors, str):
                tensors = [tensors]
            result = graft(base, twin, list(tensors))
        else:
            raise WspError(f"task {task.id}: unknown operator {op!r}")
        observations["result_fingerprint"] = result.result.fingerprint()
        observations["total_changed_params"] = int(result.manifest.get("total_changed_params", 0))

    return observations


def run_task(task: BenchTask, *, reveal_hidden: bool = False) -> Dict[str, Any]:
    """Run one task and return an artifact-complete trial record."""

    started = time.monotonic()
    record: Dict[str, Any] = {
        "task_id": task.id,
        "kind": task.kind,
        "description": task.description,
        "status": "pass",
        "hidden": task.hidden,
        "budget": task.budget,
        "checks": [],
        "observations": {},
        "created_utc": utc_now(),
        "tool_version": __version__,
        "verification": {"status": "scripted_baseline"},
    }
    try:
        observations = _observe(task)
        record["observations"] = to_jsonable(observations)
        for check in task.checks:
            actual = observations.get(check.name)
            passed = actual == check.expected if check.expected is not None else actual is not None
            entry: Dict[str, Any] = {
                "name": check.name,
                "passed": bool(passed),
                "hidden": check.hidden or task.hidden,
            }
            if not entry["hidden"] or reveal_hidden:
                entry["expected"] = to_jsonable(check.expected)
                entry["actual"] = to_jsonable(actual)
            record["checks"].append(entry)
        if not all(check["passed"] for check in record["checks"]):
            record["status"] = "fail"
    except Exception as exc:  # a failing task must not abort the whole suite
        record["status"] = "error"
        record["error"] = str(exc)
        for check in task.checks:
            entry = {"name": check.name, "passed": False, "hidden": check.hidden or task.hidden}
            if not entry["hidden"] or reveal_hidden:
                entry["expected"] = to_jsonable(check.expected)
                entry["actual"] = None
            record["checks"].append(entry)
    record["duration_ms"] = int((time.monotonic() - started) * 1000)
    total = len(record["checks"])
    passed = sum(1 for check in record["checks"] if check["passed"])
    record["score"] = float(passed / total) if total else 0.0
    return to_jsonable(record)


def run_suite(tasks: Sequence[BenchTask], *, reveal_hidden: bool = False) -> Dict[str, Any]:
    """Run all tasks and return a suite-level record."""

    trials = [run_task(task, reveal_hidden=reveal_hidden) for task in tasks]
    total_checks = sum(len(trial["checks"]) for trial in trials)
    passed_checks = sum(
        1 for trial in trials for check in trial["checks"] if check["passed"]
    )
    return to_jsonable(
        {
            "tool": "wsp-bench",
            "version": __version__,
            "created_utc": utc_now(),
            "summary": {
                "tasks": len(trials),
                "passed": sum(1 for t in trials if t["status"] == "pass"),
                "failed": sum(1 for t in trials if t["status"] == "fail"),
                "errors": sum(1 for t in trials if t["status"] == "error"),
                "checks": total_checks,
                "checks_passed": passed_checks,
                "score": float(passed_checks / total_checks) if total_checks else 0.0,
            },
            "trials": trials,
        }
    )


def format_bench_text(report: Dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        f"bench: {summary['passed']}/{summary['tasks']} tasks passed",
        f"score {summary['score']:.0%} ({summary['checks_passed']}/{summary['checks']} checks)",
    ]
    for trial in report["trials"]:
        mark = "PASS" if trial["status"] == "pass" else trial["status"].upper()
        lines.append(f"  [{mark}] {trial['task_id']}")
        for check in trial["checks"]:
            if not check["passed"]:
                detail = " (hidden)" if check.get("hidden") else ""
                lines.append(f"      - {check['name']}{detail}")
    return "\n".join(lines)