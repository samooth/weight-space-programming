"""Post-process generated lab HTML so its UI is in Spanish.

Only visible text nodes and UI attributes are translated; embedded JSON data
and JavaScript identifiers are left untouched.
"""

from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABS = HERE / "labs"

TEXT = {
    "Tensors": "Tensores",
    "Selection": "Selección",
    "Heatmap": "Mapa de calor",
    "Spectrum": "Espectro",
    "Histogram": "Histograma",
    "Edited": "Editado",
    "View JSON": "Ver JSON",
    "Manifest": "Manifiesto",
    "What the LLM sees": "Lo que ve el LLM",
    "Copy": "Copiar",
    "Inputs": "Entradas",
    "Behavior": "Comportamiento",
    "Model": "Modelo",
    "Verification": "Verificación",
    "Export view JSON": "Exportar vista JSON",
    "Export all JSON": "Exportar todo JSON",
    "Notes": "Notas",
    "A/B comparison": "Comparación A/B",
    "Jacobian space": "Espacio Jacobiano",
    "Attention": "Atención",
    "Activations": "Activaciones",
    "Logit lens": "Lente de logits",
    "Ablations": "Ablaciones",
    "Weights": "Pesos",
}
ATTRS = {
    "placeholder": {
        "layer, head, weight…": "capa, cabeza, peso…",
        "tensor": "tensor",
    },
    "title": {
        "Zoom out": "Alejar",
        "Zoom in": "Acercar",
        "Reset zoom": "Ajustar",
    },
    "aria-label": {
        "Attention head": "Cabeza de atención",
        "Probe inputs": "Entradas de la sonda",
    },
}


def localize(html: str) -> str:
    html = html.replace('lang="en"', 'lang="es"', 1)
    for english, spanish in TEXT.items():
        html = re.sub(r"(>)\s*" + re.escape(english) + r"\s*(<)", r"\1" + spanish + r"\2", html)
    for attr, mapping in ATTRS.items():
        for english, spanish in mapping.items():
            html = html.replace(f'{attr}="{english}"', f'{attr}="{spanish}"')
    return html


def main() -> int:
    count = 0
    for path in sorted(LABS.glob("*.html")):
        before = path.read_text(encoding="utf-8")
        after = localize(before)
        if after != before:
            path.write_text(after, encoding="utf-8")
            count += 1
    print(f"localized {count} lab pages")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
