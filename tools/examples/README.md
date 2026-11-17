# Examples

The example weights are tiny, synthetic, and safe to modify.

From the `tools/` directory:

```bash
# Describe the bundle and its tensors.
python -m wsp manifest examples/tiny_mlp.json

# Activation-free statistics.
python -m wsp inspect examples/tiny_mlp.json

# A compact card view for an LLM context window.
python -m wsp render examples/tiny_mlp.json --mode cards --budget 2000

# The full values (tiny model, so this fits).
python -m wsp render examples/tiny_mlp.json --mode full --budget 4000

# Semantic diff between the base and the edited twin.
python -m wsp diff examples/tiny_mlp.json examples/tiny_mlp_edited.json

# A self-contained human-readable HTML report.
python -m wsp report examples/tiny_mlp.json --out artifacts/tiny_mlp.html

# An offline interactive explorer, with an optional edited twin.
python -m wsp explore examples/tiny_mlp.json --out artifacts/tiny_mlp_explore.html
python -m wsp explore examples/tiny_mlp.json \
  --compare examples/tiny_mlp_edited.json \
  --out artifacts/tiny_mlp_compare.html

# Remove a direction from layer1.weight (4 output rows, so the vector has length 4).
printf '1 0 0 0\n' > artifacts/direction.txt
python -m wsp edit examples/tiny_mlp.json \
  --op project_out \
  --tensor layer1.weight \
  --direction artifacts/direction.txt \
  --out artifacts/tiny_mlp_projected.npz

# Merge the base with the edited twin.
python -m wsp merge examples/tiny_mlp.json examples/tiny_mlp_edited.json \
  --alpha 0.5 --out artifacts/tiny_mlp_merged.npz
```

The `.npz` outputs can be inspected with the same commands:

```bash
python -m wsp inspect artifacts/tiny_mlp_projected.npz
python -m wsp diff examples/tiny_mlp.json artifacts/tiny_mlp_projected.npz
```
