# Laboratorios

Estos HTML son generados por `wsp explore` y se versionan para uso offline.

Regenerar todos:

```bash
cd tools
python -m wsp explore examples/tiny_mlp.json --out ../tutorial/labs/tiny_mlp_explore.html --title "Laboratorio: tiny_mlp"
python -m wsp explore examples/tiny_mlp.json --compare examples/tiny_mlp_edited.json --out ../tutorial/labs/tiny_mlp_compare.html --title "Laboratorio: base vs editado"
```

Ver `../PLAN.md` para la lista completa.
