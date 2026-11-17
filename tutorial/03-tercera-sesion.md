# Tercera sesión: controles y baselines

*“No confíes en el diff. Un cambio local no es una explicación.”*

Versión interactiva: [sessions/03-controles.html](sessions/03-controles.html).

## Objetivo

Aprender a distinguir un efecto estructural de un artefacto. Tres controles mínimos:

1. **Aleatorio** — el mismo operador con parámetros sin sentido.
2. **Permutación** — repetir con pesos permutados.
3. **Baseline solo-output** — un edit trivial de salida.

Si tu edit no se distingue del aleatorio, no tienes evidencia.

## Comandos

```bash
# Baseline: anular layer2.bias
python -m wsp edit examples/tiny_mlp.json --op scale \
  --tensor layer2.bias --factor 0.0 --out artifacts/tiny_mlp_baseline.npz
python -m wsp diff examples/tiny_mlp.json artifacts/tiny_mlp_baseline.npz

# Operadores
python -m wsp edit examples/tiny_mlp.json --op project_out \
  --tensor layer1.weight --direction artifacts/d.txt --axis output --out artifacts/projected.npz
python -m wsp edit examples/tiny_mlp.json --op rank1 \
  --tensor layer1.weight --u artifacts/u.txt --v artifacts/v.txt --strength 0.5 --out artifacts/rank1.npz
python -m wsp merge examples/tiny_mlp.json examples/tiny_mlp_edited.json --alpha 0.5 --out artifacts/merged.npz
python -m wsp graft examples/tiny_mlp.json examples/tiny_mlp_edited.json \
  --tensors layer2.bias --out artifacts/grafted.npz
```

## Predicción antes de revelar

¿Qué control separa estructura de artefacto? Respuesta: la permutación.

## Checkpoint

- ¿Aplicaste al menos un control?
- ¿Tu edit supera el baseline?
- ¿El manifiesto sigue en `verification.status = not_run`?

Recuerda: `wsp audit` puede verificar huella, límites y valores finitos, pero **no** sustituye la evaluación conductual.
