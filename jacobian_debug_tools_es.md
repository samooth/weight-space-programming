# Kit de Herramientas para Depuración del Espacio Jacobian (J-Space)

## Guía Centrada en el Humano para Inspeccionar, Visualizar y Depurar Matrices Jacobianas en Sistemas de IA

---

## 1. Espectrograma Jacobiano (Rastreador SVD por Capas)

Un panel de control en tiempo real que muestra las distribuciones de valores singulares de las Jacobianas por capa a medida que se alimentan muestras.

**Qué revela:**
- Qué capas están "comprimiendo" información (Jacobianas de bajo rango) frente a las que la preservan (rango completo).
- Un colapso espectral súbito indica gradientes que desaparecen o colapso de modos.

**Implementación:**
- Usar `torch.autograd.functional.jacobian()` o iteración de potencia para capas grandes.
- Graficar los valores singulares top-k como un mapa de calor a través de capas y lotes.

**Uso:**
Ejecutar durante el entrenamiento o la inferencia sobre un lote de validación. Observar capas donde el valor singular dominante predomina — esto indica que la capa es efectivamente unidimensional.

---

## 2. Sonda de Perturbación (Explorador de Entradas Interactivo)

Una interfaz donde haces clic sobre una entrada (imagen, embedding de texto o característica tabular) y ves el delta de salida inducido por la Jacobiana en tiempo real.

**Qué revela:**
- Aproximaciones lineales locales del comportamiento del modelo.
- "Si muevo este píxel, estos logits se mueven."

**Implementación:**
- Calcular $\mathbf{J} \cdot \delta\mathbf{x}$ para $\delta\mathbf{x}$ controlado por el usuario.
- Superponer como flechas o mapas de calor sobre la entrada. Para imágenes, mostrar el mapa de saliencia Jacobiano.

**Uso:**
Clic y arrastrar sobre una dimensión de entrada. El panel de salida se actualiza al instante, mostrando predicciones de primer orden exactas del comportamiento del modelo.

---

## 3. Trazador de Trayectorias Jacobianas

Rastrea cómo evoluciona la matriz Jacobiana en un punto de prueba fijo durante el entrenamiento.

**Qué revela:**
- Si el modelo converge hacia una linealización local estable u oscila de forma caótica.
- Patologías como la "explosión Jacobiana" durante el entrenamiento se vuelven visibles.

**Implementación:**
- Almacenar los autovalores principales o normas de Frobenius en cada punto de control.
- Graficar como serie temporal o trayectoria 3D (t-SNE/UMAP de Jacobianas aplanadas a través de épocas).

**Uso:**
Seleccionar un ejemplo de prueba canónico (por ejemplo, el dígito "5" de MNIST). Rastrear su Jacobiana desde la inicialización hasta la convergencia. Un modelo saludable muestra una convergencia suave hacia una Jacobiana estable de bajo rango.

---

## 4. Brújula de Direcciones Adversarias

Encuentra y visualiza los autovectores principales de $\mathbf{J}^T\mathbf{J}$ (las direcciones de máxima sensibilidad de salida).

**Qué revela:**
- Los "puntos débiles" del modelo — perturbaciones de entrada que causan el máximo cambio con el mínimo esfuerzo.
- Estas son las direcciones adversarias naturales.

**Implementación:**
- Iteración de potencia sobre $\mathbf{J}^T\mathbf{J}$ en puntos de muestra.
- Mostrar como imágenes de perturbación o deltas de características ordenados.

**Uso:**
Apuntar a cualquier entrada. La brújula muestra flechas indicando las direcciones más sensibles. La longitud de la flecha es proporcional al valor singular.

---

## 5. Diff Jacobiano entre Modelos

Compara las Jacobianas de dos modelos (por ejemplo, maestro vs. alumno, o pre/post ajuste fino) sobre la misma entrada.

**Qué revela:**
- Dónde falló la destilación, o qué rompió el ajuste fino.
- Una alta divergencia en J-space significa que los modelos se comportan diferente a nivel local aunque la precisión global sea similar.

**Implementación:**
- Calcular la norma de Frobenius o similitud coseno entre Jacobianas aplanadas capa por capa.

**Uso:**
Cargar dos puntos de control del modelo. Alimentar entradas idénticas. La herramienta diff resalta capas donde la linealización local cambió significativamente.

---

## 6. Mapeador de Puntos Críticos

Encuentra entradas donde el rango de la Jacobiana cae (determinante ≈ 0) — estos son pliegues, cúspides o fronteras de decisión en la variedad del modelo.

**Qué revela:**
- Debilidades estructurales en la capacidad representativa del modelo.
- Cerca de Jacobianas singulares, el modelo no puede invertir o distinguir entradas de forma fiable.

**Implementación:**
- Optimizar entradas para minimizar $\det(\mathbf{J}^T\mathbf{J})$ o el valor singular más pequeño.
- Visualizar estas entradas críticas.

**Uso:**
Ejecutar un bucle de optimización que busque entradas que lleven el valor singular más pequeño a cero. Estas entradas son los "puntos ciegos" del modelo.

---

## 7. Inspector de Cadena Jacobiana (para Redes Profundas)

Descompone la Jacobiana completa de la red en contribuciones por capa usando la regla de la cadena.

**Qué revela:**
- Qué capa es responsable de las patologías de gradiente.
- ¿Es la primera capa la que mata la señal, o es la última capa la inestable?

**Implementación:**
- $\mathbf{J}_{net} = \mathbf{J}_L \cdot \mathbf{J}_{L-1} \cdots \mathbf{J}_1$
- Visualizar la norma y el número de condición de cada $\mathbf{J}_i$ por separado.

**Uso:**
Cuando los gradientes desaparecen, inspeccionar la cadena. El inspector muestra un gráfico de barras de las normas Jacobianas por capa. El culpable es la capa donde la norma cae órdenes de magnitud.

---

## 8. Visor del Espacio Tangente de la Variedad de Entradas

Para un lote de entradas similares, calcula la Jacobiana en cada una y las proyecta en una base compartida.

**Qué revela:**
- Si el modelo trata una clase de entradas como una variedad suave (espacios tangentes consistentes) o como fragmentos desconectados.

**Implementación:**
- PCA sobre Jacobianas aplanadas de una clase.
- Si las primeras 2-3 componentes explican la varianza, el modelo ha aprendido una estructura tangente coherente.

**Uso:**
Seleccionar una clase (por ejemplo, todos los "gatos" en ImageNet). Ver el fibrado tangente. Un modelo bien estructurado muestra espacios tangentes agrupados y de baja dimensión.

---

## 9. Importancia de Características basada en Jacobianas (Alternativa Local a LIME)

En lugar de perturbar globalmente, usa $\mathbf{J}$ para dar una importancia exacta de características locales sin muestreo.

**Qué revela:**
- Atribución precisa de primer orden.
- Más fiel que la saliencia por gradiente porque tiene en cuenta las interacciones entre características mediante los términos fuera de la diagonal.

**Implementación:**
- Para la clase de salida $k$, graficar $|\mathbf{J}_{k,:}|$ como un vector de importancia de características.

**Uso:**
Para cualquier predicción, generar un mapa exacto de importancia de características en un único pase forward+backward. No requiere muestreo Monte Carlo.

---

## 10. Navegador en Tiempo Real del J-Space (El "Macroscopio")

Una GUI unificada que combina todo lo anterior: seleccionar una capa, desplazarse sobre el espacio de entrada, ver gráficos espectrales, vectores de perturbación e historial de trayectorias en una sola vista.

**Stack recomendado:**
- Hooks de PyTorch → JAX para computación rápida de Jacobianas → Plotly/Dash para interactividad → Exportación ONNX para comparación entre modelos.

**Uso:**
Este es el panel de control maestro. Todas las demás herramientas alimentan a este. El operador puede hacer zoom desde estadísticas globales del modelo hasta pares individuales de sensibilidad entrada-salida.

---

## Stack de Implementación Recomendado

| Componente | Herramienta |
|------------|-------------|
| Computación Jacobiana | JAX (`jax.jacfwd`, `jax.jacrev`), PyTorch (`torch.autograd.functional.jacobian`) |
| SVD / Análisis de autovalores | SciPy, JAX (`jax.numpy.linalg.svd`) |
| Visualización | Plotly, Dash, Bokeh, o WebGL personalizado |
| UI en tiempo real | Streamlit, Gradio, o React + FastAPI |
| Almacenamiento | HDF5 o Zarr para Jacobianas de puntos de control |
| Distribuido | Ray para computación paralela de Jacobianas a través de lotes |

---

## Conclusión

Depurar el J-space no se trata de leer matrices en bruto — se trata de construir los lentes correctos. Cada herramienta anterior revela una faceta diferente de cómo tu modelo transforma información localmente. Juntas, forman un macroscopio completo para inspeccionar la geometría interna de las redes neuronales.

---

*Generado para la depuración colaborativa humano-IA.*
