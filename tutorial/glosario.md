# Glosario WSP / WSP Glossary

Este archivo es la fuente única. Genera `tutorial/glosario.html` con:

```bash
python tutorial/render_glosario.py
```

Formato: cada sección `## IDIOMA · NIVEL` contiene términos `### Término` con
campos `- Corto:`, `- Explicación:`, `- Ejemplo:`, `- En WSP:`.

---

## es · basico

### Peso
- Corto: Un número guardado dentro de un modelo de IA que determina cuánto influye una señal.
- Explicación: Un modelo neuronal no guarda reglas escritas con palabras, guarda millones de números. Cada número es un peso: actúa como un volumen que sube o baja la intensidad de una conexión. Si el peso es positivo refuerza, si es negativo frena, y si es cero desconecta. El conjunto de todos los pesos es lo que llamamos "el modelo".
- Ejemplo: En una receta, la cantidad de sal es un peso: cambiarla un poco cambia el sabor; cambiarla mucho arruina el plato.
- En WSP: Editamos pesos directamente, sin volver a entrenar, para cambiar una conducta concreta.

### Modelo
- Corto: El conjunto de pesos y la estructura que los usa para producir respuestas.
- Explicación: Un modelo es como una máquina con dos partes: la forma (capas y conexiones) y los números que la llenan (los pesos). La forma no cambia cuando editamos; cambian los números. Por eso dos modelos pueden tener la misma arquitectura y comportarse distinto.
- Ejemplo: Dos calculadoras con el mismo diseño pero distinta configuración interna.
- En WSP: Comparamos un "modelo base" con un "gemelo editado" que solo difiere en unos pesos.

### Neurona
- Corto: Una pequeña unidad de cálculo que suma señales entrantes y produce una salida.
- Explicación: Cada neurona recibe números, los multiplica por sus pesos, los suma y aplica una función sencilla. No piensa como una persona: solo transforma números. Muchas neuronas juntas forman una capa.
- Ejemplo: Un termómetro que decide "caliente/frío" según cuánto suba la lectura.
- En WSP: Podemos mirar o desactivar una neurona concreta para ver si cambia la respuesta.

### Capa
- Corto: Un grupo de neuronas que trabajan juntas y pasan su resultado a la siguiente.
- Explicación: Los modelos se organizan en capas. La entrada va por la primera, cada capa transforma la información y la entrega a la siguiente, hasta llegar a la salida. Las capas del medio son donde el modelo construye representaciones más abstractas.
- Ejemplo: Una cadena de montaje: cada estación añade un trabajo y pasa el producto a la siguiente.
- En WSP: Los paneles de atención, activaciones y Jacobianas se organizan por capas.

### Entrenamiento
- Corto: El proceso automático que ajusta millones de pesos usando muchos ejemplos.
- Explicación: Durante el entrenamiento el modelo se equivoca, mide el error y corrige los pesos poco a poco, muchas veces. Es costoso en tiempo y computadora. En WSP no hacemos eso: partimos de un modelo ya entrenado y hacemos cambios pequeños y dirigidos.
- Ejemplo: Practicar mil veces un tiro libre hasta ajustar la puntería.
- En WSP: Nuestro lema es "sin entrenamiento": no hay bucles de optimización, solo ediciones.

### Inferencia
- Corto: Usar un modelo ya entrenado para producir una respuesta.
- Explicación: Inferencia es simplemente "preguntarle" al modelo. Entra un dato (texto, imagen, vector) y sale una predicción. No se aprende nada nuevo en ese momento; solo se ejecuta lo aprendido.
- Ejemplo: Encender la calculadora y teclear una operación.
- En WSP: Cada inferencia que hacemos cuenta como un "forward pass" y se mide con presupuesto.

### Forward pass
- Corto: Una pasada completa de datos por el modelo, de entrada a salida.
- Explicación: Es el viaje de un ejemplo desde la entrada hasta los logits finales. Cada pasada consume cómputo. Por eso en WSP usamos un presupuesto explícito de pasadas, como el experimento original usaba 10, 25 y 50.
- Ejemplo: Hacer una sola pregunta al modelo y esperar la respuesta.
- En WSP: `wsp probe --max-passes N` limita cuántas pasadas se permiten.

### Predicción
- Corto: La respuesta que el modelo elige como más probable.
- Explicación: El modelo no "sabe" la respuesta: calcula preferencias entre varias opciones. La predicción es la opción con mayor puntuación. Por eso siempre conviene mirar también la confianza y el margen.
- Ejemplo: Ante "2+2", elegir "4" entre varias opciones.
- En WSP: Comparamos la predicción del modelo base y del editado con el mismo input.

### Logits
- Corto: Números crudos que el modelo da a cada posible respuesta antes de convertirlos en probabilidades.
- Explicación: Los logits son puntuaciones. Pueden ser positivos o negativos y no suman 1. Al aplicarles softmax se convierten en probabilidades. Mirar los logits permite ver qué tan cerca estaban dos opciones de empatar.
- Ejemplo: Un ranking con puntos, antes de convertir los puntos en porcentajes.
- En WSP: El microscopio muestra el top-k de logits con sus probabilidades.

### Probabilidad
- Corto: Un número entre 0 y 1 que indica cuánto confía el modelo en cada opción.
- Explicación: Viene de transformar los logits con softmax. Si una opción tiene 0,9 y otra 0,1, el modelo está bastante seguro. Si ambas tienen 0,5, está indeciso.
- Ejemplo: "90% de probabilidad de lluvia".
- En WSP: La probabilidad de la opción ganadora se muestra junto a la predicción.

### Entropía
- Corto: Una medida de cuánta incertidumbre hay en la respuesta.
- Explicación: Entropía baja significa que el modelo tiene una favorita clara; entropía alta significa que las opciones están repartidas y el modelo duda. No es lo mismo que acierto: un modelo puede estar seguro y equivocarse.
- Ejemplo: Si todas las respuestas van empatadas, la incertidumbre es máxima.
- En WSP: Usamos entropía para detectar el famoso "bucle" de los modelos pequeños.

### Margen
- Corto: La diferencia entre la mejor y la segunda mejor opción.
- Explicación: Un margen grande significa que la mejor opción destaca claramente; un margen casi cero significa que hay empate. Es una forma sencilla de medir decisión.
- Ejemplo: Ganar una carrera por 10 segundos vs. ganar por 0,01 segundos.
- En WSP: En el caso local, un edit lleva el margen de 0 a 0,5.

### Huella digital (fingerprint)
- Corto: Un código único que identifica exactamente un conjunto de pesos.
- Explicación: Se calcula con un hash SHA-256 sobre nombres, formas, tipos y bytes de cada tensor. Si cambia un solo número, la huella cambia por completo. No mide similitud: solo dice "idéntico" o "distinto".
- Ejemplo: Una huella dactilar del modelo.
- En WSP: `wsp fingerprint` y `wsp audit` la usan para verificar.

### Diff
- Corto: Comparación entre dos modelos que dice qué cambió.
- Explicación: Un diff responde tres preguntas: qué tensor cambió, cuántos números cambiaron y cuánto cambiaron. Es una herramienta de localización, no de explicación: decir qué cambió no dice por qué cambió la conducta.
- Ejemplo: "Cambiaron 3 números en layer1.weight".
- En WSP: `wsp diff base editado` es el primer paso de cualquier investigación.

### Edición
- Corto: Cambio intencional de uno o pocos pesos para alterar una conducta.
- Explicación: En WSP las ediciones son pequeñas y controladas: escalar, borrar una dirección, añadir un parche de rango uno, injertar un tensor. Cada edición deja un registro de lo que se hizo.
- Ejemplo: Bajar el volumen de una sola voz en una mezcla.
- En WSP: `wsp edit` con manifiesto de procedencia.

### Manifiesto
- Corto: Un archivo que cuenta qué edición se hizo, con qué parámetros y desde qué modelo.
- Explicación: Es la bitácora del experimento. Permite repetir el trabajo meses después y saber qué versión se evaluó. Sin manifiesto, un resultado no es reproducible.
- Ejemplo: La ficha de una receta con la cantidad exacta de cada ingrediente.
- En WSP: Toda edición escribe un manifiesto con huellas antes y después.

### Verificación
- Corto: Comprobar que lo que crees que pasó realmente pasó.
- Explicación: Verificar incluye comprobar huellas, revisar que solo cambiaron los tensores esperados y medir la conducta con pruebas. Hasta que eso esté hecho, el estado es `not_run`.
- Ejemplo: Volver a pesar los ingredientes después de cocinar.
- En WSP: `wsp audit` y los paneles del microscopio son herramientas de verificación.

### Benchmark
- Corto: Un conjunto de tareas y reglas fijas para comparar modelos de forma justa.
- Explicación: Un benchmark define las preguntas, cómo se mide el acierto y qué presupuesto se permite. Sin reglas fijas, dos equipos pueden reportar números que no se pueden comparar.
- Ejemplo: Un examen con las mismas preguntas y el mismo tiempo para todos.
- En WSP: `wsp bench` ejecuta un baseline determinista y guarda puntuaciones.

### Control
- Corto: Una prueba diseñada para que tu hipótesis pueda fallar.
- Explicación: Si haces un edit y la conducta cambia, puede ser casualidad. Un control repite el experimento con un cambio sin sentido (aleatorio), permutado o trivial. Si el efecto aparece también en el control, no hay evidencia.
- Ejemplo: Dar un placebo a un grupo para comparar con el medicamento.
- En WSP: Controles aleatorio, de permutación y baseline solo-output.

---

## es · intermedio

### Jacobiano
- Corto: La matriz de derivadas parciales de la salida respecto a la entrada.
- Explicación: Si la entrada tiene n componentes y la salida m, el Jacobiano es m×n y describe cómo cambia cada salida ante una pequeña variación de cada entrada. Es una linealización local: válida cerca del punto evaluado, no en todo el espacio.
- Ejemplo: Predecir cuánto cambiará la respuesta si mueves un píxel, sin volver a ejecutar el modelo.
- En WSP: `wsp probe --capture jacobian` y `wsp jspace`.

### Linealización local
- Corto: Aproximar una función curva por una recta (o plano) alrededor de un punto.
- Explicación: El Jacobiano da la mejor aproximación de primer orden en un punto. Funciona bien para cambios pequeños; con perturbaciones grandes la predicción falla porque aparecen términos de orden superior.
- Ejemplo: Aproximar una curva con la recta tangente en un punto.
- En WSP: `J·δx` es una predicción de primer orden que debe verificarse con un probe real.

### Valores singulares
- Corto: Números que resumen cuánto estira una matriz en cada dirección independiente.
- Explicación: Al descomponer una matriz con SVD aparecen valores singulares ordenados de mayor a menor. El primero indica la dirección de mayor ganancia; los últimos cercanos a cero indican direcciones que la matriz aplasta.
- Ejemplo: Una lente que amplía mucho en un eje y casi nada en otro.
- En WSP: El espectrograma muestra los valores singulares del Jacobiano por capa.

### Rango efectivo
- Corto: Cuántas direcciones importantes tiene realmente una matriz, aunque tenga muchas columnas.
- Explicación: Una matriz puede tener 100 columnas pero solo 3 direcciones útiles. El rango efectivo mide esa dimensión "real" a partir de los valores singulares. Rango bajo significa compresión de información.
- Ejemplo: Una foto con 3 colores dominantes aunque tenga millones de píxeles.
- En WSP: Detectamos capas que comprimen demasiado la señal.

### Número de condición
- Corto: La razón entre el valor singular mayor y el menor.
- Explicación: Un número alto indica que la matriz es sensible en unas direcciones y casi ciega en otras. Eso puede hacer que el modelo sea frágil: pequeñas perturbaciones en la dirección sensible producen grandes cambios.
- Ejemplo: Una balanza muy precisa para pesos pequeños pero que se desarma con peso grande.
- En WSP: Se muestra junto al Jacobiano como señal de estabilidad local.

### Norma de Frobenius
- Corto: El tamaño total de una matriz, como la longitud de un vector pero en dos dimensiones.
- Explicación: Es la raíz de la suma de los cuadrados de todos sus elementos. Sirve para comparar dos matrices con un solo número. En A/B usamos la norma de la diferencia entre Jacobianas.
- Ejemplo: Comparar dos imágenes midiendo cuánto difieren en total.
- En WSP: `ΔJ Frobenius` cuánto cambió la linealización local tras un edit.

### Similitud coseno
- Corto: Una medida de cuánto apuntan en la misma dirección dos vectores, sin importar su tamaño.
- Explicación: Devuelve 1 si son iguales en dirección, 0 si son perpendiculares y -1 si son opuestos. Al aplanar Jacobianas, permite comparar su "forma" ignorando su escala.
- Ejemplo: Comparar la dirección de dos flechas.
- En WSP: Se usa en el diff A/B del panel J.

### Dirección de sensibilidad
- Corto: Un vector de entrada que produce el mayor cambio de salida por unidad de esfuerzo.
- Explicación: Son los vectores singulares derechos del Jacobiano (autovectores de JᵀJ). No son "maliciosos" por sí mismos: indican dónde el modelo es más sensible y por tanto dónde conviene intervenir con cuidado.
- Ejemplo: El punto exacto donde empujar una puerta para abrirla con menos fuerza.
- En WSP: `wsp jspace --suggest` los lista para elegir un edit.

### JᵀJ
- Corto: La matriz que resume la sensibilidad de la salida respecto a la entrada, eliminando los signos.
- Explicación: Multiplicar el Jacobiano por su transpuesta produce una matriz simétrica. Sus autovectores son las direcciones de máxima y mínima sensibilidad; sus autovalores son las ganancias al cuadrado.
- Ejemplo: Convertir un mapa de flechas en un mapa de intensidades.
- En WSP: Fundamento de la "brújula" de direcciones.

### Ablación
- Corto: Desactivar o quitar una parte del modelo para medir su efecto.
- Explicación: Se modifica temporalmente un componente (una neurona, una capa, una cabeza de atención o una dirección de pesos), se ejecuta el modelo y se compara con la versión original. El cambio observado es un efecto de intervención.
- Ejemplo: Quitar el sonido de un vídeo para ver cuánto aportaba.
- En WSP: `neuron:`, `layer:`, `head:` y `direction:`.

### Intervención vs causalidad
- Corto: Una intervención muestra un efecto; la causalidad exige además descartar otras explicaciones.
- Explicación: Si al apagar una cabeza cambia la respuesta, sabemos que esa cabeza participa en ese caso. No sabemos si es la causa única, ni si generaliza. Para hablar de causalidad hacen falta controles y varias entradas.
- Ejemplo: Apagar una lucecita y que se apague la habitación: participa, pero puede no ser la única.
- En WSP: Toda ablación se reporta como "efecto de intervención", no como explicación completa.

### Gemelo contrafactual
- Corto: Dos modelos idénticos salvo por un cambio conocido y pequeño.
- Explicación: Es el diseño experimental básico de WSP: se parte del mismo modelo, se aplica un edit mínimo y se comparan ambos con exactamente la misma entrada y las mismas opciones de muestreo. Así la diferencia de conducta se atribuye al edit.
- Ejemplo: Dos copias de un documento donde solo cambió una palabra.
- En WSP: `wsp microscope --compare`.

### Atención
- Corto: Un mecanismo que decide a qué partes de la entrada mirar más.
- Explicación: En modelos de lenguaje, cada cabeza de atención calcula pesos entre tokens. Un mapa de atención alto no implica que esa cabeza sea causalmente responsable: es una pista, no una prueba.
- Ejemplo: Subrayar las palabras importantes de un texto antes de resumirlo.
- En WSP: El mapa se muestra por cabeza con hover y downsampling.

### Cabeza de atención
- Corto: Una de las varias "miradas" paralelas que tiene una capa de atención.
- Explicación: Cada capa suele tener varias cabezas, y cada una aprende a enfocar patrones distintos. Algunas Copian texto visto antes (induction heads), otras siguen la sintaxis.
- Ejemplo: Varios lectores leyendo el mismo texto, cada uno buscando algo distinto.
- En WSP: `--heads` permite seleccionarlas y `--ablate-head` apagar una.

### Logit lens
- Corto: Técnica que interpreta las activaciones intermedias como si fueran logits finales.
- Explicación: Se toma el estado oculto de una capa, se pasa por la cabeza de salida del modelo y se miran los tokens probables. Así se intuye qué "sabe" el modelo en esa capa. Es diagnóstica, no una lectura literal de pensamiento.
- Ejemplo: Mirar el borrador a medio escribir para adivinar la palabra final.
- En WSP: Aparece en el microscopio cuando se captura `logit_lens`.

### Token
- Corto: La unidad mínima de texto que el modelo lee y escribe.
- Explicación: Un token puede ser una palabra, parte de una palabra o un signo. El tokenizador convierte texto en ids de tokens y viceversa. Los presupuestos se cuentan en tokens, no en palabras.
- Ejemplo: "programando" puede dividirse en "program" + "ando".
- En WSP: `encode_text` y `--max-tokens`.

### bfloat16
- Corto: Un formato de números de 16 bits muy usado en modelos grandes.
- Explicación: Guarda menos precisión que float32 pero ocupa la mitad de memoria. NumPy no lo entiende directamente, por eso el cargador usa la ruta torch cuando aparece. Aunque se guarde distinto, los valores son los que importan para el hash.
- Ejemplo: Escribir números con menos decimales para ahorrar papel.
- En WSP: `audit --against` compara los bytes crudos de bfloat16.

### safetensors
- Corto: Un formato de archivo para guardar pesos de forma segura y rápida.
- Explicación: A diferencia de los checkpoint de PyTorch, no ejecuta código al abrirlos. Un modelo grande se reparte en varios archivos "shard" y un índice dice qué tensor está en cada uno.
- Ejemplo: Un disco duro dividido en varios discos con un índice.
- En WSP: `load_bundle` lee el índice y verifica que las rutas no salgan del directorio.

### SHA-256
- Corto: Una función que produce un código único de 256 bits a partir de cualquier dato.
- Explicación: Cambiar un solo bit del dato cambia el código por completo. Es irreversible: no sirve para reconstruir el modelo, solo para comprobar que dos copias son idénticas.
- Ejemplo: Un sello de cera sobre un sobre: si se rompe, alguien tocó el contenido.
- En WSP: Huellas y reconciliación bit-exact por tensor.

### Presupuesto de forward passes
- Corto: Un límite explícito de cuántas veces se permite ejecutar el modelo.
- Explicación: En el original experiment, el agente tenía 10, 25 o 50 pasadas. Limitar el presupuesto hace los resultados comparables y evita que un método "gane" simplemente por usar más cómputo.
- Ejemplo: Resolver un examen con solo 10 intentos permitidos.
- En WSP: `--max-passes` y el campo `budget_used` en cada probe.

### Baseline
- Corto: Una solución simple y conocida contra la que comparar tu método.
- Explicación: Sin baseline no sabes si tu edit sofisticado hace algo mejor que un cambio trivial. El baseline debe ejecutarse con las mismas reglas que el experimento.
- Ejemplo: Comparar un atajo nuevo con el camino de siempre.
- En WSP: Un baseline solo-output que anula `layer2.bias`.

### Sobreajuste (overfitting)
- Corto: Cuando un modelo memoriza los ejemplos de práctica pero falla en otros nuevos.
- Explicación: Un edit puede "arreglar" los inputs con los que se probó sin mejorar realmente la capacidad. Por eso hay que separar ejemplos de práctica y de evaluación.
- Ejemplo: Aprender las respuestas de un examen anterior en vez de aprender la materia.
- En WSP: Las ablaciones se prueban en varios inputs antes de报告 Conclusions.

---

## en · intro

### Weight
- Short: A single number stored inside an AI model that controls how strongly one signal influences another.
- Explanation: A neural network does not store rules written in words; it stores millions of numbers. Each number is a weight: it works like a volume knob that turns a connection up, down, or off. Positive weights reinforce, negative weights suppress, and zero disconnects. All weights together are what we call "the model".
- Example: In a recipe, the amount of salt is a weight: a small change alters the taste; a big one ruins the dish.
- In WSP: We edit weights directly, without retraining, to change one specific behavior.

### Model
- Short: The combination of a structure and the weights that fill it to produce answers.
- Explanation: A model has two parts: the shape (layers and connections) and the numbers inside it (the weights). Editing changes the numbers, not the shape. Two models can share an architecture and still behave very differently.
- Example: Two calculators with the same design but different internal settings.
- In WSP: We compare a "base model" with an "edited twin" that differs in only a few weights.

### Neuron
- Short: A small computing unit that adds up incoming signals and produces one output.
- Explanation: A neuron receives numbers, multiplies them by weights, sums them, and applies a simple function. It does not think like a person: it only transforms numbers. Many neurons together form a layer.
- Example: A thermometer deciding "hot/cold" from the reading.
- In WSP: We can inspect or switch off a single neuron to see whether the answer changes.

### Layer
- Short: A group of neurons that work together and pass their result to the next group.
- Explanation: Models are organized in layers. Data enters the first layer, each layer transforms it, and the last one produces the output. Middle layers build increasingly abstract representations.
- Example: An assembly line where each station adds work and passes the product on.
- In WSP: Attention, activation and Jacobian panels are organized by layer.

### Training
- Short: The automatic process that adjusts millions of weights using many examples.
- Explanation: During training the model makes mistakes, measures the error, and corrects the weights a little at a time, many times. It is expensive. WSP does not do this: we start from an already trained model and make small, directed changes.
- Example: Practising a free throw a thousand times to tune your aim.
- In WSP: Our rule is "no training": no optimization loop, only edits.

### Inference
- Short: Using an already trained model to produce an answer.
- Explanation: Inference simply means "asking" the model. Data goes in and a prediction comes out. Nothing new is learned at that moment; the model just runs what it learned.
- Example: Turning on a calculator and typing an operation.
- In WSP: Every inference is a forward pass and is measured with a budget.

### Forward pass
- Short: One complete trip through the model, from input to output.
- Explanation: It is the journey of one example from the input to the final logits. Each pass costs computation, so WSP uses an explicit pass budget, just as the original experiment used 10, 25 and 50 passes.
- Example: Asking the model one question and waiting for the answer.
- In WSP: `wsp probe --max-passes N` limits how many passes are allowed.

### Prediction
- Short: The answer the model picks as most likely.
- Explanation: The model does not "know" the answer: it scores several options. The prediction is the highest-scoring option. That is why confidence and margin matter too.
- Example: Choosing "4" among several options for "2+2".
- In WSP: We compare the base and edited predictions on the same input.

### Logits
- Short: Raw scores the model assigns to each possible answer before turning them into probabilities.
- Explanation: Logits can be positive or negative and do not sum to 1. Applying softmax turns them into probabilities. Looking at logits reveals how close two options were to a tie.
- Example: A ranking in points before converting points into percentages.
- In WSP: The microscope shows the top-k logits with their probabilities.

### Probability
- Short: A number between 0 and 1 that says how much the model trusts each option.
- Explanation: It comes from applying softmax to the logits. If one option has 0.9 and another 0.1, the model is fairly confident. If both are 0.5, it is undecided.
- Example: "90% chance of rain".
- In WSP: The winning option's probability is shown next to the prediction.

### Entropy
- Short: A measure of how uncertain the answer is.
- Explanation: Low entropy means the model has a clear favourite; high entropy means the options are spread out and the model hesitates. Entropy is not accuracy: a model can be confidently wrong.
- Example: Maximum uncertainty when every answer is tied.
- In WSP: We use entropy to detect the famous "looping" of tiny reasoning models.

### Margin
- Short: The gap between the best and the second-best option.
- Explanation: A large margin means the winner stands out clearly; a margin near zero means a tie. It is a simple way to measure decisiveness.
- Example: Winning a race by 10 seconds versus by 0.01 seconds.
- In WSP: In the local case study an edit moves the margin from 0 to 0.5.

### Fingerprint
- Short: A unique code that identifies exactly one set of weights.
- Explanation: It is a SHA-256 hash over tensor names, shapes, dtypes and bytes. Change a single number and the fingerprint changes completely. It does not measure similarity: it only says "identical" or "different".
- Example: A fingerprint of the model.
- In WSP: `wsp fingerprint` and `wsp audit` use it.

### Diff
- Short: A comparison of two models that says what changed.
- Explanation: A diff answers three questions: which tensor changed, how many values changed, and how much. It locates changes but does not explain behavior: knowing what changed is not knowing why the output changed.
- Example: "Three values changed in layer1.weight".
- In WSP: `wsp diff base edited` is the first step of any investigation.

### Edit
- Short: An intentional change to one or a few weights to alter a behavior.
- Explanation: WSP edits are small and controlled: scale, remove a direction, add a rank-one patch, graft a tensor. Every edit leaves a record of what was done.
- Example: Lowering the volume of one voice in a mix.
- In WSP: `wsp edit` writes a provenance manifest.

### Manifest
- Short: A file that records which edit was made, with which parameters, and from which model.
- Explanation: It is the lab notebook of the experiment. It lets you repeat the work months later and know exactly which version was evaluated. Without a manifest, a result is not reproducible.
- Example: A recipe card with the exact amount of every ingredient.
- In WSP: Every edit writes a manifest with before/after fingerprints.

### Verification
- Short: Checking that what you believe happened really happened.
- Explanation: Verification includes checking hashes, confirming that only the expected tensors changed, and measuring behavior with tests. Until then, the status is `not_run`.
- Example: Weighing the ingredients again after cooking.
- In WSP: `wsp audit` and the microscope panels support verification.

### Benchmark
- Short: A fixed set of tasks and rules for comparing models fairly.
- Explanation: A benchmark defines the questions, the scoring, and the allowed budget. Without fixed rules, two teams can report numbers that cannot be compared.
- Example: An exam with the same questions and the same time for everyone.
- In WSP: `wsp bench` runs a deterministic baseline and stores scores.

### Control
- Short: A test designed so that your hypothesis could fail.
- Explanation: If you make an edit and behavior changes, it might be luck. A control repeats the experiment with a meaningless, permuted or trivial change. If the effect also appears in the control, you have no evidence.
- Example: Giving a placebo to a comparison group.
- In WSP: Random, permutation and output-only baseline controls.

---

## en · intermediate

### Jacobian
- Short: The matrix of partial derivatives of the output with respect to the input.
- Explanation: If the input has n components and the output m, the Jacobian is m×n and describes how each output changes when each input moves slightly. It is a local linearization: valid near the evaluated point, not everywhere.
- Example: Predicting how the answer changes if you move one pixel, without rerunning the model.
- In WSP: `wsp probe --capture jacobian` and `wsp jspace`.

### Local linearization
- Short: Approximating a curved function by a line (or plane) around one point.
- Explanation: The Jacobian gives the best first-order approximation at a point. It works for small changes; large perturbations fail because higher-order terms appear.
- Example: Approximating a curve by its tangent line at one point.
- In WSP: `J·δx` is a first-order prediction that must be checked with a real probe.

### Singular values
- Short: Numbers that summarize how much a matrix stretches space along each independent direction.
- Explanation: An SVD decomposition yields ordered singular values. The largest marks the direction of greatest gain; values near zero mark directions the matrix crushes.
- Example: A lens that magnifies a lot along one axis and almost not at all along another.
- In WSP: The spectrogram shows per-layer Jacobian singular values.

### Effective rank
- Short: How many directions a matrix really has, even if it has many columns.
- Explanation: A matrix may have 100 columns but only 3 useful directions. Effective rank measures that "real" dimension from the singular values. Low rank means information compression.
- Example: A photo dominated by three colours despite having millions of pixels.
- In WSP: We detect layers that compress the signal too aggressively.

### Condition number
- Short: The ratio between the largest and smallest singular value.
- Explanation: A high number means the matrix is sensitive in some directions and almost blind in others. That can make the model fragile: tiny perturbations along the sensitive direction cause large changes.
- Example: A scale that is very precise for small weights but falls apart under a heavy one.
- In WSP: Shown next to the Jacobian as a local-stability signal.

### Frobenius norm
- Short: The overall size of a matrix, like vector length extended to two dimensions.
- Explanation: It is the square root of the sum of squares of all entries. It reduces a matrix to one comparable number. In A/B we use the norm of the difference between two Jacobians.
- Example: Comparing two images by how much they differ in total.
- In WSP: `ΔJ Frobenius` measures how much the local linearization changed after an edit.

### Cosine similarity
- Short: How much two vectors point in the same direction, ignoring their length.
- Explanation: It returns 1 for the same direction, 0 for perpendicular, and -1 for opposite directions. After flattening Jacobians it compares their "shape" without scale.
- Example: Comparing the directions of two arrows.
- In WSP: Used in the A/B Jacobian diff.

### Sensitivity direction
- Short: An input vector that produces the largest output change per unit of effort.
- Explanation: These are the right singular vectors of the Jacobian (eigenvectors of JᵀJ). They are not "adversarial" by themselves: they show where the model is most sensitive and therefore where to intervene carefully.
- Example: The exact spot where pushing a door opens it with the least force.
- In WSP: `wsp jspace --suggest` lists them to help choose an edit.

### JᵀJ
- Short: The matrix that summarizes output sensitivity to input with signs removed.
- Explanation: Multiplying a Jacobian by its transpose gives a symmetric matrix. Its eigenvectors are the directions of maximum and minimum sensitivity; its eigenvalues are the squared gains.
- Example: Turning a map of arrows into a map of intensities.
- In WSP: The basis of the direction "compass".

### Ablation
- Short: Disabling or removing part of the model to measure its effect.
- Explanation: You temporarily modify one component (a neuron, layer, attention head or weight direction), run the model, and compare it with the original. The observed change is an intervention effect.
- Example: Muting a track in a song to hear how much it contributed.
- In WSP: `neuron:`, `layer:`, `head:` and `direction:`.

### Intervention vs causality
- Short: An intervention shows an effect; causality also requires ruling out other explanations.
- Explanation: If turning off a head changes the answer, we know that head participates in this case. We do not know whether it is the only cause or whether it generalizes. Causal claims need controls and multiple inputs.
- Example: Switching off one light and the room goes dark: it participates, but may not be the only one.
- In WSP: Every ablation is reported as an "intervention effect", never as a full explanation.

### Contrafactual twin
- Short: Two models identical except for one known, small change.
- Explanation: This is the basic WSP experimental design: start from one model, apply a minimal edit, and compare both on exactly the same input and sampling settings. The behavior difference is then attributed to the edit.
- Example: Two copies of a document where only one word differs.
- In WSP: `wsp microscope --compare`.

### Attention
- Short: A mechanism that decides which parts of the input to look at more.
- Explanation: In language models, each attention head computes weights between tokens. A high attention map does not prove that the head is causally responsible: it is a clue, not evidence.
- Example: Underlining the important words before summarizing a text.
- In WSP: The map is shown per head with hover and downsampling.

### Attention head
- Short: One of several parallel "looks" that an attention layer performs.
- Explanation: Each layer usually has several heads, each learning different patterns. Some copy earlier text (induction heads), others track syntax.
- Example: Several readers reading the same text, each looking for something different.
- In WSP: `--heads` selects them and `--ablate-head` switches one off.

### Logit lens
- Short: A technique that reads intermediate activations as if they were final logits.
- Explanation: Take a layer's hidden state, pass it through the model's output head, and look at the likely tokens. It hints at what the model "knows" at that layer. It is diagnostic, not a literal readout of thought.
- Example: Reading a half-finished draft to guess the final word.
- In WSP: Available when capturing `logit_lens`.

### Token
- Short: The smallest unit of text the model reads and writes.
- Explanation: A token can be a word, part of a word, or a symbol. The tokenizer converts text to token ids and back. Budgets are counted in tokens, not words.
- Example: "programming" may split into "program" + "ming".
- In WSP: `encode_text` and `--max-tokens`.

### bfloat16
- Short: A 16-bit number format widely used in large models.
- Explanation: It stores less precision than float32 but uses half the memory. NumPy cannot read it directly, so the loader uses the torch path when it appears. The stored values, not the format, are what matter for the hash.
- Example: Writing numbers with fewer decimals to save paper.
- In WSP: `audit --against` compares raw bfloat16 bytes.

### safetensors
- Short: A file format for storing weights safely and quickly.
- Explanation: Unlike PyTorch checkpoints, opening it executes no code. A large model is split into shard files and an index says which tensor lives in which shard.
- Example: One hard drive split into several disks with an index.
- In WSP: `load_bundle` reads the index and rejects paths that escape the directory.

### SHA-256
- Short: A function that produces a unique 256-bit code from any data.
- Explanation: Changing a single bit of the input changes the code completely. It is irreversible: it cannot reconstruct the model, only confirm that two copies are identical.
- Example: A wax seal on an envelope: if it breaks, someone touched the contents.
- In WSP: Fingerprints and bit-exact per-tensor reconciliation.

### Forward-pass budget
- Short: An explicit limit on how many times the model may be executed.
- Explanation: In the original experiment the agent had 10, 25 or 50 passes. Limiting the budget makes results comparable and prevents a method from "winning" simply by using more compute.
- Example: Solving an exam with only ten attempts allowed.
- In WSP: `--max-passes` and the `budget_used` field in every probe.

### Baseline
- Short: A simple, known solution to compare your method against.
- Explanation: Without a baseline you cannot tell whether your clever edit beats a trivial change. The baseline must run under the same rules as the experiment.
- Example: Comparing a new shortcut with the usual route.
- In WSP: An output-only baseline that zeroes `layer2.bias`.

### Overfitting
- Short: When a model memorizes the practice examples but fails on new ones.
- Explanation: An edit may "fix" the inputs it was tested on without improving real capability. That is why practice and evaluation inputs must be separated.
- Example: Memorizing last year's exam answers instead of learning the subject.
- In WSP: Ablations are tested on several inputs before drawing conclusions.
