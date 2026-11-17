# Plan: Tutorial Web Interactivo de WSP (UI/UX excelente)

> Estado: H1-H5 completos. H6 (labs on-demand) implementado mediante
> `wsp serve` (`/api/tutorial/labs`, `/api/explore`, `/api/microscope`).
> Las 4 sesiones web tienen pistas de 3 niveles, predicción antes de revelar,
> validación, export, métricas y checkpoint; cada una tiene fuente Markdown.

## 1. Objetivo

Convertir las sesiones de texto del tutorial en una **experiencia web interactiva** que:

- use la estética y narrativa de `presentation.html` (dark, neon, motion, storytelling);
- integre el explorador `wsp explore` como laboratorio práctico;
- guíe al alumno paso a paso con ejercicios verificables;
- funcione offline en Phase 1 y escale a servidor en Phase 2.

No es una presentación pasiva ni un dashboard decorativo: cada pantalla debe permitir **predecir, localizar, editar o verificar**.

---

## 2. Principios de UX

1. **Narrativa antes que navegación.** El usuario entra en una historia, no en un menú.
2. **Un objetivo por pantalla.** Cada vista tiene una sola pregunta o acción.
3. **Progresión visible.** Barra de progreso, bloqueos suaves, checkpoints.
4. **Laboratorio embebido.** El explorador no es un enlace externo: es una estación dentro de la sesión.
5. **Feedback inmediato.** Cada ejercicio valida automáticamente lo que se puede validar.
6. **Accesibilidad real.** Teclado, contraste, reduced motion, texto alternativo.
7. **Offline-first.** Phase 1 no requiere servidor ni red.
8. **Estética con propósito.** El estilo de `presentation.html` se usa para orientar la atención, no para decorar.

---

## 3. Arquitectura de información

```text
Landing (presentation.html adaptada)
  └─ Entrar al tutorial
       └─ Hub de sesiones
            ├─ Sesión 1: iniciación
            │     ├─ Teoría (pasos)
            │     ├─ Laboratorio embebido (wsp explore)
            │     └─ Checkpoint
            ├─ Sesión 2: diff y edición
            ├─ Sesión 3: controles y baselines
            └─ Sesión 4: tarea sintética
```

Capas:

- **Landing**: visión, tesis, CTA “Comenzar tutorial”.
- **Hub**: progreso, desbloqueo de sesiones, estadísticas personales.
- **Sesión**: pasos lineales con teoría + ejercicio + verificación.
- **Laboratorio**: iframe o embed del HTML generado por `wsp explore`.
- **Checkpoint**: resumen, comandos ejecutados, resultados, siguiente paso.

---

## 4. Experiencia por sesión (plantilla)

Cada sesión sigue el mismo patrón de 5 pantallas:

1. **Apertura ritual** — título, cita, objetivo de la sesión.
2. **Teoría mínima** — 3–5 ideas, con visualizaciones ligeras.
3. **Ejercicio guiado** — comando exacto + qué observar.
4. **Laboratorio** — explorador embebido o enlace al HTML generado.
5. **Checkpoint** — validación automática + notas + siguiente sesión.

Microinteracciones:

- “Revelar” comandos con botón.
- “Marcar como hecho” con estado persistente.
- “Mostrar pista” en 3 niveles.
- “Comparar con solución” solo después de intento.

---

## 5. Integración con `presentation.html`

`presentation.html` ya tiene:

- hero con animación de pesos;
- secciones: visión, brecha, experimentos, investigación, herramientas, roadmap, principios, seguridad, participación;
- navegación sticky y fondo animado.

Plan de integración:

1. **No duplicar.** La presentación sigue siendo la página de entrada del proyecto.
2. **Añadir CTA.** Botón “Comenzar tutorial” en hero y nav.
3. **Modo tutorial.** Un parámetro `?tutorial=1` que oculta secciones de marketing y muestra el hub.
4. **Estilo compartido.** Extraer variables CSS y componentes (cards, botones, progress) a un CSS común para que explorer + tutorial + presentación se sientan del mismo sistema.
5. **Transición suave.** Del hero a la primera sesión sin cambio brusco de identidad visual.

---

## 6. Integración con `wsp explore`

El explorador ya es un HTML autocontenido. El tutorial lo usará de tres formas:

- **Embed**: iframe con `src` al HTML generado.
- **Deep link**: abrir en pestaña nueva con hash preconfigurado (`#tensor=...&view=delta`).
- **Captura de estado**: el alumno exporta `*.view.json` y el tutorial lo valida.

Para Phase 1, el tutorial no ejecuta `wsp`; solo enlaza archivos generados previamente o incluidos en `tutorial/assets/`.

Para Phase 2, el tutorial podrá llamar a un servidor local (`wsp serve`) para generar exploradores on-demand.

---

## 7. Sistema visual propuesto

Base: `presentation.html` (dark, gradientes, glow, grid).  
Ajustes para tutorial:

- **Fondo**: mantener canvas de pesos, pero reducir movimiento en `prefers-reduced-motion`.
- **Tipografía**: Inter/system para UI, monospace para comandos y valores.
- **Color semántico**:
  - accent principal: violeta/cian (navegación, progreso);
  - verde: éxito/verificado;
  - ámbar: pista/advertencia;
  - rojo: error/no verificado.
- **Componentes**:
  - `StepCard`: paso con estado (todo/doing/done);
  - `CommandBlock`: comando copiable con botón;
  - `LabFrame`: contenedor del explorador;
  - `Checkpoint`: resumen y validación;
  - `HintLadder`: 3 niveles de pista.
- **Motion**: reveal on scroll, transiciones 200–300ms, sin animaciones que bloqueen la lectura.

---

## 8. Accesibilidad y performance

- Navegación completa por teclado.
- Focus visible en todos los controles.
- `prefers-reduced-motion` desactiva animaciones.
- Contraste AA mínimo en texto sobre fondos oscuros.
- Imágenes/SVG con `role` y `aria-label`.
- Sin dependencias externas en Phase 1.
- Lazy load del explorador (iframe) solo cuando se necesita.
- Tamaño total por sesión < 1 MB sin assets pesados.

---

## 9. Modelo de contenido

Estructura de archivos propuesta:

```text
tutorial/
  README.md
  PLAN.md                      (este plan)
  index.html                   hub del tutorial
  assets/
    tutorial.css               estilos compartidos
    tutorial.js                navegación, progreso, hints
    sessions/
      01-iniciacion.html
      02-diff-edicion.html
      03-controles.html
      04-tarea-sintetica.html
    labs/
      tiny_mlp_explore.html    generado por wsp explore
      tiny_mlp_compare.html
  progress/
    (localStorage + export JSON)
```

Contenido de cada sesión:

- Markdown fuente en `tutorial/*.md` (ya existente).
- HTML generado a partir del Markdown + plantilla.
- O, en Phase 1, HTML manual con bloques reutilizables.

---

## 10. Validación y progreso

Phase 1 (sin servidor):

- El alumno marca pasos manualmente.
- El progreso se guarda en `localStorage`.
- Exportación de progreso a JSON.

Phase 2 (con servidor):

- Validación automática de comandos (hash de salida, fingerprint).
- Validación de `*.view.json` exportado.
- Desbloqueo de sesiones por checkpoints.

---

## 11. Plan de implementación por hitos

### H1 — Hub estático (1–2 días)
- Crear `tutorial/index.html` con estilo de `presentation.html`.
- Listar sesiones 1 y 2.
- Navegación y progreso en `localStorage`.

### H2 — Sesiones 1 y 2 interactivas (2–3 días)
- Convertir los Markdown existentes a HTML con componentes.
- Integrar comandos copiables y hints.
- Embeber los exploradores generados.

### H3 — Sistema de estilos compartido (1 día)
- Extraer CSS común de `presentation.html` y `explore.html`.
- Unificar variables, botones, cards, progress.

### H4 — Sesiones 3 y 4 (2–3 días)
- Controles y baselines con ejercicios.
- Tarea sintética con validación manual.

### H5 — Pulido UX (1–2 días)
- Accesibilidad, reduced motion, responsive.
- Pruebas en Chromium/Firefox.
- Revisión de tiempos y claridad.

### H6 — Phase 2 (futuro)
- `wsp serve` para generar labs on-demand.
- Validación automática y desbloqueo.

---

## 12. Riesgos y mitigaciones

- **Sobrecarga visual**: mantener una sola acción por pantalla; usar el estilo neon solo para guiar.
- **Fricción de setup**: incluir exploradores pre-generados para que el alumno pueda empezar sin ejecutar comandos.
- **Accesibilidad**: probar con teclado y reduced motion desde el inicio.
- **Desincronización contenido/código**: mantener Markdown como fuente y generar HTML, o validar manualmente.
- **Scope creep**: Phase 1 solo offline; no servidor ni validación automática.

---

## 13. Criterio de éxito

El tutorial es exitoso si un alumno puede:

1. abrir `tutorial/index.html`;
2. completar la sesión 1 sin ayuda externa;
3. generar y abrir un explorador;
4. localizar un cambio por diff y por vista delta;
5. documentar la sesión con los seis puntos.

Y si, al final, entiende la diferencia entre **localizar un cambio** y **demostrar una causalidad**.

---

## 14. Próximo paso propuesto

Implementar **H1 + H2**: hub estático + sesiones 1 y 2 con el explorador embebido, reutilizando el estilo de `presentation.html`. Esto valida la UX completa con el menor riesgo.
