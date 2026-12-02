# HandCoach AI — motor de análisis de decisiones de póker con solver y coach de IA

*[Read in English](README.md)*

HandCoach AI analiza los historiales de manos de PokerStars de un jugador y le dice **dónde pierde dinero, por qué y
qué entrenar**. Por debajo es un producto de analítica de decisiones: separa las buenas decisiones de los buenos
resultados, compara el comportamiento con una población y con un óptimo teórico, y solo enseña hallazgos que son
fiables estadísticamente y que importan económicamente.

> Este es un repositorio **escaparate**. El producto completo (unas 20.000 líneas de Python y 80 tests automáticos)
> es privado porque se está preparando como SaaS. Aquí están la arquitectura, las decisiones de diseño principales,
> capturas y dos módulos autónomos con sus tests: el **motor de leaks** y el **validador de números de la IA**.

![Pantalla de Leaks](docs/images/leaks.png)

## El problema

Los resultados en el póker tienen muchísimo ruido: una decisión correcta puede perder y una mala puede ganar. La
mayoría de herramientas enseñan cientos de estadísticas sin contexto, o usan un LLM que lee manos y da consejos
genéricos. Las dos fallan igual: no distinguen **«juegas esto distinto que los demás»** de **«juegas esto mal»**.

## Qué hace

| Parte | Qué hace |
|---|---|
| **Importación** | Parser determinista de historiales de PokerStars (unas 54.000 manos en la base del autor) y vigilancia de la carpeta mientras juegas. |
| **Solver GTO propio** | CFR descontado (DCFR) vectorizado con NumPy/Numba; resuelve cada mano calle a calle en segundo plano y devuelve EV y frecuencias. |
| **Leaks** | Los 3 leaks que más cuestan, lo que haces bien y lo que se está revisando. Preflop, con tablas de referencia; postflop, confirmado por el solver (abajo). |
| **Trainer** | Ejercicios con tus propias manos reales, comparados con las tablas de referencia (preflop) o con el solver (postflop). |
| **Seguimiento** | Antes y después desde que empiezas a trabajar cada leak, con indicadores de muestra y fiabilidad. |
| **Coach de IA** | Un LLM con tool use que responde consultando tus datos. Nunca calcula números él mismo. |

## Cómo funciona el motor de leaks (postflop)

La primera versión ordenaba las situaciones por **resultado** (bb ganadas frente a la población en el mismo spot). Eso
mezcla suerte y nivel, y marcaba como leak situaciones donde el jugador solo jugaba *distinto* que una población
floja. El motor nuevo separa tres preguntas:

```mermaid
flowchart LR
    A[Historiales] --> B[Parser]
    B --> C[Una fila por decisión postflop<br/>calle, tipo de bote, posición, agresor,<br/>apuesta que enfrentas, acción, tamaño, fuerza de mano]
    C --> D{Candidatos<br/>tú frente a la población en el mismo spot<br/>z ≥ 2,6, ≥ 8 puntos, n ≥ 30}
    D -->|top 3 por impacto| E[Muestra al azar de tus manos<br/>de ese spot → cola del solver]
    E --> F{Pérdida media de EV por decisión<br/>intervalo del 90 % por bootstrap}
    F -->|pérdida ≥ 0,5 bb y clara| G[Leak confirmado<br/>coste = pérdida media × decisiones]
    F -->|pérdida ≈ 0| H[Lo haces bien]
    F -->|dudoso| E
    G --> I[El LLM lo explica<br/>solo con hechos calculados]
```

Decisiones clave:

- **Decisiones, no manos.** Cada acción postflop es una fila con su contexto. Nunca se mezclan spots distintos (por
  ejemplo, BTN vs BB en SRP y BTN vs BB en bote de 3bet).
- **La diferencia con la población es solo un indicio.** Un candidato es un spot donde tu frecuencia se aleja de forma
  fiable de la de tus rivales. Va al solver; no se enseña como leak.
- **Muestra sin sesgo.** El solver revisa manos elegidas **al azar** dentro del spot, sin mirar el resultado. No
  cuentan las manos que mandaste al solver porque perdiste un bote grande: inflarían el coste.
- **EV, no resultados.** Coste = pérdida de EV según el solver (mejor acción − la tuya). Las estrategias mixtas cuentan
  0: si el solver también juega tu acción al menos un 10 % de las veces, no es un error.
- **Presupuesto de cálculo.** Un usuario normal resuelve unas 15 manos al día, así que solo se revisan los 3 candidatos
  más importantes a la vez. Se decide con 5 manos si está claro y solo los dudosos piden 3 más (hasta 12).
- **Otras protecciones.** Tope de ±30 bb por mano para que un cooler no cree un leak. Los squeezes, los open-shoves y
  los stacks de menos de 50 bb efectivos quedan fuera de las tablas preflop, que suponen 100 bb y opens normales.

**Primer resultado real:** tras una noche de solver (297 manos), el solver confirmó que tres spots marcados como
«distintos a la población» se juegan **bien** (por ejemplo, cbet en el flop en posición más a menudo que la población:
77 % frente a 65 %). En la versión anterior habrían sido falsos positivos.

Código: [`src/leak_engine.py`](src/leak_engine.py) · tests: [`tests/test_leak_engine.py`](tests/test_leak_engine.py)

## El Coach de IA: tool use con validador de números

![Coach](docs/images/coach.png)

- El LLM (API de Anthropic) responde llamando a herramientas que envuelven los motores que ya existen: leaks, detalle
  de un leak, búsqueda de manos, una mano, el solver, el HUD de un rival, el seguimiento, las tablas de referencia y
  una memoria corta.
- La respuesta tiene **formato fijo**: *lo que dicen tus datos* (cada cifra con su fuente), *lo que creo que pasa*
  (marcado como interpretación) y *qué haría* (una lista cerrada de acciones que se pintan como botones).
- **Validador de números.** Todo número de «lo que dicen tus datos» tiene que aparecer, o ser un redondeo, en alguna
  salida de herramienta de esa pregunta. Si no, el modelo tiene una oportunidad de corregirlo; si insiste, la línea sale
  marcada como *sin verificar*.
- Control de coste: máximo 6 rondas de herramientas por pregunta, prompt caching, tokens reales registrados y cupos
  por plan.

Código: [`src/llm_guard.py`](src/llm_guard.py) · tests: [`tests/test_llm_guard.py`](tests/test_llm_guard.py)

## Más pantallas

| Trainer | Seguimiento |
|---|---|
| ![Trainer](docs/images/trainer.png) | ![Seguimiento](docs/images/progress.png) |

## Tecnología

Python 3.13 · Streamlit · SQLite · pandas · NumPy / Numba (solver) · API de Anthropic (tool use, prompt caching) ·
pytest · Playwright (revisión visual) · Docker (modo servidor).

## Cómo se ha hecho

El producto, las reglas y las prioridades son míos: qué cuenta como leak, qué es lo bastante fiable para enseñarse, la
experiencia de uso (en castellano, para jugadores de nivel inicial e intermedio) y el modelo de negocio. Lo he
construido con un asistente de programación de IA (Claude) como pareja de programación, con un proceso explícito:
auditoría, croquis de cada pantalla, implementación, tests automáticos, revisión visual con Playwright y prueba con
datos reales antes de cada versión.

## Ejecutar los tests del escaparate

```bash
pip install -r requirements.txt
pytest -q
```

Los dos módulos funcionan con datos sintéticos. Los comentarios del código están en castellano, porque el producto es
para el mercado español.

---
© Marc Flores. Todos los derechos reservados. El código se muestra solo para su evaluación.
