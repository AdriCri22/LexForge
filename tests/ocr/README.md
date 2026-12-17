# Tests de `src/ocr`

| Carpeta | Qué prueba | Cómo entra |
| --- | --- | --- |
| `unit_tests/` | Un módulo de `ocr.internal`, en aislamiento | importa `ocr.internal.*` |
| `integration_tests/` | Imagen de `images/` → Markdown frente a `validation/05_markdowns/` | caja negra: solo `OcrEngine.read` (`tests/test_architecture.py` lo comprueba) |
| `component_tests/` | El detector de partes de la página y las salidas internas de cada lectura | importa `ocr.internal.*`, con los modelos reales y el banco de `integration_tests/` |

## `unit_tests/`

| Fichero | Módulo |
| --- | --- |
| `test_api.py` | `reader.py`, `engine.py` e `internal/reader.py`: la API pública (imagen → Markdown). |
| `test_vlm_text.py` | `internal/vlm_text.py`: limpieza, párrafos y bucles de generación. |
| `test_vlm_layout.py` | `internal/vlm_layout.py`: renglones del detector y reparto del texto en ellos. |
| `test_settings.py` | `internal/settings.py`: configuración leída del entorno. |
| `test_tiles.py` | `internal/tiles.py`: cuándo se trocea una parte y que los cortes caigan entre renglones. |
| `test_cache.py` | `internal/cache.py`: aciertos, claves por modelo e instrucción, desactivación y fallos de disco. Cada test unitario usa una caché vacía propia (`conftest.py`). |

## `integration_tests/`

El OCR es una caja negra: la suite solo llama a `OcrEngine().read(imagen)` y
revisa el Markdown que devuelve, como lo vería quien lo usa. Ningún fichero de
la carpeta (tampoco `framework/`) importa `ocr.internal`.

Una sola suite, `test_ocr_suite.py`, ordenada (`conftest.py`) y escrita con
`# GIVEN`, `# WHEN` y `# THEN`:

1. **Banco de validación**: set no vacío, cada imagen con su transcripción y
   viceversa, y transcripciones con texto. Si falla uno, el resto se salta
   (`LEXFORGE_SUITE_KEEP_GOING=1` lo desactiva).
2. **Procesado**: cada imagen se lee **una sola vez** con `OcrEngine.read` y su
   Markdown se escribe en `outputs/05_markdowns/`.
3. **Comprobaciones** sobre ese Markdown, sin volver a leer. Cada una es un test
   parametrizado por imagen y se ejecuta entera aunque alguna imagen falle:

| Test | Comprobación (`06_checks/…`) | Qué compara |
| --- | --- | --- |
| `test_texto_reproduces_the_transcription` | `texto` | El texto del Markdown frente a `validation/05_markdowns/`. Historial en `failures.db` con la clave `<id>`. |
| `test_sangrias_match_the_transcription` | `sangrias` | Nivel de sangría de cada párrafo del Markdown (tres espacios por nivel, `framework/markdown.py`). Los niveles esperados se deducen por fichero (≤ 2 espacios de diferencia es el mismo nivel; ≥ 12 espacios es texto centrado y no se compara). |
| `test_huecos_match_the_transcription` | `huecos` | Líneas en blanco del Markdown frente a las de la transcripción. El Markdown deja una entre párrafos separados en la imagen y entre dos partes de la página (`BLANK_LINES_BETWEEN_PARTS` en `src/ocr/internal/reader.py`). |

Con `-k` se elige una comprobación (`-k huecos`) o una imagen (`-k 12_reglament`);
la lectura se hace la primera vez que hace falta.

`framework/` tiene las piezas, una clase por responsabilidad (ver
`framework/__init__.py`): rutas, catálogo del banco, entorno, procesado, formato
del Markdown, escritura de salidas, comparación de texto, emparejamiento,
historial, cada comprobación, registro de resultados y resumen.

`images/` y `validation/` son recortes reales de los PDFs y su transcripción
literal. Viven aquí y también los usan las pruebas de componente.

| Carpeta | Contenido |
| --- | --- |
| `validation/01_layout/` | Partes revisadas de cada página completa (cabecera, columnas y pie), `<id>.json`, con el formato de `component_tests/outputs/01_layout/`. |
| `validation/05_markdowns/` | Transcripción literal de cada imagen, `<id>.md`. |
| `outputs/00_run/` | Resumen de la ejecución: `summary.md` (tabla imagen × comprobación), `summary.json`, `environment.json` y `images/<id>.json` (tiempo de lectura y tamaño del Markdown). |
| `outputs/05_markdowns/` | Lo que devuelve `OcrEngine.read` para cada imagen, con el formato de la transcripción. `conftest.py` la borra al empezar cada ejecución. |
| `outputs/06_checks/<comprobación>/` | Resultado de cada comprobación por imagen: `<id>.json` (datos) y `<id>.txt` (el mensaje del test). |

Salvo `05_markdowns/`, las carpetas no se vacían: cada fichero se sobrescribe.
`outputs/` está en `.gitignore`.

La suite necesita Surya OCR 2.5 (`llama-server` y los GGUF locales, o
`LEXFORGE_SURYA_URL`) y PaddleOCR para los detectores (`README.md`, sección
`src/ocr`); sin ellos, los tests de lectura se saltan con el motivo.

Cuando un fragmento no coincide, el fallo lista el número de línea del `.md` y
el tramo esperado y leído, con la palabra que diverge entre corchetes y `∅` en
el lado donde no hay nada:

```
Faltan 2 de 6 líneas de la transcripción.

  imagen: tests/ocr/integration_tests/images/05_guals_capitol_cinque.png
  banco:  tests/ocr/integration_tests/validation/05_markdowns/05_guals_capitol_cinque.md
  leído:  tests/ocr/integration_tests/outputs/05_markdowns/05_guals_capitol_cinque.md

línea 3:
  esperado: [CAPÍTOL] CINQUE
  leído:    [CAPITOL] CINQUE

línea 11:
  esperado: anterior, l'Alcaldia imposarà la multa de [1.500'-] pessetes diàries mentre persisteixi la infracció.
  leído:    anterior, l'Alcaldia imposarà la multa de [1,500'-] pessetes diaries mentre persisteixi la infracció.
```

La comparación avanza en el orden del documento con un cursor: si una línea no
se encuentra desde ahí, el tramo se recorta con el bloque de igualdad contiguo
para que el mensaje señale la palabra de esa línea y no texto de las vecinas.

## `component_tests/`

Miran dentro del OCR con los modelos reales y el banco de `integration_tests/`
(`conftest.py` añade su `framework/` a la ruta de importación). Escritas con
`# GIVEN`, `# WHEN` y `# THEN`; las piezas están en `diagnostics/`.

| Fichero | Qué hace |
| --- | --- |
| `test_page_layout_detection.py` | Cada página completa tiene su referencia en `validation/01_layout/` y viceversa, y las partes que detecta PP-DocLayoutV3 coinciden con ella: mismas regiones, en el mismo orden y del mismo tipo, con IoU ≥ 0,8 por caja (`blocks` no se comparan). Un segundo por página. |
| `test_diagnostic_outputs.py` | Opcional (`LEXFORGE_OCR_DIAGNOSTICS=1`, unos 25 minutos): lee cada imagen con `ocr.internal.reader.read_page` y escribe las salidas internas para entender un fallo de la integración. |
| `benchmark.py` | No es un test: mide CER/WER de cada imagen frente a `baseline.json`. |

| Carpeta | Contenido |
| --- | --- |
| `outputs/00_run/images/` | Informe del motor de cada lectura: avisos, ángulo, rayas borradas, qué lecturas VLM se usaron en cada parte y las partes leídas. |
| `outputs/01_layout/` | Partes de la página en la imagen original: `<id>.png` anotada y `<id>.json`. |
| `outputs/02_regions/` | Lectura por partes, `<id>.md` con `<!-- cabecera -->`, `<!-- columna_1 -->`… antes de cada parte, y los recortes que se pasaron al OCR (`<id>_cabecera.png`, `<id>_columna_1.png`…, `<id>_pie.png`). |
| `outputs/03_lines/` | Líneas del OCR de cada parte con cajas, palabras y confianza, `<id>.json`. |
| `outputs/04_paragraphs/` | Párrafos con sangría y líneas en blanco, `<id>.json`, y `<id>.png`: la página con cada párrafo recuadrado, su nivel (`N1`), sus líneas en blanco (`+1`) y la distancia de cada línea con la anterior. |
| `outputs/06_checks/layout/` | Resultado de la comprobación de partes por página. |

```bash
.venv/bin/python -m pytest tests/ocr -q
.venv/bin/python -m pytest tests/ocr/unit_tests -q
.venv/bin/python -m pytest tests/ocr/integration_tests -q
.venv/bin/python -m pytest tests/ocr/component_tests -q
LEXFORGE_OCR_DIAGNOSTICS=1 .venv/bin/python -m pytest tests/ocr/component_tests -q
```
