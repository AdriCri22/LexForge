# Tests de `src/lexforge`

| Carpeta | Qué prueba | Cómo entra |
| --- | --- | --- |
| `unit_tests/` | Un módulo de `lexforge.domain`, `lexforge.application` o `lexforge.adapters`, en aislamiento | importa esos paquetes |
| `integration_tests/` | PDF → Markdown de principio a fin | usa `lexforge.Converter` |

## `unit_tests/`

| Fichero | Módulo |
| --- | --- |
| `test_unit_layers.py` | Adquisición, párrafos, estructura y render |
| `test_columns_and_numbering.py` | `domain/layout.py` y `domain/structure.py` |
| `test_layout_repairs.py` | `domain/layout.py`, `domain/paragraphs.py` y `adapters/pdf_mupdf.py` |
| `test_hyphenation.py` | `domain/paragraphs.py` |
| `test_missing_headings.py` | `domain/structure.py` |
| `test_numbered_articles.py` | `domain/structure.py` y `adapters/markdown.py` |
| `test_subtitles.py` | `domain/paragraphs.py` |

Los unit tests pueden importar los módulos de implementación (`domain`,
`application`, `adapters`) directamente: son las pruebas de esos módulos. El
resto de la suite usa solo la superficie pública.

## `integration_tests/`

| Fichero | Qué hace |
| --- | --- |
| `test_integration.py` | Convierte PDFs sintéticos con `convert_pdf` y `cli.main` y comprueba encabezados, columnas, guiones, OCR y marcadores. |
| `test_corpus_invariants.py` | Opt-in (`LEXFORGE_CORPUS=1`): convierte los 15 PDFs reales y comprueba que la estructura no cambia. |

Las fixtures de PDF (`native_pdf`, `scanned_pdf`, `mixed_pdf`,
`spanish_regression_pdf`) viven en `tests/conftest.py`.

```bash
.venv/bin/python -m pytest tests/lexforge -q
.venv/bin/python -m pytest tests/lexforge/unit_tests -q
.venv/bin/python -m pytest tests/lexforge/integration_tests -q
```
