# LexForge — PDF jurídico a Markdown

Conversor por capas que reconstruye la estructura de normativa y anuncios
oficiales sin arrastrar cabeceras, folios, sellos ni índices.

## Instalación

```bash
# Opción 1: Setup automático (recomendado)
python3 -m cli.commands.setup

# Opción 2: Manual
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install paddlepaddle-gpu==3.3.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/  # o paddlepaddle (CPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128  # GPU; detector de partes
pip install -e .[neural]
pip install --no-deps nvidia-cudnn-cu12==9.19.0.56  # el cuDNN de ese PyTorch (ver requirements.txt)
```

El repositorio tiene dos paquetes independientes: `lexforge` convierte PDFs con
capa de texto y `ocr` lee imágenes. Ninguno importa al otro.

Dependencias de `lexforge`: `PyMuPDF` (texto, coordenadas y estilos),
`langdetect` (idioma) y `wordfreq` (prior de frecuencia).

Dependencias de `ocr`: `Pillow` y `opencv-python-headless` (imagen),
`surya-ocr` para el lector Surya OCR 2.5 y `paddleocr` con PaddlePaddle para el
detector de líneas PP-OCRv6 (Python 3.11-3.13, porque PaddlePaddle aún no publica
ruedas para 3.14). Surya se sirve en esta máquina con `llama-server` y los GGUF
de `tools/models/` (el lector lo arranca solo si no hay uno ya levantado). El
detector de partes de la página (PP-DocLayoutV3) está en
`requirements-neural.txt`. `rapidfuzz` calcula las métricas del banco (CER, WER).

## Uso

```bash
python3 main.py
python3 main.py PDFs --report
python3 main.py "PDFs/Capa 3" --style plain --quiet
```

`main.py` solo conecta; la CLI es el paquete `src/cli` y también se puede
ejecutar directamente: `python3 -m cli PDFs`.

Salida: `outputs/markdowns/` replicando las subcarpetas de entrada
(`Capa 1`, `Capa 2`, `Capa 3`) y el mismo nombre de archivo con extensión `.md`.
Los informes JSON opcionales van a `outputs/markdowns/_reports/`.

Las carpetas de salida del flujo completo son:

| Carpeta | Comando | Contenido |
|---|---|---|
| `outputs/markdowns/` | `python3 main.py` (convert) | Markdown de cada PDF, con la misma ruta relativa bajo `PDFs/`. |
| `outputs/chunks/` | `python -m cli.commands.prepare_embeddings` | `{stem}_embeddings.json` con los chunks. Lee `outputs/markdowns/<ruta relativa>.md` y, si no existe, el `.md` junto al PDF. |
| `outputs/vectors/` | `python -m cli.commands.vectorize_embeddings` | `vectors_*.json` con los vectores. Lee `outputs/chunks/` por defecto. |

| Opción | Efecto |
|---|---|
| `--style headings` | Markdown con `#`, `##`, `###`, `####` (por defecto) |
| `--style plain` | Markdown sin encabezados: solo párrafos y texto |
| `--page-markers` | Inserta `<!-- pdf page N -->` en el Markdown |
| `--flat` | No replicar subcarpetas en la salida |
| `--report` | Métricas en `outputs/markdowns/_reports/` |
| `--quiet` | Sin progreso por consola |

## Capas

1. **L1 Clasificación**: ratio de letras, caracteres y cobertura de imagen.
   Decide por página si hay capa de texto utilizable. El conversor no tiene
   OCR: de una página escaneada solo usa el texto incrustado y avisa en el
   informe; un PDF solo escaneado no se puede convertir.
2. **L2 Adquisición**: palabras con coordenadas vía PyMuPDF, agrupadas en
   líneas visuales.
   - **Columnas**: se detectan por los huecos verticales que no cubre ninguna
     caja de línea (un pasillo real no lo cruza ninguna línea; un falso corte
     sí lo cubre). Se valida que las columnas discurran en paralelo: en un
     texto a una columna con sangrías no hay líneas de dos "columnas" a la
     misma altura. Las líneas que cruzan el pasillo se parten por el límite de
     columna.
3. **L3 Reconstrucción**: unión de líneas físicas, guiones de corte (`-`, `–`,
   `—` y el guion suave `U+00AD`), palabras partidas sin guion, apóstrofos,
   ligaduras y confusiones `0/O`, `l/1/I/Í`. Agrupa líneas en párrafos y
   apartados respetando la indentación. El orden de fila usa la altura mínima
   de las cajas para que una caja inflada no absorba la línea siguiente.
   Las guías de puntos de tablas alineadas (`......filer aportació`) se limpian.
   Las frases que continúan al pie de la columna siguiente se unen.
4. **L4 Estructura**: títulos, capítulos, secciones, artículos (con cifras,
   con palabras `Artículo tercero`, con sufijo ordinal `ARTICLE 6è.` / `Art. 4t`
   o con el cuerpo en la misma línea `Art. 82. 1.El pas...`), apartados,
   disposiciones y anexos. Una línea corta sin puntuación final seguida de
   cuerpo que empieza en mayúscula se trata como subtítulo (y pasa a ser el
   título del artículo: `#### Article 2. Competència municipal`). Los títulos
   de sección, capítulo y título que están en la línea siguiente se anexan al
   encabezado (`### Secció 1 De la denegació inicial...`), igual que los de
   artículo; una palabra como `Resolució` puede ser título de artículo. Descarta
   referencias en minúscula (`... en el artículo 5.`) y referencias con decimal
   (`Artículo 65.1`).
   Si el OCR pierde la cifra (`ARTICLE Ze.`, `ARTICLE $7è.`), el número se
   toma de la serie; una cifra claramente corrupta (`98` tras el 8) se corrige
   solo cuando el salto es grande o sobra un dígito, para no falsear saltos
   legítimos entre artículos.
5. **L5 Elementos ajenos**: cabeceras/pies repetidos, folios, fechas de margen,
   sellos, CSV, índices (también con puntos espaciados `. . . .`) y portada
   previa al preámbulo. Elimina igualmente un índice analítico final.
   Si el PDF contiene varios anuncios (páginas de BOPB), se recorta el
   documento que coincide con el nombre del fichero y se descartan los demás
   anuncios, los cuadros presupuestarios y las firmas ajenas.
6. **Render**: párrafos con línea en blanco, sin saltos internos; ítems
   consecutivos `a)`, `b)`, `1.ª`… sin línea en blanco entre ellos.

El idioma se detecta con confianza (`langdetect` + pistas ortográficas) y se
guarda en el informe. La etiqueta del artículo se adapta: `Artículo` en
español, `Article` en catalán.

## Pruebas

```bash
.venv/bin/python -m pytest -q
```

Los tests de cada paquete viven en su carpeta (`tests/lexforge`, `tests/ocr`) y
no dependen del otro paquete. Los fallos de `tests/ocr/integration_tests` son
fragmentos del banco de validación que el OCR todavía no reproduce (ver
`tests/ocr/README.md`).
Los tests unitarios no necesitan PDFs; la integración de `lexforge` genera sus
propios PDFs sintéticos (nativo, dos columnas, índice, cabeceras, guion de corte,
escaneado sin capa de texto y regresiones en español: palabra partida, corte
entre páginas y marcadores `a)`/`b)` sueltos).
`tests/lexforge/unit_tests/test_columns_and_numbering.py` cubre la rejilla de
columnas, el corte de líneas por el pasillo, la numeración de artículos y el
ruido de cabecera; `tests/lexforge/unit_tests/test_subtitles.py` cubre los
subtítulos que se pegaban al cuerpo;
`tests/lexforge/unit_tests/test_numbered_articles.py` cubre las ordenanzas cuyos
artículos son solo `1.`, `2.`, `3.`…;
`tests/lexforge/unit_tests/test_missing_headings.py` cubre los encabezados que el
OCR pierde al reiniciarse la numeración de apartados y los marcadores
confundidos con guiones (`-20 Xxx` → `2. Xxx`);
`tests/ocr/unit_tests/test_vlm_text.py` y `test_vlm_layout.py` cubren el voto de
las dos lecturas VLM y su reparto en renglones; `tests/ocr/unit_tests/test_api.py` cubre la API pública
(imagen → Markdown); `tests/lexforge/unit_tests/test_layout_repairs.py` cubre el
orden de filas con cajas solapadas, los títulos de sección en la línea
siguiente, `Resolució` como título de artículo, el marcador `T.` → `1.` y el
bloque de firmas;
`tests/lexforge/unit_tests/test_hyphenation.py` cubre los siete casos de unión
de líneas (guion de corte, guion blando, siglas, compuestos, rangos, rayas y
guion suelto al inicio) y el corte entre páginas;
`tests/test_architecture.py` comprueba las fronteras: `ocr` y `lexforge` no se
importan entre sí (ni sus tests), `ocr` solo expone `OcrReader` y `OcrEngine`,
los módulos puros no importan PDF/OCR, ningún módulo depende del
punto de entrada, no hay ciclos de importación, el punto de entrada solo conecta
la CLI, ningún módulo vuelve a crecer como un monolito y los `internal` no se
importan desde fuera del paquete ni de sus unit y component tests (la suite de
integración del OCR solo usa la API pública); `tests/test_test_style.py`
es una meta-prueba que verifica que cada test declara los bloques `# ARRANGE`,
`# ACT` (una sola sentencia) y `# ASSERT` en ese orden, para que el formato no
se degrade con futuros cambios. Las pruebas de integración y de componente del
OCR usan `# GIVEN`, `# WHEN` y `# THEN`.

Test de invariantes del corpus completo (tarda ~5 min, opt-in):

```bash
LEXFORGE_CORPUS=1 .venv/bin/python -m pytest tests/lexforge/integration_tests/test_corpus_invariants.py -q
```

Convierte los 15 PDFs reales y comprueba el recuento de artículos por documento y
que no aparezcan folios ni cabeceras sueltas.

## Validación visual

`tests/ocr/integration_tests/images/` guarda recortes reales de los PDFs y
`tests/ocr/integration_tests/validation/05_markdowns/` la transcripción literal de cada
recorte. El set valida el **OCR**, no el render: los ficheros esperados
conservan la numeración del documento (`12.`, `a)`, `Pr. l.-`) y no llevan
encabezados Markdown. El índice y el diagnóstico de cada fragmento están en
`tests/ocr/integration_tests/validation/README.md`.

Las dos carpetas viven dentro de `integration_tests/`; las pruebas de componente
(`tests/ocr/component_tests`) usan el mismo banco. `tests/ocr/` se puede entender
sin mirar el resto del proyecto.

```bash
.venv/bin/python -m pytest tests/ocr -q
```

La suite `tests/ocr/integration_tests/test_ocr_suite.py` trata el OCR como una
caja negra: lee cada imagen una vez con `OcrEngine.read` y comprueba por
separado el texto, la sangría y las líneas en blanco del Markdown frente a su
`.md`. `tests/ocr/component_tests` comprueba el detector de partes de la página
y, con `LEXFORGE_OCR_DIAGNOSTICS=1`, escribe las salidas internas de cada
lectura (ver `tests/ocr/README.md`).

La sangría no se deduce de la forma del marcador sino de la posición de cada
ítem: la columna se decide por la coordenada absoluta y el nivel por la relativa
dentro de esa columna, comparando solo ítems entre sí. Así una página a tres
columnas no genera tres niveles y un título al margen no inventa uno.

## Estructura

El proyecto usa el *layout* `src/` estándar de Python: `main.py` es el punto de
entrada (añade `src/` al `sys.path` y delega en el paquete `cli`). El código se
reparte en cinco paquetes: `src/lexforge` (conversión, organizado en anillos),
`src/cli` (consola de `lexforge`), `src/ocr` (reconocimiento de imágenes,
independiente de los otros dos), `src/embeddings` (preparación de embeddings)
y `src/vectorize` (vectorización de embeddings). Todos exponen una superficie
pública mínima y esconden la implementación.

### `src/lexforge` — conversión

Se organiza en anillos de Clean Architecture. Las dependencias solo apuntan
hacia dentro: `base.py` compone, `internal/infrastructure` conoce frameworks,
`internal/application` conoce puertos y dominio, y `internal/domain` no importa
nada de fuera.

| Fichero | Responsabilidad |
| --- | --- |
| `__init__.py` | Reexporta la API pública: `Converter`, `convert_pdf`, `ConversionResult`, `ConversionReport` y `PipelineOptions`. |
| `base.py` | **Composición**: inyecta los adaptadores en el caso de uso, escribe el Markdown y expone `Converter` / `convert_pdf`. |
| `interface.py` | Protocolos públicos de documento, página, progreso y render. |
| `internal/domain/models.py` | Entidades y enumerados (líneas, páginas, párrafos, opciones). |
| `internal/domain/exceptions.py` | Excepciones de dominio (`ConversionError`, `LexForgeError`, `PDFError`, `OCRError`). |
| `internal/domain/text.py` | Operaciones puras sobre cadenas (acentos, mayúsculas, espacios). |
| `internal/domain/geometry.py` | Aritmética de cajas: medias, uniones, solapes y límites. |
| `internal/domain/patterns.py` | Vocabulario de patrones: estructura legal y ruido de boletín. |
| `internal/domain/article_headings.py` | Encabezados de artículo: número, título y continuaciones. |
| `internal/domain/headings.py` | Títulos legales: validez, sufijos estructurales, continuaciones. |
| `internal/domain/line_classification.py` | Encabezados, ítems de lista y ruido de OCR por línea. |
| `internal/domain/language.py` | Detección de idioma (español o catalán), sin dependencias externas. |
| `internal/domain/layout.py` | Rejilla de página: columnas, pasillo y orden de lectura. |
| `internal/domain/boilerplate.py` | Cabeceras, pies, folios, sellos e índices. |
| `internal/domain/paragraphs.py` | Reconstrucción de párrafos y flujo por columnas. |
| `internal/domain/structure.py` | Estructura jurídica: títulos, capítulos, secciones y artículos. |
| `internal/domain/titles.py` | Título del documento, índices finales y selección del anuncio. |
| `internal/application/ports.py` | Puertos: documento, render, progreso. |
| `internal/application/acquisition.py` | Texto nativo de cada página; aviso en las escaneadas. |
| `internal/application/pipeline.py` | **Caso de uso**: adquisición → estructura → render → informe. |
| `internal/application/report.py` | `ConversionReport` tipado (sustituye al diccionario de claves). |
| `internal/application/result.py` | `ConversionResult`. |
| `internal/infrastructure/pdf_mupdf.py` | Adaptador de PyMuPDF: documento, páginas y líneas nativas. |
| `internal/infrastructure/markdown.py` | Presentador: `LegalDoc` → Markdown. |
| `internal/infrastructure/progress.py` | Progreso por stderr cuando la conversión es verbosa. |

La CLI **no** forma parte de `lexforge`: es el paquete `src/cli`, un adaptador
que solo usa la API pública.

### `src/cli` — consola

| Fichero | Responsabilidad |
| --- | --- |
| `__init__.py` | Reexporta `main` y `build_arg_parser`. |
| `main.py` | **Composición**: argumentos → petición → comando, con los colaboradores inyectados. |
| `utils/args.py` | Definición de los argumentos de `argparse`. |
| `utils/request.py` | DTO de petición: `argparse` no cruza al comando. |
| `utils/discovery.py` | Política de entradas y rutas de salida. |
| `utils/ports.py` | Puertos que consume el comando. |
| `utils/presenter.py` | Presentador de consola (objeto humilde). |
| `utils/report_writer.py` | Informe JSON a partir del `ConversionReport` tipado. |
| `commands/convert.py` | Conversión PDF → Markdown y orquestación por lotes. |
| `commands/prepare_embeddings.py` | Preparación de markdowns para embeddings. |
| `commands/vectorize_embeddings.py` | Vectorización de embeddings con Gemma 2 (EmbeddingGemma vía llama.cpp por defecto). |
| `commands/setup.py` | Configuración inicial: venv, dependencias, modelos. |

### `src/ocr` — reconocimiento de texto

El paquete convierte la imagen de una página en su texto en Markdown. Expone
la interfaz abstracta `OcrReader` (`abc.ABC`, un solo método), su
implementación `OcrEngine`, sin opciones:

```python
from PIL import Image
from ocr import OcrEngine

markdown = OcrEngine().read(Image.open("pagina.png"))  # str
```

`read` devuelve las partes de la página (cabecera, columnas, pie) en orden de
lectura, un párrafo por línea con su sangría en espacios y una línea en blanco
donde la imagen deja hueco entre párrafos. No escribe ficheros. La
implementación vive en `ocr/internal/`, no importa `lexforge` y solo sus tests
la usan desde fuera.

Todo corre en esta máquina: Surya OCR 2.5 lee el texto de cada trozo con
`SuryaReader` (`llama-server` local y los GGUF de `tools/models/`, o el servidor
indicado en `LEXFORGE_SURYA_URL`) y PP-OCRv6 da los renglones para párrafos,
sangrías y huecos; PP-DocLayoutV3 separa las partes de la página. Surya arranca
`llama-server` por su cuenta si no hay servidor y lo cierra al terminar; si no
está disponible, `read` lanza `OcrError`. La configuración va en el entorno
(`ocr/internal/settings.py`): `LEXFORGE_SURYA_URL`, `LEXFORGE_SURYA_LLAMA`,
`LEXFORGE_SURYA_MODEL`, `LEXFORGE_SURYA_MMPROJ` y `LEXFORGE_DEVICE` (`auto`,
`cpu`, `cuda:N`).

En el banco de validación (27 imágenes, transcripciones revisadas) da CER 0,0023,
error de acentos 0,0124 y 62 líneas que faltan, en unos 20 s en caché.

| Fichero | Responsabilidad |
| --- | --- |
| `__init__.py` | Reexporta `OcrReader` y `OcrEngine`; única puerta del paquete. |
| `reader.py` | **`OcrReader`**: la interfaz (`abc.ABC`), imagen → Markdown. |
| `engine.py` | **`OcrEngine`**: la implementación por defecto de `OcrReader`. |
| `internal/models.py` | Tipos propios: `Word`, `Line`, `Box` y `OcrError`. |
| `internal/settings.py` | Configuración leída del entorno: servidores, modelos y dispositivo. |
| `internal/textutils.py` | Utilidades de texto (frecuencias) y de cajas (mediana, unión). |
| `internal/reader.py` | Lectura por partes (servidores en paralelo) y composición del Markdown. |
| `internal/page.py` | Preparación de la página, partes en orden de lectura y párrafos. |
| `internal/preprocess.py` | Fondo a blanco, enderezado, rayas horizontales y reescalado a la altura de x. |
| `internal/tiles.py` | Trozos de cada parte para que los VLM la lean sin reducirla. |
| `internal/regions.py` | Partes de la página con PP-DocLayoutV3 (cabecera, columnas, pie). |
| `internal/line_detector.py` | Adaptador del detector de líneas PP-OCRv6 (PaddleOCR). |
| `internal/surya.py` | Lector Surya OCR 2.5 (llama.cpp local o servidor `LEXFORGE_SURYA_URL`). |
| `internal/vlm_text.py` | Limpieza, párrafos y bucles de generación. |
| `internal/vlm_layout.py` | Renglones a partir de cajas sin texto y reparto del texto VLM en ellos. |
| `internal/layout.py` | Párrafos y sangría a partir de la geometría de las líneas. |
| `internal/spacing.py` | Líneas en blanco medidas en la imagen entre párrafos. |
| `internal/metrics.py` | CER, WER y errores de acento frente a una transcripción. |
| `internal/cache.py` | Caché persistente en disco de las salidas de los modelos, por hash de la imagen. |

### `src/embeddings` — preparación de embeddings

El paquete prepara documentos para vectorización. Expone la interfaz pública
`EmbeddingPreparationInterface` (`abc.ABC`), su implementación por defecto
`EmbeddingPreparation`, y la función de conveniencia `prepare_from_pdf`.
Lee los Markdown de `outputs/markdowns/` y escribe en `outputs/chunks/`.

```python
from embeddings import EmbeddingPreparation

preparation = EmbeddingPreparation(chunk_size=300, overlap=40)
result = preparation.prepare_from_pdf(Path("documento.pdf"))
# result: {"source_pdf": "...", "chunks": [...], "chunk_size": 300, "overlap": 40}
```

Los chunks se miden en palabras. Cada sección de Markdown (desde un encabezado hasta el siguiente) es un chunk si cabe en `chunk_size`; si no, se parte por párrafos y frases en piezas de como máximo `chunk_size` palabras, repitiendo el encabezado y las últimas `overlap` palabras de la pieza anterior.

Se organiza en anillos de Clean Architecture:

| Fichero | Responsabilidad |
| --- | --- |
| `__init__.py` | Reexporta la API pública: `EmbeddingPreparation`, `prepare_from_pdf`, `EmbeddingPreparationInterface`, `EmbeddingPreparationABC`, `Chunk`, `ChunkingStrategy`, `EmbeddingData`, `get_default_output_dir`, `EmbeddingError`. |
| `interface.py` | Protocolo público (`EmbeddingPreparationInterface`) y clase base abstracta (`EmbeddingPreparationABC`). |
| `base.py` | Fachada pública (`EmbeddingPreparation`) y función de conveniencia (`prepare_from_pdf`). |
| `internal/domain/entities.py` | Entidades puras: `Chunk`, `ChunkingStrategy`, `EmbeddingData`, `get_default_output_dir`. |
| `internal/domain/exceptions.py` | Excepciones propias: `EmbeddingError`, `MarkdownNotFoundError`, `OutputError`. |
| `internal/application/ports.py` | Puertos: `MarkdownReader`, `EmbeddingWriter`, `ChunkingStrategyPort`. |
| `internal/application/use_cases.py` | Caso de uso: `PrepareEmbeddingsUseCase`. |
| `internal/infrastructure/persistence.py` | Adaptadores: `FileMarkdownReader`, `JsonEmbeddingWriter`. |
| `internal/infrastructure/chunking.py` | Implementación: `ParagraphChunkingStrategy`. |

### `src/vectorize` — vectorización de embeddings

El paquete vectoriza chunks de texto. Por defecto usa `google/embeddinggemma-2`
(EmbeddingGemma 2) servido por `llama.cpp`: `llama-server` escucha en
`http://127.0.0.1:8082` y, si no hay ninguno levantado, el cliente lo arranca
desde `tools/llama/bin/` con el GGUF `tools/models/embeddinggemma-2-Q8_0.gguf`
(descarga `ggml-org/embeddinggemma-2-GGUF`; se puede cambiar con la variable
`LEXFORGE_EMBEDDING_GGUF`). Los documentos llevan el prefijo
`title: none | text: ` y las consultas `task: search result | query: `; los
vectores se normalizan en L2 y se envían en lotes de 4. Otros nombres de modelo
siguen usando `sentence-transformers` local, o Google (Gemini) si el nombre
empieza por `gemini`. Los vectores se escriben en `outputs/vectors/`. Expone
la interfaz pública `VectorizationInterface` (`abc.ABC`), su implementación
por defecto `Vectorization`, y funciones de conveniencia `vectorize_file` y
`run_batch`.

```python
from vectorize import Vectorization

vectorization = Vectorization(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
result = vectorization.run_batch(input_dir=Path("embeddings_output"))
# result: {"total_files": 5, "successful": 5, "results": [...]}
```

Se organiza en anillos de Clean Architecture:

| Fichero | Responsabilidad |
| --- | --- |
| `__init__.py` | Reexporta la API pública: `Vectorization`, `vectorize_file`, `run_batch`, `VectorizationInterface`, `VectorizationABC`, `Vector`, `VectorizationData`, `get_default_output_dir`, `VectorizationError`. |
| `interface.py` | Protocolo público (`VectorizationInterface`) y clase base abstracta (`VectorizationABC`). |
| `base.py` | Fachada pública (`Vectorization`) y funciones de conveniencia (`vectorize_file`, `run_batch`). |
| `internal/domain/entities.py` | Entidades puras: `Vector`, `VectorizationData`, `get_default_output_dir`. |
| `internal/domain/exceptions.py` | Excepciones propias: `VectorizationError`, `EmbeddingAPIError`, `InputFileError`, `OutputError`. |
| `internal/application/ports.py` | Puertos: `EmbeddingClient`, `VectorizationWriter`, `EmbeddingReader`. |
| `internal/application/use_cases.py` | Casos de uso: `VectorizeChunksUseCase`, `VectorizeFileUseCase`, `VectorizeBatchUseCase`. |
| `internal/infrastructure/embedding.py` | Adaptadores: `LlamaEmbeddingClient` (Gemma 2 vía llama.cpp), `LocalEmbeddingClient` y `GoogleEmbeddingClient`. |
| `internal/infrastructure/persistence.py` | Adaptadores: `FileEmbeddingReader`, `FileVectorizationWriter`. |

### Herramientas

Los únicos scripts son los que arrancan los servidores VLM (`src/ocr/scripts/vlm/`): la
validación del OCR vive en `tests/ocr` y la del conversor en `tests/lexforge`, y
se ejecutan con `pytest`.

Dentro de `lexforge` los anillos se ordenan de dentro hacia fuera:
`internal/domain` no importa nada de fuera; `internal/application` solo conoce
los puertos y el dominio; `internal/infrastructure` implementa los puertos con
PyMuPDF y Markdown; y `base.py` es el único punto que los compone. `lexforge` y
`ocr` no comparten código: cada uno tiene sus tipos (`Line`, `Word`) y sus
utilidades de texto, aunque algunas se parezcan.

`tests/test_architecture.py` verifica los ciclos, el tamaño de los módulos, que
el dominio no importe adaptadores ni frameworks, que la aplicación no importe
adaptadores, que la CLI use solo la API pública y que ningún anillo interno se
use fuera de su paquete ni de sus unit tests (la suite de integración del OCR
solo usa la API pública); `tests/test_test_style.py` es una meta-prueba que
verifica que cada test declara los bloques `# ARRANGE`, `# ACT` (una sola
sentencia) y `# ASSERT` en ese orden, para que el formato no se degrade con
futuros cambios. Las pruebas de integración y de componente del OCR usan
`# GIVEN`, `# WHEN` y `# THEN`.

## Decisiones conservadoras

La regla de oro es **transcribir, no corregir**: el conversor reproduce el
documento, incluidas sus propias erratas.

- El OCR **no corrige con diccionario**: el texto lo lee Surya OCR 2.5 como
  lector único. Las erratas del autor (`asatjos`, `realizar`) se conservan salvo
  que el modelo las lea de otra forma.
- Sí se reconstruye la **maquetación**, que no es contenido: se eliminan los
  guiones de corte (`supervi-` + `sió` → `supervisió`) y el guion blando, se
  normalizan ligaduras y espacios, y se descartan cabeceras, folios y sellos.
- El guión solo se elimina cuando hay evidencia de corte: continuación en
  minúscula o versales partidas (`ADMINIS-` + `TRACIÓ`). Un guión de compuesto
  (`vice-` + `President`) se conserva, igual que las rayas `–`/`—`, que nunca
  se comen el carácter.
- Sin guión no se une nada: unir a ciegas produce palabras inventadas
  (`classificada` + `la industrial` → `classificadala industrial`).
- No se reescriben números de artículo ni de apartado; solo se normaliza la
  numeración escrita con palabras (`Artículo tercero` → `Artículo 3.`).
- `0/O` y `l/1/I` solo se decodifican en contextos inequívocos (cifras y
  números de artículo): es un error de lectura del OCR, no del documento.
- Las firmas personales se conservan; solo se eliminan sellos y metadatos
  electrónicos (`CSV`, `signat electrònicament`, URLs).
- Una página escaneada sin capa de texto no se inventa: se deja vacía y se
  avisa en el informe.

## OCR (paquete `ocr`)

El paquete `ocr` lee imágenes; `lexforge` no lo usa.

- **Partes de la página**: PP-DocLayoutV3 separa cabecera, columnas y pie, y
  cada parte se lee por separado, en orden de lectura.
- **Imagen**: antes de nada, el papel gris o con sombras se lleva a blanco
  (dividiendo por una estimación del fondo); una página ya blanca no se toca.
- **Trozos**: Surya reduce por dentro lo que recibe y una columna de página
  entera llegaba con la x a 10-13 px. Las partes largas se cortan entre
  renglones en trozos que no tengan que reducir; las muy anchas no, porque los
  trozos serían tiras de pocos renglones y se leen peor (`ocr/internal/tiles.py`).
- **Texto**: Surya OCR 2.5 lee cada trozo como lector único; se descarta la
  lectura que entra en bucle.
- **Renglones**: PP-OCRv6 da las cajas; cada párrafo del VLM ocupa los renglones
  cuyo ancho cuadra con sus caracteres, así ninguna palabra cruza un salto.
- **Párrafos**: la sangría sale de la posición de cada línea respecto al margen
  de su columna, y las líneas en blanco de la distancia entre renglones medida
  en la imagen, agrupada por parecido.

Medición sobre el banco de validación (`tests/ocr/integration_tests`: 27
imágenes, 601 líneas transcritas a mano), con las comprobaciones de la suite:

| Motor | CER | Acentos | Líneas que faltan | Sangría mal | Hueco mal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tesseract + docTR + léxico (anterior) | 0,053 | 0,070 | 198 | 48/517 | 12/504 |
| PaddleOCR-VL + LightOnOCR + PP-OCRv6 (anterior) | 0,007 | 0,028 | 166 | 43/513 | 12/493 |
| Surya OCR 2.5 + PP-OCRv6 (actual) | **0,0023** | **0,0124** | **62** | **14/459** | **6/448** |

Las diferencias que quedan son sobre todo de ortografía modernizada por los VLM
y erratas del original que no reproducen. Un léxico catalán (Hunspell) bajaría
el error de acentos a 0,016, pero cambiaba mal el texto en castellano
(`Administración` → `Administració`) y se retiró.

Con la transcripción revisada, el troceado y la normalización del fondo bajan el
CER de la suite de 0,0065 a 0,0053 y el error de acentos de 0,026 a 0,021; las
diferencias de texto pasan de 142 a 121 y las de sangría de 18 a 13, y los huecos
de 5 a 6. Se probaron y descartaron, por empeorar: subir el límite de píxeles de
PaddleOCR-VL a 2,8 M (CER 0,0127), trocear en tiras de 450 px (0,0100), reescalar
la x a 35 px, reforzar el contraste de la tinta y quitar el ruido (rompía una tabla).
Las salidas de los tres modelos (partes de la página, renglones y texto de los
VLM) se guardan en `~/.cache/lexforge/ocr` por hash de la imagen, modelo e
instrucción (`ocr/internal/cache.py`): leer otra vez una página no vuelve a
ejecutar ningún modelo. Solo se guarda la salida en bruto de cada modelo, así
que cambiar el código que la interpreta no deja resultados viejos.
`LEXFORGE_CACHE_DIR` cambia la carpeta y `LEXFORGE_DISABLE_OCR_CACHE=1` la
desactiva (por ejemplo, para medir los modelos o tras actualizar uno sin
cambiarle el nombre). Los detectores (PP-DocLayoutV3 y PP-OCRv6) se cargan la
primera vez que hay que ejecutarlos: con la caché caliente no se cargan.
Los dos detectores corren en la GPU si sus bibliotecas la ven (`LEXFORGE_DEVICE`):
por página, partes de ~13 s a 0,1 s y renglones de ~4 s a 0,2 s. Comparten
proceso y DLL de CUDA, así que cuDNN tiene que ser la misma versión en PyTorch y
en Paddle (`requirements.txt`). Arrancar en frío con GPU cuesta unos 3,5 min por
proceso en Windows (importar PyTorch y Paddle y cargar los dos modelos), una sola
vez.

Suite de integración (27 imágenes, mismos resultados en frío y en caliente):

| Ejecución | Suite | OCR de las imágenes |
| --- | ---: | ---: |
| En frío, detectores en CPU | 825 s | 702 s |
| En frío, detectores en GPU | 816 s | 478 s |
| En caliente | 56 s | 33 s |

## Limitaciones conocidas

Las entradas que hablan de OCR (Vision, Tesseract, escaneos) describen cómo
convertía `lexforge` esos PDFs cuando usaba el paquete `ocr`. Ahora `lexforge`
no tiene OCR y los PDFs escaneados sin capa de texto no se convierten.

- `Constitución española.pdf`: el bloque de firmas final llega partido en
  fragmentos de la capa de texto (`"Mando a todos los"` + `"españoles..."`).
  Ya se reconstruye en una sola línea y las firmas quedan en orden.
- `Ordenança de fires artesanals.pdf` no usa la palabra "Article": sus 16
  artículos son los ítems numerados `1.` … `16.` (el propio texto declara
  "consta de 16 articles"). Se detecta la serie completa 1..N y se emiten como
  `#### Article N.`, con sus subapartados `a)` intactos.
- `Reglament de règim intern del Servei d'Oficials d'Oficis.pdf` es una página
  de BOPB a tres columnas con transparencia del reverso. Se recuperan el orden
  de columnas y los 12 artículos. El texto se transcribe **con sus erratas**
  (`I'O ficina`, `l'esmeada`, `realizar`, `suplêncies`, `abséncia`, `periode`,
  `dieposició`, `editici`, `mitiançant`, `34 hores`, `ssa dei Cap`,
  `feinesseguents`...) y no se corrigen. El perfil se marca `degraded` y Tesseract
  recibe la página binarizada con Otsu; Vision sigue siendo la base porque el
  OCR clásico por sí solo pierde la estructura de columnas. Los apartados
  `d)`/`e)` del artículo 2 y `a)`/`b)` del artículo 9, que el OCR unía en un
  solo párrafo, se separan antes de construir los párrafos. Se revisaron contra
  la imagen los artículos 1–12.
- `Ordenança de guals.pdf` es una máquina de escribir con páginas 4 y 5
  duplicadas. Se detecta el perfil monoespaciado, se elimina la página repetida
  y se recuperan los 26 artículos (el 14 aparece suprimido en el original); el
  capítulo V ya se emite antes de sus artículos 26 y 27.
- `Ordenança de cales i canalitzacions.pdf` contiene una tabla de betunes
  representada con guías de puntos. Se reconstruye como tabla Markdown verificada
  contra la imagen (`40%` calís, `40%` granític, `10%` sorra natural, `10%`
  filer aportació), conservando la frase introductoria. Para ello se emite un
  bloque `kind="table"` que el render escribe sin escapar.
- `Ordenança de neteja.pdf` recupera los artículos 1–89 y el `53 BIS` (90
  encabezados). El encabezado del artículo 56 no aparece en ninguno de los dos
  OCR, pero se infiere porque la numeración de apartados vuelve a empezar en
  `1.` tras un salto vertical claro; el párrafo inicial se conserva como primer
  apartado. Los índices iniciales (`SUMARIO`, `ÍNDICE`, `ÍNDEX`) y los índices
  analíticos finales se eliminan del Markdown.
- `Ordenança de mobiliari urbà.pdf` está rotada y Vision devuelve palabras
  sueltas; se reconstruyen por columna con la proyección de tinta. Las palabras
  pegadas del escaneo (`abonarl'equivalentalaseva`) se separan con `wordfreq`.
- La detección de columnas asume diseños de prensa/BOE. Los cuadros
  presupuestarios de anuncios ajenos (por ejemplo, la página 3 del Reglament)
  se descartan al recortar el anuncio objetivo. Las guías de puntos de índices
  y tablas anchas, compactas o espaciadas (`. ... .. - ..`), se eliminan del
  texto; los puntos suspensivos legítimos (`...`) se conservan.