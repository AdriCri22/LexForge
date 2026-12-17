"""Preprocesado de la página antes de dividirla y leerla: inclinación, tamaño y rayas.

Cinco pasos independientes, todos con degradación elegante si faltan
``numpy``/``opencv``:

* :func:`drop_color_ink`: borra sellos y bolígrafo de color antes de pasar a grises.
* :func:`rectify_perspective`: recorta y endereza la página de una foto sobre un fondo distinto.
* :func:`deskew`: corrige la inclinación del escaneo (perfil de proyección).
* :func:`rescale_to_x_height`: lleva la altura de la ``x`` a 25-35 px; es la
  escala a la que se midieron el detector de partes, el de líneas y los VLM en el
  banco de validación.
* :func:`remove_rules`: borra subrayados y rayas horizontales largas.
* :func:`normalize_background`: lleva a blanco el papel gris o con sombras.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - depende del entorno
    cv2 = None
    np = None

# Rango de altura de la x (px) al que se lleva la página.
X_HEIGHT_MIN = 25
X_HEIGHT_MAX = 35
X_HEIGHT_TARGET = 30
# Límites del reescalado y de píxeles totales (los escaneos grandes ya van a 300 ppp).
_MIN_FACTOR = 0.5
_MAX_FACTOR = 3.0
_MAX_PIXELS = 40_000_000
# Inclinaciones fuera de este rango son otra cosa (página girada) y no se tocan. A 8° el
# CER medido pasaba de 56 % a 2 % al ampliar el rango desde ±5°.
MAX_SKEW_DEGREES = 15.0
_MIN_SKEW_DEGREES = 0.15


# Fondo: se normaliza si el papel (mediana lejos de la tinta) no es blanco o si su
# nivel varía mucho a lo largo de la página (sombras, manchas, el lomo de un libro).
PAPER_WHITE = 245
PAPER_MAX_VARIATION = 12
# El papel se estima a 1/8 de tamaño con un cierre (borra la tinta) y una mediana.
_BACKGROUND_SHRINK = 8
_BACKGROUND_CLOSE = 7
_BACKGROUND_MEDIAN = 15

# Contraste: diferencia entre la mediana del papel y la de la tinta (umbral de
# Otsu). Las páginas de fotocopia clara del banco quedan en 91-125 y el resto en
# 156 o más. Solo las de contraste bajo se estiran, con los percentiles 1 y 99.
LOW_CONTRAST = 140.0
_CONTRAST_BLACK_PERCENTILE = 1.0
_CONTRAST_WHITE_PERCENTILE = 99.0


def available() -> bool:
    return cv2 is not None and np is not None


def _to_array(image):
    return np.asarray(image.convert("L"), dtype=np.uint8)


def _to_image(array):
    from PIL import Image

    return Image.fromarray(array, mode="L")


def _ink_mask(gray):
    """Tinta como 1, con Otsu global; solo para medir, no para reconocer."""
    _, binary = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return binary


def ink_edges(image, boxes: Sequence[tuple[float, float, float, float]]):
    """Ajusta los bordes horizontales de ``boxes`` a la tinta real de ``image``.

    Ignora columnas con muy poca tinta (motas sueltas) para no mover el borde
    izquierdo/derecho de una línea por ruido del escaneo.
    """
    if not available() or not boxes:
        return list(boxes)
    gray = _to_array(image)
    ink = _ink_mask(gray)
    height, width = ink.shape
    result = []
    for x0, y0, x1, y1 in boxes:
        left, top = max(0, round(x0)), max(0, round(y0))
        right, bottom = min(width, round(x1)), min(height, round(y1))
        if right <= left or bottom <= top:
            result.append((x0, y0, x1, y1))
            continue
        crop = ink[top:bottom, left:right]
        columns = crop.sum(axis=0)
        minimum = max(1, round(0.05 * (bottom - top)))
        found = np.flatnonzero(columns >= minimum)
        if found.size:
            result.append((float(left + found[0]), y0, float(left + found[-1] + 1), y1))
        else:
            result.append((x0, y0, x1, y1))
    return result


def estimate_skew(gray) -> float:
    """Ángulo (grados, convención de ``cv2``) que enderezaría el texto.

    Maximiza la nitidez del perfil de proyección horizontal: con las líneas
    horizontales, las filas con tinta y las vacías alternan al máximo.
    Devuelve 0 si hay poca tinta o el resultado cae fuera de ±15°.
    """
    scale = min(1.0, 1000.0 / max(gray.shape))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ink = _ink_mask(small)
    if ink.mean() < 0.002:
        return 0.0
    height, width = ink.shape
    center = (width / 2.0, height / 2.0)

    def sharpness(angle: float) -> float:
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(ink, matrix, (width, height), flags=cv2.INTER_LINEAR)
        profile = rotated.sum(axis=1, dtype=np.float64)
        return float(np.square(np.diff(profile)).sum())

    coarse = [a / 2.0 for a in range(-int(MAX_SKEW_DEGREES * 2), int(MAX_SKEW_DEGREES * 2) + 1)]
    best = max(coarse, key=sharpness)
    fine = [best + step / 10.0 for step in range(-5, 6)]
    best = max(fine, key=sharpness)
    if abs(best) > MAX_SKEW_DEGREES or sharpness(best) <= sharpness(0.0) * 1.001:
        return 0.0
    return round(best, 2)


def deskew(image) -> tuple[object, float]:
    """Imagen enderezada y ángulo aplicado; la misma imagen si no hace falta."""
    if not available():
        return image, 0.0
    gray = _to_array(image)
    angle = estimate_skew(gray)
    if abs(angle) < _MIN_SKEW_DEGREES:
        return image, 0.0
    height, width = gray.shape
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(
        gray,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return _to_image(rotated), angle


def estimate_x_height(gray) -> int:
    """Altura típica de las minúsculas sin ascendentes, en píxeles (0 si no hay).

    Descarta los componentes que tocan el borde (ruido de margen o lomo), exige
    un ancho mínimo y una relación de aspecto de letra, y pondera el histograma
    por área: en una fotocopia ruidosa las motas pueden ser más numerosas que las
    letras, pero suman mucha menos tinta.
    """
    ink = _ink_mask(gray)
    height, width = ink.shape
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if count <= 1:
        return 0
    left = stats[1:, cv2.CC_STAT_LEFT]
    top = stats[1:, cv2.CC_STAT_TOP]
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    widths = stats[1:, cv2.CC_STAT_WIDTH]
    areas = stats[1:, cv2.CC_STAT_AREA]
    border = (left <= 0) | (top <= 0) | (left + widths >= width) | (top + heights >= height)
    keep = (
        ~border
        & (heights >= 4)
        & (heights <= height * 0.2)
        & (widths >= 2)
        & (widths <= heights * 2.5)
    )
    heights = heights[keep]
    areas = areas[keep]
    if heights.size < 30:
        return 0
    histogram = np.bincount(heights, weights=areas.astype(np.float64)).astype(np.float64)
    smooth = np.convolve(histogram, [1.0, 2.0, 1.0], mode="same")
    peak = int(np.argmax(smooth))
    order = np.argsort(heights)
    cumulative = np.cumsum(areas[order])
    median_height = float(heights[order][np.searchsorted(cumulative, cumulative[-1] / 2.0)])
    if peak < 0.25 * median_height:
        return 0
    return peak


def rescale_factor(x_height: int, pixels: int = 0) -> float:
    """Factor que lleva ``x_height`` al rango objetivo; 1.0 si ya está dentro."""
    if x_height <= 0 or X_HEIGHT_MIN <= x_height <= X_HEIGHT_MAX:
        return 1.0
    factor = max(_MIN_FACTOR, min(_MAX_FACTOR, X_HEIGHT_TARGET / float(x_height)))
    if pixels and pixels * factor * factor > _MAX_PIXELS:
        factor = math.sqrt(_MAX_PIXELS / float(pixels))
    return factor


def rescale_to_x_height(image) -> tuple[object, float]:
    """Reescala la imagen para que la x mida 25-35 px; devuelve el factor usado."""
    if not available():
        return image, 1.0
    gray = _to_array(image)
    factor = rescale_factor(estimate_x_height(gray), gray.shape[0] * gray.shape[1])
    if abs(factor - 1.0) < 0.05:
        return image, 1.0
    size = (max(1, round(gray.shape[1] * factor)), max(1, round(gray.shape[0] * factor)))
    interpolation = cv2.INTER_CUBIC if factor > 1.0 else cv2.INTER_AREA
    return _to_image(cv2.resize(gray, size, interpolation=interpolation)), factor


# Rayas: longitud mínima (en alturas de la x) de un trazo horizontal continuo
# para ser una raya y no parte de una palabra: un subrayado cruza varias.
RULE_MIN_HORIZONTAL = 10.0
RULE_MAX_THICKNESS = 0.35


def rule_mask(gray):
    """Máscara (bool) de las rayas horizontales largas: subrayados y rayas de tabla.

    Apertura morfológica con un elemento estructurante largo y de un píxel de
    alto: solo sobrevive la tinta que forma un trazo continuo más largo que
    cualquier palabra. Se descartan los trazos gruesos (bloques de tinta,
    ilustraciones) con :data:`RULE_MAX_THICKNESS`.
    """
    xh = estimate_x_height(gray) or X_HEIGHT_TARGET
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, int(RULE_MIN_HORIZONTAL * xh)), 1))
    opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    limit = max(2, int(RULE_MAX_THICKNESS * xh))
    mask = np.zeros(gray.shape, dtype=bool)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_HEIGHT] <= limit:
            mask |= labels == index
    return mask


def paper_level(gray) -> tuple[float, float]:
    """Nivel del papel (mediana lejos de la tinta) y cuánto varía a gran escala (percentil 95 menos 5)."""
    ink = _ink_mask(gray)
    far = cv2.dilate(ink, np.ones((5, 5), np.uint8)) == 0
    paper = gray[far] if far.any() else gray.ravel()
    small = _shrink(gray)
    closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    return float(np.median(paper)), float(np.percentile(closed, 95) - np.percentile(closed, 5))


def normalize_background(image) -> tuple[object, bool]:
    """La página con el papel a blanco, dividida por una estimación del fondo; y si se cambió.

    Un fondo gris o con sombras llega a los VLM con poco contraste y desplaza los
    bordes que ve el detector de renglones. Medido en el banco de validación, con
    el troceado de ``tiles``: CER de 0,0057 a 0,0053, error de acentos de 0,025 a
    0,021 y fallos de sangría de 19 a 13. Una página ya blanca no se toca.
    """
    if not available():
        return image, False
    gray = _to_array(image)
    level, variation = paper_level(gray)
    if level >= PAPER_WHITE and variation <= PAPER_MAX_VARIATION:
        return image, False
    closed = cv2.morphologyEx(_shrink(gray), cv2.MORPH_CLOSE, np.ones((_BACKGROUND_CLOSE,) * 2, np.uint8))
    paper = cv2.resize(cv2.medianBlur(closed, _BACKGROUND_MEDIAN), gray.shape[::-1], interpolation=cv2.INTER_CUBIC)
    return _to_image(cv2.divide(gray, np.maximum(paper, 1), scale=255)), True


def _shrink(gray):
    height, width = gray.shape
    size = (max(1, width // _BACKGROUND_SHRINK), max(1, height // _BACKGROUND_SHRINK))
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


def contrast(gray) -> float:
    """Diferencia entre la mediana del papel y la de la tinta; 0 si no hay tinta."""
    _, binary = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    ink = binary == 1
    fraction = float(ink.mean())
    if fraction < 0.002 or fraction > 0.8:
        return 0.0
    return float(np.median(gray[~ink]) - np.median(gray[ink]))


def enhance_contrast(image) -> tuple[object, bool]:
    """La página con el contraste estirado si es bajo; sin cambios si ya contrasta.

    El estiramiento lineal entre los percentiles 1 y 99 oscurece la tinta y
    aclara el papel sin binarizar, así que conserva el grosor original del trazo.
    """
    if not available():
        return image, False
    gray = _to_array(image)
    if contrast(gray) >= LOW_CONTRAST:
        return image, False
    low = float(np.percentile(gray, _CONTRAST_BLACK_PERCENTILE))
    high = float(np.percentile(gray, _CONTRAST_WHITE_PERCENTILE))
    if high - low < 1.0:
        return image, False
    scale = 255.0 / (high - low)
    stretched = np.clip((gray.astype(np.float32) - low) * scale, 0, 255).astype(np.uint8)
    return _to_image(stretched), True


def remove_rules(image):
    """Borra las rayas horizontales largas reconstruyendo lo que hay debajo.

    Un subrayado que toca el texto corta o borra letras al leerlo; las rayas de
    una tabla salen como ``_`` o ``—``.
    """
    if not available():
        return image, 0
    gray = _to_array(image)
    mask = rule_mask(gray)
    pixels = int(mask.sum())
    if not pixels:
        return image, 0
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
    # Inpainting en vez de pintar con el color del papel: donde la raya cruza
    # una letra, el trazo se reconstruye con los píxeles de los lados.
    cleaned = cv2.inpaint(gray, mask, 3, cv2.INPAINT_TELEA)
    return _to_image(cleaned), pixels


# Tinta de color: saturación y brillo mínimos de un píxel que no es negro ni gris.
_COLOR_SATURATION = 70
_COLOR_VALUE = 70
# Foto: el fondo se estima en el borde de la imagen y el papel es lo que lo supera en este margen.
_DESK_MARGIN = 35
_PAGE_AREA = (0.35, 0.97)
_PERSPECTIVE_SIZE = 1000.0
_INK_ERASER = 25


def drop_color_ink(image):
    """La página en grises con la tinta de color en blanco; una imagen que no es RGB no se toca.

    Un sello o un trazo de bolígrafo sobre el texto llega a los VLM mezclado con él;
    el texto negro y gris tiene saturación baja y se conserva.
    """
    if not available() or image.mode != "RGB":
        return image
    rgb = np.asarray(image)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    colored = (hsv[..., 1] > _COLOR_SATURATION) & (hsv[..., 2] > _COLOR_VALUE)
    colored = cv2.dilate(colored.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray[colored] = 255
    return _to_image(gray)


def rectify_perspective(image) -> tuple[object, bool]:
    """La página recortada y en planta si se ve sobre un fondo más oscuro; y si se cambió.

    Una imagen cuyo papel ocupa todo el cuadro (un escaneo) no tiene contorno de
    página y se devuelve igual.
    """
    if not available():
        return image, False
    gray = _to_array(image)
    corners = _page_corners(gray)
    if corners is None:
        return image, False
    return _to_image(_flatten(gray, corners)), True


def _page_corners(gray):
    """Las cuatro esquinas de la página en píxeles de ``gray``, o ``None`` si no se ve una."""
    scale = min(1.0, _PERSPECTIVE_SIZE / max(gray.shape))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    contours, _ = cv2.findContours(_paper_mask(small), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    outline = max(contours, key=cv2.contourArea)
    low, high = _PAGE_AREA
    if not low < cv2.contourArea(outline) / small.size < high:
        return None
    corners = cv2.approxPolyDP(outline, 0.02 * cv2.arcLength(outline, True), True)
    return corners.reshape(-1, 2).astype(np.float32) / scale if len(corners) == 4 else None


def _paper_mask(small):
    """Papel como 255: lo que supera al fondo del borde, con la tinta cerrada para que no cuente."""
    closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((_INK_ERASER,) * 2, np.uint8))
    blurred = cv2.GaussianBlur(closed, (9, 9), 0)
    edge = np.concatenate([blurred[:3].ravel(), blurred[-3:].ravel(), blurred[:, :3].ravel(), blurred[:, -3:].ravel()])
    mask = ((blurred > np.median(edge) + _DESK_MARGIN) * 255).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))


def _flatten(gray, corners):
    sums, differences = corners.sum(axis=1), np.diff(corners, axis=1).ravel()
    top_left, bottom_right = corners[np.argmin(sums)], corners[np.argmax(sums)]
    top_right, bottom_left = corners[np.argmin(differences)], corners[np.argmax(differences)]
    width = int(max(np.linalg.norm(bottom_right - bottom_left), np.linalg.norm(top_right - top_left)))
    height = int(max(np.linalg.norm(top_right - bottom_right), np.linalg.norm(top_left - bottom_left)))
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    matrix = cv2.getPerspectiveTransform(np.array([top_left, top_right, bottom_right, bottom_left], np.float32), target)
    return cv2.warpPerspective(gray, matrix, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
