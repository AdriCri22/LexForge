from __future__ import annotations

import copy

from PIL import Image, ImageDraw

from ocr.internal.models import Line, Word
from ocr.internal.page import RegionReading, with_paragraphs
from ocr.internal.regions import LayoutBlock, PageRegion
from ocr.internal.spacing import (
    SpacedParagraph,
    SpacingSegmenter,
    blank_lines,
    gap_levels,
    level_of,
    render,
)


def _line(text: str, top: float, height: float = 20.0, left: float = 10.0) -> Line:
    bbox = (left, top, left + 300.0, top + height)
    return Line(words=[Word(text, bbox, 0.9)], bbox=bbox, size=height)


def _page(rows: list[float], width: int = 400) -> Image.Image:
    """Imagen con un renglón de «letras» (bloques de 14 px) por cada línea base."""
    image = Image.new("L", (width, int(max(rows)) + 60), 255)
    draw = ImageDraw.Draw(image)
    for baseline in rows:
        for x in range(20, 320, 22):
            draw.rectangle((x, baseline - 14, x + 14, baseline), fill=0)
    return image


def test_the_smallest_repeated_gap_is_level_zero_and_larger_groups_count_up():
    # ARRANGE
    distances = [30.0] * 10 + [31.0, 29.5] + [60.0, 61.0] + [90.0]

    # ACT
    base, levels = gap_levels(distances)

    # ASSERT
    assert 29.5 <= base <= 31.0
    assert [level_of(value, levels) for value in (30.0, 60.5, 90.0)] == [0, 1, 2]


def test_a_single_small_outlier_does_not_become_the_line_pitch():
    # ARRANGE
    distances = [12.0] + [30.0] * 8 + [60.0]

    # ACT
    _, levels = gap_levels(distances)

    # ASSERT
    assert level_of(12.0, levels) == 0
    assert level_of(30.0, levels) == 0
    assert level_of(60.0, levels) == 1


def test_without_image_the_ocr_boxes_set_the_gaps():
    # ARRANGE
    lines = [_line("a", 0), _line("b", 30), _line("c", 60), _line("d", 120), _line("e", 150)]

    # ACT
    blanks = blank_lines(lines)

    # ASSERT
    assert [blanks[id(line)] for line in lines[1:]] == [0, 0, 1, 0]


def test_a_line_the_ocr_lost_is_not_read_as_a_gap():
    # ARRANGE
    # la imagen tiene seis renglones seguidos; el OCR no leyó el cuarto.
    rows = [40.0 + 30.0 * index for index in range(6)]
    image = _page(rows)
    lines = [_line(text, row - 16) for text, row in zip("abcef", rows[:3] + rows[4:])]

    # ACT
    blanks = blank_lines(lines, image)

    # ASSERT
    assert all(blanks[id(line)] == 0 for line in lines[1:])


def test_an_unmapped_line_uses_its_ocr_position_for_the_next_gap():
    # ARRANGE
    # La imagen tiene un hueco de renglón, pero el OCR sí leyó texto en medio.
    rows = [40.0, 70.0, 130.0, 160.0]
    image = _page(rows)
    tops = [row - 16 for row in (40.0, 70.0, 100.0, 130.0, 160.0)]
    lines = [_line(text + ".", top) for text, top in zip("abcde", tops)]

    # ACT
    blanks = blank_lines(lines, image)

    # ASSERT
    assert [blanks[id(line)] for line in lines[1:]] == [0, 0, 0, 0]


def _scaled(line: Line, factor: float) -> Line:
    x0, y0, x1, y1 = line.bbox
    box = (x0 * factor, y0 * factor, x1 * factor, y1 * factor)
    return Line(words=[Word(line.text, box, 0.9)], bbox=box, size=line.size * factor)


def _reading(lines: list[Line]) -> RegionReading:
    whole = LayoutBlock("text", (0.0, 0.0, 400.0, 300.0), 1.0, 1)
    return RegionReading(PageRegion("column", [whole], order=1), None, lines)


def test_read_regions_measures_gaps_in_pixels_when_boxes_are_in_page_units():
    # ARRANGE
    # cajas en puntos (0,5 por píxel), como las de una página de PDF.
    rows = [40.0, 70.0, 100.0, 160.0, 190.0]
    image = _page(rows)
    lines = [_scaled(_line(text + ".", row - 16), 0.5) for text, row in zip("abcde", rows)]
    reading = _reading(lines)

    # ACT
    [measured], _ = with_paragraphs([reading], image, 0, 0.5, 0.5)

    # ASSERT
    opened = [paragraph for paragraph in measured.paragraphs if paragraph.lines[0] is lines[3]]
    assert [paragraph.blank_lines for paragraph in opened] == [1]


def test_measuring_paragraphs_does_not_change_the_lines():
    # ARRANGE
    rows = [40.0, 70.0, 100.0, 160.0, 190.0]
    lines = [_line(text + ".", row - 16) for text, row in zip("abcde", rows)]
    before = copy.deepcopy([(line.text, line.bbox) for line in lines])
    reading = _reading(lines)

    # ACT
    [measured], _ = with_paragraphs([reading], _page(rows), 0, 1.0, 1.0)

    # ASSERT
    assert [(line.text, line.bbox) for line in measured.lines] == before
    assert measured.lines == lines


def test_a_failure_measuring_gaps_keeps_the_reading_and_warns():
    # ARRANGE
    lines = [_line("a.", 20), _line("b.", 50)]
    reading = _reading(lines)
    unreadable = object()  # no es una imagen: medir los huecos falla

    # ACT
    [measured], warnings = with_paragraphs([reading], unreadable, 2, 1.0, 1.0)

    # ASSERT
    assert measured.paragraphs == []
    assert measured.lines == lines
    assert "Página 3" in warnings[0]


def test_respaced_paragraphs_use_the_geometry_of_their_first_line():
    # ARRANGE
    lines = [
        _line("Primer párrafo", 20, left=10),
        _line("Línea sangrada", 50, left=90),
        _line("Otro párrafo", 80, left=10),
    ]
    paragraphs = [SpacedParagraph(lines=[line], indent=0) for line in lines]
    segmenter = SpacingSegmenter()

    # ACT
    segmenter._reindent(lines, paragraphs, paragraphs)

    # ASSERT
    assert [paragraph.indent for paragraph in paragraphs] == [0, 1, 0]


def test_a_blank_line_in_the_image_is_found_and_rendered():
    # ARRANGE
    rows = [40.0, 70.0, 100.0, 160.0, 190.0]
    image = _page(rows)
    lines = [_line(text + ".", row - 16) for text, row in zip("abcde", rows)]

    # ACT
    paragraphs = SpacingSegmenter(image).segment(lines)

    # ASSERT
    assert [paragraph.blank_lines for paragraph in paragraphs if paragraph.lines[0] is lines[3]] == [1]
    assert "\n\n" in render(paragraphs)
