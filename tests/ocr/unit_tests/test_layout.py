"""Sangría y párrafos deducidos de la geometría de las líneas."""

from __future__ import annotations

from ocr.internal.layout import (
    IndentAnalyzer,
    ParagraphSegmenter,
    join_lines,
    text_left,
)
from ocr.internal.models import Line, Word

HEIGHT = 20.0
PITCH = 30.0
RIGHT = 600.0


def _line(text: str, row: float, left: float = 50.0, right: float = RIGHT, group: int = 0) -> Line:
    top = 100.0 + row * PITCH
    bbox = (left, top, right, top + HEIGHT)
    line = Line(words=[Word(text, bbox, 0.9)], bbox=bbox, size=HEIGHT)
    line.group = group
    return line


def test_hyphenated_line_break_is_joined_without_the_hyphen():
    # ARRANGE
    texts = ["las Comunidades Autó-", "nomas podrán asumir"]

    # ACT
    text = join_lines(texts)

    # ASSERT
    assert text == "las Comunidades Autónomas podrán asumir"


def test_hyphen_before_a_capital_is_kept():
    # ARRANGE
    texts = ["el tècnic-", "Administratiu"]

    # ACT
    text = join_lines(texts)

    # ASSERT
    assert text == "el tècnic- Administratiu"


def test_first_line_indent_starts_a_new_paragraph():
    # ARRANGE
    lines = [
        _line("Les presents ordenances tenen com objectiu", 0, left=80),
        _line("la regulació de les situacions següents.", 1, right=450),
        _line("Els ciutadans estan obligats al compliment", 2, left=80),
        _line("de la present Ordenança.", 3, right=300),
    ]

    # ACT
    paragraphs = ParagraphSegmenter().segment(lines)

    # ASSERT
    assert [len(paragraph.lines) for paragraph in paragraphs] == [2, 2]
    assert [paragraph.indent for paragraph in paragraphs] == [1, 1]


def test_deeper_item_gets_a_deeper_level():
    # ARRANGE
    lines = [
        _line("Artículo 148", 0, left=50, right=200),
        _line("1. Las Comunidades Autónomas podrán asumir", 1, left=80),
        _line("en las siguientes materias:", 2, right=350),
        _line("1.ª Organización de sus instituciones.", 3, left=110, right=500),
    ]

    # ACT
    paragraphs = ParagraphSegmenter().segment(lines)

    # ASSERT
    assert [paragraph.text for paragraph in paragraphs] == [
        "Artículo 148",
        "1. Las Comunidades Autónomas podrán asumir en las siguientes materias:",
        "1.ª Organización de sus instituciones.",
    ]
    assert [paragraph.indent for paragraph in paragraphs] == [0, 1, 2]


def test_vertical_gap_marks_a_blank_line():
    # ARRANGE
    lines = [
        _line("Primer párrafo que acaba aquí.", 0),
        _line("Segon paràgraf després d'un espai.", 2),
    ]

    # ACT
    paragraphs = ParagraphSegmenter().segment(lines)

    # ASSERT
    assert [paragraph.space_before for paragraph in paragraphs] == [False, True]


def test_short_line_closing_a_sentence_ends_the_paragraph():
    # ARRANGE
    lines = [
        _line("La primera frase ocupa tota la línia i", 0),
        _line("acaba aquí.", 1, right=200),
        _line("Un altre paràgraf sense sagnat.", 2),
    ]

    # ACT
    paragraphs = ParagraphSegmenter().segment(lines)

    # ASSERT
    assert len(paragraphs) == 2


def test_hyphen_at_the_end_of_a_short_line_never_closes_the_paragraph():
    # ARRANGE
    lines = [
        _line("supervisar diàriament les cal-", 0, right=300),
        _line("deres i la calefacció.", 1),
    ]

    # ACT
    paragraphs = ParagraphSegmenter().segment(lines)

    # ASSERT
    assert [paragraph.text for paragraph in paragraphs] == ["supervisar diàriament les calderes i la calefacció."]


def test_a_short_line_followed_by_lowercase_is_not_broken():
    # ARRANGE
    lines = [
        _line("1. Text.", 0, left=50, right=200),
        _line("2. En la", 1, left=50, right=150),
        _line("urbanització de carrers nous, amb", 2, left=80, right=550),
    ]

    # ACT
    paragraphs = ParagraphSegmenter().segment(lines)

    # ASSERT
    assert [len(paragraph.lines) for paragraph in paragraphs] == [1, 2]


def test_dash_after_a_closed_full_line_starts_a_list_item():
    # ARRANGE
    lines = [
        _line("1.1. Materials i oficis de la construcció:", 0, left=50, right=590),
        _line("—Manyans (instal·ladors): sense potència i,", 1, left=50),
        _line("amb o sense emmagatzematge.", 2, left=50, right=300),
    ]

    # ACT
    paragraphs = ParagraphSegmenter().segment(lines)

    # ASSERT
    assert [len(paragraph.lines) for paragraph in paragraphs] == [1, 2]


def test_columns_are_measured_against_their_own_margin():
    # ARRANGE
    lines = [
        _line("Columna esquerra al marge", 0, left=50, right=300, group=0),
        _line("Columna dreta al seu marge", 0, left=350, right=600, group=1),
    ]

    # ACT
    paragraphs = ParagraphSegmenter().segment(lines)

    # ASSERT
    assert [paragraph.indent for paragraph in paragraphs] == [0, 0]


def test_margin_ignores_a_single_noise_line_further_left():
    # ARRANGE
    lines = [
        _line("| inferior a l'1,50 metres", 0, left=5),
        _line("mateixa serà en la seva totalitat", 1, left=50),
        _line("de formigó de 10 cm. de gruix", 2, left=52),
    ]

    # ACT
    margin = IndentAnalyzer().margin(lines)

    # ASSERT
    assert margin == 50


def test_centered_heading_is_level_zero():
    # ARRANGE
    lines = [
        _line("CAPITOL CINQUE", 0, left=250, right=400),
        _line("Pr. 1.- Aquell que construeixi un gual o assenyali", 1, left=80),
        _line("una reserva especial sense haver obtingut llicència.", 2, left=50, right=450),
    ]

    # ACT
    paragraphs = ParagraphSegmenter().segment(lines)

    # ASSERT
    assert [paragraph.indent for paragraph in paragraphs] == [0, 1]


def test_hanging_indent_is_one_paragraph_at_the_level_of_its_first_line():
    # ARRANGE
    # Geometría de la imagen 01: ``1.`` al margen y su continuación más
    # adentro; cada ``1.ª`` un nivel más adentro y su continuación, otro más.
    # El nivel es el del marcador (primera línea), no el de la continuación.
    lines = [
        _line("Artículo 148", 0, left=42, right=268),
        _line("1. Las Comunidades Autónomas podrán asumir competencias", 1, left=47),
        _line("en las siguientes materias:", 2, left=115, right=300),
        _line("2.ª Las alteraciones de los términos municipales compren-", 3, left=115),
        _line("didos en su territorio y, en general, las funciones", 4, left=198),
        _line("legislación sobre Régimen Local.", 5, left=199, right=400),
        _line("3.ª Ordenación del territorio, urbanismo y vivienda.", 6, left=115, right=520),
    ]

    # ACT
    paragraphs = ParagraphSegmenter().segment(lines)

    # ASSERT
    assert [paragraph.text[:10] for paragraph in paragraphs] == [
        "Artículo 1",
        "1. Las Com",
        "2.ª Las al",
        "3.ª Ordena",
    ]
    assert [paragraph.indent for paragraph in paragraphs] == [0, 0, 1, 1]


def _drift_indents(analyzer, lines, indented):
    tolerance = analyzer.tolerance(lines)
    trend = analyzer.trend(lines)
    margin = analyzer.margin(lines, trend)
    levels = analyzer.levels(lines, [lines[0], indented], trend)
    return (
        trend,
        analyzer.level_of(lines[0], margin, levels, tolerance, trend),
        analyzer.level_of(indented, margin, levels, tolerance, trend),
    )


def test_a_tilted_column_drift_is_removed_before_measuring_indent():
    # ARRANGE
    lines = [_line(f"Cos {index}", index, left=122.0 - 2.0 * index) for index in range(12)]
    indented = _line("Paràgraf sangrat", 12, left=122.0 - 2.0 * 12 + 40.0)
    lines.append(indented)

    # ACT
    trend, body, tilted = _drift_indents(IndentAnalyzer(), lines, indented)

    # ASSERT
    assert trend is not None
    assert body == 0 and tilted == 1


def test_speck_before_the_first_word_does_not_hide_the_indent():
    # ARRANGE
    # Una mota (``.``, poca confianza) a la izquierda de la primera palabra
    # corre la caja de la línea y la deja al margen.
    speck_box = (50.0, 100.0 + 2 * PITCH, 55.0, 100.0 + 2 * PITCH + HEIGHT)
    text_box = (110.0, 100.0 + 2 * PITCH, RIGHT, 100.0 + 2 * PITCH + HEIGHT)
    indented = Line(
        words=[Word(".", speck_box, 0.4), Word("Tanmateix, podeu interposar", text_box, 0.95)],
        bbox=(50.0, 100.0 + 2 * PITCH, RIGHT, 100.0 + 2 * PITCH + HEIGHT),
        size=HEIGHT,
    )
    indented.group = 0
    lines = [
        _line("Els ciutadans estan obligats al compliment", 0),
        _line("de la present Ordenança.", 1, right=300),
        indented,
        _line("de la present Ordenança.", 3, right=300),
    ]

    # ACT
    paragraphs = ParagraphSegmenter().segment(lines)

    # ASSERT
    assert [paragraph.indent for paragraph in paragraphs] == [0, 1]


def _sized_line(text: str, top: float, height: float) -> Line:
    bbox = (50.0, top, RIGHT, top + height)
    line = Line(words=[Word(text, bbox, 0.9)], bbox=bbox, size=height)
    line.group = 0
    return line


def test_height_noise_inside_a_vlm_paragraph_does_not_split_it():
    # ARRANGE
    # Las cajas de PP-OCRv6 varían de altura entre renglones del mismo párrafo.
    lines = [
        _sized_line("Les presents ordenances tenen com objectiu la regulació", 0.0, 53.0),
        _sized_line("de les situacions següents que s'exposen a continuació.", 53.0, 73.0),
    ]
    for line in lines:
        line.tile = 0
        line.paragraph = 0

    # ACT
    paragraphs = ParagraphSegmenter().segment(lines)

    # ASSERT
    assert len(paragraphs) == 1


def test_height_change_without_a_vlm_paragraph_still_splits():
    # ARRANGE
    lines = [
        _sized_line("Les presents ordenances tenen com objectiu la regulació", 0.0, 53.0),
        _sized_line("de les situacions següents que s'exposen a continuació.", 53.0, 73.0),
    ]

    # ACT
    paragraphs = ParagraphSegmenter().segment(lines)

    # ASSERT
    assert len(paragraphs) == 2


def test_confident_single_letter_is_not_a_speck():
    # ARRANGE
    box = (50.0, 100.0, 70.0, 100.0 + HEIGHT)
    rest = (95.0, 100.0, RIGHT, 100.0 + HEIGHT)
    line = Line(
        words=[Word("a", box, 0.9), Word("totalitat del deute", rest, 0.95)],
        bbox=(50.0, 100.0, RIGHT, 100.0 + HEIGHT),
        size=HEIGHT,
    )

    # ACT
    left = text_left(line)

    # ASSERT
    assert left == 50.0
