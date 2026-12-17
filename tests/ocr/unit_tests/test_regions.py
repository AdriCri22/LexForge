"""Agrupación de los bloques de PP-DocLayoutV3 en partes de la página."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from ocr.internal.regions import (
    FULL_WIDTH_GROUP,
    WHITE_MARGIN,
    LayoutBlock,
    PageRegion,
    column_groups,
    crop_region,
    group_regions,
    missing_body_ink,
    missing_header_ink,
    reading_order,
)


def _block(label: str, box: tuple[float, float, float, float], order: int = 0) -> LayoutBlock:
    return LayoutBlock(label=label, bbox=box, score=0.9, order=order)


def _summary(regions) -> list[tuple[str, int]]:
    return [(region.kind, len(region.blocks)) for region in regions]


def test_three_column_page_with_header_and_page_number():
    # ARRANGE
    blocks = [
        _block("header", (40, 20, 600, 70)),
        _block("number", (2100, 10, 2300, 50)),
        _block("text", (1600, 300, 2320, 800)),
        _block("text", (40, 300, 770, 800)),
        _block("text", (810, 300, 1550, 800)),
        _block("text", (40, 820, 770, 1300)),
        _block("number", (1100, 3000, 1200, 3050)),
    ]

    # ACT
    regions = group_regions(blocks)

    # ASSERT
    assert _summary(regions) == [
        ("header", 2),
        ("column", 2),
        ("column", 1),
        ("column", 1),
        ("footer", 1),
    ]
    assert [region.order for region in regions] == [1, 2, 3, 4, 5]


def test_title_between_header_and_columns_goes_with_the_header():
    # ARRANGE
    # Página 07: «Administració Local» (``doc_title``) bajo el boletín, encima de
    # las tres columnas pero solapada en horizontal con la del centro.
    blocks = [
        _block("number", (80, 75, 205, 100)),
        _block("header", (455, 75, 1075, 100)),
        _block("header", (1270, 75, 1450, 100)),
        _block("doc_title", (635, 132, 895, 165)),
        _block("doc_title", (205, 250, 390, 280)),
        _block("text", (75, 410, 515, 580)),
        _block("text", (545, 245, 985, 270)),
        _block("text", (545, 275, 985, 390)),
        _block("text", (1015, 245, 1090, 268)),
        _block("text", (1015, 270, 1455, 435)),
    ]

    # ACT
    regions = group_regions(blocks)

    # ASSERT
    assert _summary(regions) == [("header", 4), ("column", 2), ("column", 2), ("column", 2)]


def test_without_a_header_nothing_is_lifted_from_the_columns():
    # ARRANGE
    # Recorte 12: «Badalona» y «ANUNCI» encabezan la columna izquierda y la
    # derecha empieza más abajo; sin cabecera detectada se quedan en su columna.
    blocks = [
        _block("paragraph_title", (292, 38, 467, 92)),
        _block("paragraph_title", (291, 113, 466, 167)),
        _block("abstract", (34, 183, 716, 613)),
        _block("text", (748, 447, 1458, 613)),
    ]

    # ACT
    regions = group_regions(blocks)

    # ASSERT
    assert _summary(regions) == [("column", 3), ("column", 1)]


def test_indented_blocks_of_a_single_column_page_are_one_column():
    # ARRANGE
    # Página a una columna: un título centrado y párrafos sangrados no se
    # solapan en horizontal con los largos, pero no están lado a lado.
    blocks = [
        _block("header", (40, 20, 1700, 60)),
        _block("paragraph_title", (560, 100, 1250, 140)),
        _block("paragraph_title", (40, 170, 540, 210)),
        _block("text", (110, 230, 1760, 400)),
        _block("text", (40, 420, 600, 450)),
        _block("text", (110, 470, 1760, 700)),
    ]

    # ACT
    regions = group_regions(blocks)

    # ASSERT
    assert _summary(regions) == [("header", 1), ("column", 5)]


def test_columns_are_ordered_left_to_right():
    # ARRANGE
    blocks = [_block("text", (1600, 300, 2320, 800)), _block("text", (40, 300, 770, 800))]

    # ACT
    regions = group_regions(blocks)

    # ASSERT
    assert [region.bbox[0] for region in regions] == [40, 1600]


def test_full_width_title_splits_the_columns_into_bands():
    # ARRANGE
    blocks = [
        _block("text", (40, 100, 700, 400)),
        _block("text", (760, 100, 1400, 400)),
        _block("paragraph_title", (40, 450, 1400, 500)),
        _block("text", (40, 550, 700, 900)),
        _block("text", (760, 550, 1400, 900)),
    ]

    # ACT
    regions = group_regions(blocks)

    # ASSERT
    assert [(region.kind, round(region.bbox[2] - region.bbox[0])) for region in regions] == [
        ("column", 660),
        ("column", 640),
        ("column", 1360),
        ("column", 660),
        ("column", 640),
    ]


def test_single_column_page_is_one_column():
    # ARRANGE
    blocks = [
        _block("paragraph_title", (35, 35, 276, 80)),
        _block("text", (38, 110, 1169, 201)),
        _block("text", (105, 304, 1170, 526)),
        _block("number", (581, 970, 626, 1004)),
    ]

    # ACT
    regions = group_regions(blocks)

    # ASSERT
    assert _summary(regions) == [("column", 3), ("footer", 1)]


def test_low_confidence_blocks_are_ignored():
    # ARRANGE
    blocks = [LayoutBlock("text", (0, 0, 100, 100), 0.1, 1)]

    # ACT
    regions = group_regions(blocks)

    # ASSERT
    assert regions == []


def _page_with_header() -> tuple[Image.Image, list[LayoutBlock]]:
    """Página a una columna: fecha, boletín y número arriba; título y cuerpo debajo.

    El «modelo» solo ha detectado el boletín y el número: falta la fecha.
    """
    image = Image.new("L", (1200, 600), 255)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=30)
    draw.text((40, 40), "28/2/1997", fill=0, font=font)
    draw.text((420, 40), "BUTLLETI OFICIAL", fill=0, font=font)
    draw.text((1000, 40), "Num. 51", fill=0, font=font)
    draw.text((520, 160), "ANUNCI", fill=0, font=font)
    draw.text((40, 240), "Aprovada inicialment per acord de l'Ajuntament Ple", fill=0, font=font)
    blocks = [
        _block("header", (415, 35, 700, 80)),
        _block("header", (995, 35, 1130, 80)),
        _block("paragraph_title", (515, 155, 650, 200)),
        _block("text", (35, 235, 1000, 290)),
    ]
    return image, blocks


def test_header_text_missed_by_the_model_is_found_in_the_image():
    # ARRANGE
    image, blocks = _page_with_header()
    regions = group_regions(blocks)

    # ACT
    found = missing_header_ink(image, blocks, regions)

    # ASSERT
    assert len(found) == 1
    assert found[0].bbox[0] < 60 and found[0].bbox[2] < 250


def test_body_title_below_a_single_column_header_is_not_taken():
    # ARRANGE
    image, blocks = _page_with_header()
    without_title = [block for block in blocks if block.label != "paragraph_title"]
    regions = group_regions(without_title)

    # ACT
    found = missing_header_ink(image, without_title, regions)

    # ASSERT
    assert all(block.bbox[1] < 120 for block in found)


def test_without_a_detected_header_the_text_above_the_body_is_the_header():
    # ARRANGE
    # Página 14: el modelo no ve el membrete; empieza en el primer bloque del cuerpo.
    image, blocks = _page_with_header()
    body = [block for block in blocks if block.label != "header"]

    # ACT
    found = missing_header_ink(image, body, group_regions(body))

    # ASSERT
    assert len(found) == 3
    assert all(block.bbox[3] < 120 for block in found)


def test_document_title_below_the_page_number_is_not_header():
    # ARRANGE
    # Página 15: el modelo marca ``header`` el título, muy por debajo del número.
    blocks = [
        _block("number", (1519, 109, 1548, 142)),
        _block("header", (720, 262, 1084, 302)),
        _block("header", (323, 345, 1490, 385)),
        _block("text", (248, 472, 1564, 811)),
        _block("text", (249, 850, 1564, 1020)),
    ]

    # ACT
    regions = group_regions(blocks)

    # ASSERT
    assert _summary(regions) == [("header", 1), ("column", 4)]


def test_header_lines_close_together_stay_in_the_header():
    # ARRANGE
    blocks = [
        _block("header", (270, 320, 480, 352)),
        _block("header", (270, 355, 560, 390)),
        _block("text", (259, 420, 1571, 527)),
    ]

    # ACT
    regions = group_regions(blocks)

    # ASSERT
    assert _summary(regions) == [("header", 2), ("column", 1)]


def test_column_groups_number_columns_and_mark_wide_parts():
    # ARRANGE
    blocks = [
        _block("header", (40, 20, 2300, 70)),
        _block("text", (40, 300, 770, 800)),
        _block("text", (810, 300, 1550, 800)),
        _block("paragraph_title", (40, 820, 1550, 880)),
        _block("text", (40, 900, 770, 1300)),
        _block("text", (810, 900, 1550, 1300)),
        _block("footer", (40, 3000, 2300, 3050)),
    ]
    regions = group_regions(blocks)

    # ACT
    groups = column_groups(regions)

    # ASSERT
    assert [region.kind for region in regions] == [
        "header", "column", "column", "column", "column", "column", "footer",
    ]
    assert groups == [FULL_WIDTH_GROUP, 0, 1, FULL_WIDTH_GROUP, 0, 1, FULL_WIDTH_GROUP]


def test_single_column_page_is_group_zero():
    # ARRANGE
    regions = group_regions([_block("text", (40, 300, 1550, 800)), _block("text", (40, 820, 1550, 1300))])

    # ACT
    groups = column_groups(regions)

    # ASSERT
    assert groups == [0]


def test_reading_order_puts_header_first_and_footer_last():
    # ARRANGE
    regions = [
        PageRegion("footer", [_block("footer", (0, 900, 100, 950))], order=3),
        PageRegion("column", [_block("text", (0, 100, 100, 800))], order=2),
        PageRegion("header", [_block("header", (0, 0, 100, 50))], order=1),
    ]

    # ACT
    ordered = reading_order(regions)

    # ASSERT
    assert [region.kind for region in ordered] == ["header", "column", "footer"]


def test_crop_region_reports_the_page_origin_of_the_crop():
    # ARRANGE
    image = Image.new("L", (400, 300), 200)
    region = PageRegion("column", [_block("text", (100, 50, 300, 250))])

    # ACT
    piece, (x, y) = crop_region(image, region)

    # ASSERT
    assert (x, y) == (96 - WHITE_MARGIN, 46 - WHITE_MARGIN)
    assert piece.size == (208 + 2 * WHITE_MARGIN, 208 + 2 * WHITE_MARGIN)
    assert piece.getpixel((0, 0)) == 255


def _two_columns_with_a_missed_title():
    """Dos columnas de texto; el «modelo» no ha visto el título de la segunda."""
    image = Image.new("L", (1400, 700), 255)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=30)
    for row in range(8):
        draw.text((40, 200 + row * 50), "text de la primera columna", fill=0, font=font)
        draw.text((760, 300 + row * 50), "text de la segona columna", fill=0, font=font)
    draw.text((760, 200), "TITOL I", fill=0, font=font)
    blocks = [
        _block("text", (35, 195, 640, 600)),
        _block("text", (755, 295, 1360, 700)),
    ]
    return image, blocks


def test_wide_text_component_is_not_discarded_as_a_rule():
    # ARRANGE
    image = Image.new("L", (800, 400), 255)
    ImageDraw.Draw(image).rectangle((40, 40, 340, 70), fill=0)
    blocks = [_block("text", (40, 200, 600, 260))]
    regions = group_regions(blocks)

    # ACT
    found = missing_header_ink(image, blocks, regions)

    # ASSERT
    assert len(found) == 1
    assert found[0].bbox[0] <= 42 and found[0].bbox[2] >= 338


def test_header_words_closer_than_a_line_are_grouped():
    # ARRANGE
    image = Image.new("L", (800, 400), 255)
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 40, 65, 60), fill=0)
    draw.rectangle((85, 40, 110, 60), fill=0)
    blocks = [_block("text", (40, 200, 600, 260))]
    regions = group_regions(blocks)

    # ACT
    found = missing_header_ink(image, blocks, regions)

    # ASSERT
    assert len(found) == 1


def test_body_text_missed_by_the_model_is_found_in_its_column():
    # ARRANGE
    image, blocks = _two_columns_with_a_missed_title()
    regions = group_regions(blocks)

    # ACT
    found = missing_body_ink(image, blocks, regions)

    # ASSERT
    assert len(found) == 1
    x0, y0, x1, y1 = found[0].bbox
    assert 750 <= x0 and x1 <= 1000 and 190 <= y0 and y1 <= 250


def test_missed_body_text_joins_its_column_region():
    # ARRANGE
    image, blocks = _two_columns_with_a_missed_title()
    regions = group_regions(blocks)
    found = missing_body_ink(image, blocks, regions)

    # ACT
    regrouped = group_regions([*blocks, *found])

    # ASSERT
    assert [len(region.blocks) for region in regrouped] == [1, 2]


def test_fully_covered_page_has_no_missing_body_text():
    # ARRANGE
    image, blocks = _two_columns_with_a_missed_title()
    blocks = [*blocks, _block("paragraph_title", (755, 195, 1000, 245))]
    regions = group_regions(blocks)

    # ACT
    found = missing_body_ink(image, blocks, regions)

    # ASSERT
    assert found == []
