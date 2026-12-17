from __future__ import annotations

from line_factory import make_line

from lexforge.internal.application.acquisition import decide_acquisition
from lexforge.internal.domain.article_headings import (
    _is_article_heading_shape as is_article_heading_shape,
)
from lexforge.internal.domain.article_headings import (
    _looks_title_like as looks_title_like,
)
from lexforge.internal.domain.article_headings import (
    _match_article as match_article,
)
from lexforge.internal.domain.article_headings import (
    _word_article_number as word_article_number,
)
from lexforge.internal.domain.boilerplate import detect_boilerplate, is_index_page
from lexforge.internal.domain.language import detect_language
from lexforge.internal.domain.layout import xy_cut_order
from lexforge.internal.domain.line_classification import (
    _is_bare_list_marker as is_bare_list_marker,
)
from lexforge.internal.domain.line_classification import (
    _is_heading_line as is_heading_line,
)
from lexforge.internal.domain.line_classification import (
    _is_ocr_noise as is_ocr_noise,
)
from lexforge.internal.domain.models import (
    Block,
    LegalDoc,
    Line,
    PageKind,
    PageProbe,
    Para,
    RawPage,
    Word,
)
from lexforge.internal.domain.paragraphs import (
    _should_break as should_break,
)
from lexforge.internal.domain.paragraphs import (
    build_paragraphs,
    join_physical_lines,
    merge_cross_page,
)
from lexforge.internal.domain.structure import parse_structure
from lexforge.internal.domain.titles import (
    select_target_announcement,
    trim_tail_index,
)
from lexforge.internal.infrastructure.markdown import render_markdown


def test_decide_acquisition_native():
    # ARRANGE
    probe = PageProbe(text_chars=1200, alpha_ratio=0.8, word_count=180, has_images=False)

    # ACT
    kind = decide_acquisition(probe)

    # ASSERT
    assert kind == PageKind.NATIVE


def test_decide_acquisition_scanned():
    # ARRANGE
    probe = PageProbe(text_chars=0, has_images=True, image_coverage=0.95)

    # ACT
    kind = decide_acquisition(probe)

    # ASSERT
    assert kind == PageKind.SCANNED


def test_xycut_two_columns_left_before_right():
    # ARRANGE
    boxes = []
    for i in range(4):
        boxes.append((50, 100 + i * 20, 280, 111 + i * 20))
    for i in range(4):
        boxes.append((320, 100 + i * 20, 550, 111 + i * 20))

    # ACT
    order = xy_cut_order(boxes)

    # ASSERT
    assert order == [0, 1, 2, 3, 4, 5, 6, 7]


def test_xycut_full_width_title_first():
    # ARRANGE
    boxes = [(50, 50, 550, 70)]
    for i in range(3):
        boxes.append((50, 100 + i * 20, 280, 111 + i * 20))
    for i in range(3):
        boxes.append((320, 100 + i * 20, 550, 111 + i * 20))

    # ACT
    order = xy_cut_order(boxes)

    # ASSERT
    assert order[0] == 0
    assert order[1:4] == [1, 2, 3]
    assert order[4:7] == [4, 5, 6]


def test_join_soft_hyphen():
    # ARRANGE
    lines = ["adminis-", "tració local"]

    # ACT
    joined = join_physical_lines(lines)

    # ASSERT
    assert joined == "administració local"


def test_join_unicode_soft_hyphen_across_lines():
    # ARRANGE
    lines = ["la irretroactivi\u00ad", "dad de las normas"]

    # ACT
    joined = join_physical_lines(lines)

    # ASSERT
    assert joined == "la irretroactividad de las normas"


def test_join_unicode_soft_hyphen_within_word():
    # ARRANGE
    lines = ["adminis\u00adtració"]

    # ACT
    joined = join_physical_lines(lines)

    # ASSERT
    assert joined == "administració"


def test_line_without_hyphen_keeps_its_space():
    # ARRANGE
    lines = ["pel servei muni", "cipal corresponent"]

    # ACT
    joined = join_physical_lines(lines)

    # ASSERT
    assert joined == "pel servei muni cipal corresponent"


def test_short_line_without_hyphen_keeps_its_space():
    # ARRANGE
    lines = ["la nete", "ja a la via"]

    # ACT
    joined = join_physical_lines(lines)

    # ASSERT
    assert joined == "la nete ja a la via"


def test_join_hyphen_with_ocr_noise_at_line_start():
    # ARRANGE
    lines = ["pel servei muni-", ": cipal corresponent"]

    # ACT
    joined = join_physical_lines(lines)

    # ASSERT
    assert joined == "pel servei municipal corresponent"


def test_join_keeps_legitimate_word_boundary():
    # ARRANGE
    lines = ["amb el con", "texto adjunt"]

    # ACT
    joined = join_physical_lines(lines)

    # ASSERT
    assert joined == "amb el con texto adjunt"


def test_join_keeps_real_compound():
    # ARRANGE
    lines = ["vice-", "President"]

    # ACT
    joined = join_physical_lines(lines)

    # ASSERT
    assert joined == "vice-President"


def test_paragraph_merge_wrapped_lines():
    # ARRANGE
    lines = [
        make_line("La present ordenança té per objecte", y=100),
        make_line("regular la conservació del medi", y=112),
        make_line("ambient i del patrimoni urbà.", y=124),
    ]

    # ACT
    paragraphs = build_paragraphs(lines, page_width=595)

    # ASSERT
    assert len(paragraphs) == 1
    assert paragraphs[0].text.startswith("La present ordenança")


def test_paragraph_split_on_gap():
    # ARRANGE
    lines = [
        make_line("Primer paràgraf complet.", y=100),
        make_line("Segon paràgraf.", y=140),
    ]

    # ACT
    paragraphs = build_paragraphs(lines, page_width=595)

    # ASSERT
    assert len(paragraphs) == 2


def test_heading_not_merged_with_body():
    # ARRANGE
    lines = [
        make_line("CAPÍTOL 1. DISPOSICIONS GENERALS.", y=100, size=12),
        make_line("Text del capítol.", y=125),
    ]

    # ACT
    paragraphs = build_paragraphs(lines, page_width=595, body_size=10)

    # ASSERT
    assert len(paragraphs) == 2
    assert paragraphs[0].kind == "heading"


def test_detect_repeated_headers_and_footers():
    # ARRANGE
    pages = []
    for i in range(5):
        lines = [
            make_line("BUTLLETÍ OFICIAL DE LA PROVÍNCIA", y=30, page=i),
            make_line("Text del cos.", y=400, page=i),
            make_line(f"— {i + 1} —", y=800, page=i),
        ]
        pages.append(RawPage(i, 595, 842, [Block(lines=lines)]))

    # ACT
    mask = detect_boilerplate(pages)

    # ASSERT
    removed = mask.remove_line_ids
    assert all(line.uid in removed for page in pages for line in [page.lines()[0], page.lines()[-1]])
    assert all(page.lines()[1].uid not in removed for page in pages)


def test_index_page_detected():
    # ARRANGE
    lines = [make_line("ÍNDEX", y=60)]
    for i in range(5):
        lines.append(make_line(f"CAPÍTOL {i + 1} .......... {i + 2}", y=100 + i * 20))

    # ACT
    detected = is_index_page(lines, page_index=0, page_count=10)

    # ASSERT
    assert detected


def test_structure_article_chapter_and_dispositions():
    # ARRANGE
    paras = [
        Para("ORDENANÇA DE PROVA SOBRE ESPAIS", 1, (0, 0, 0, 0), kind="heading"),
        Para("CAPÍTOL 1. DISPOSICIONS GENERALS.", 1, (0, 0, 0, 0), kind="heading"),
        Para("Article 1.", 1, (0, 0, 0, 0), kind="heading"),
        Para("OBJECTE.", 1, (0, 0, 0, 0), kind="heading"),
        Para("Text de l'article.", 1, (0, 0, 0, 0)),
        Para("DISPOSICIONS FINALS", 2, (0, 0, 0, 0), kind="heading"),
        Para("Primera. Entrarà en vigor.", 2, (0, 0, 0, 0)),
    ]

    # ACT
    doc = parse_structure(paras, "T", "ca")

    # ASSERT
    roles = [p.role for p in doc.blocks]
    assert "title" in roles
    assert "capitulo" in roles
    assert "articulo" in roles
    assert "disposiciones" in roles
    article = next(p for p in doc.blocks if p.role == "articulo")
    assert article.heading == "Article 1. OBJECTE"


def test_article_reference_is_not_heading():
    # ARRANGE
    para = Para("Article 65.1 del Reglament d'Obres.", 1, (0, 0, 0, 0), kind="heading")

    # ACT
    doc = parse_structure([para], "T", "ca")

    # ASSERT
    assert doc.blocks[0].role == "body"


def test_inline_heading_is_split():
    # ARRANGE
    para = Para(
        "Text introductori. Article 2. OBJECTE L'objecte és regular.",
        1,
        (0, 0, 0, 0),
    )

    # ACT
    doc = parse_structure([para], "T", "ca")

    # ASSERT
    roles = [p.role for p in doc.blocks]
    assert "articulo" in roles


def test_render_headings_style():
    # ARRANGE
    paras = [
        Para("Article 1.", 0, (0, 0, 0, 0), kind="heading"),
        Para("OBJECTE.", 0, (0, 0, 0, 0), kind="heading"),
        Para("Text.", 0, (0, 0, 0, 0)),
    ]
    doc = parse_structure(paras, "ORDENANÇA DE PROVA", "ca")

    # ACT
    md = render_markdown(doc, "headings")

    # ASSERT
    assert md.startswith("# ORDENANÇA DE PROVA")
    assert "#### Article 1. OBJECTE" in md
    assert "Text." in md


def test_render_plain_style_matches_examples():
    # ARRANGE
    paras = [
        Para("Article 1.", 0, (0, 0, 0, 0), kind="heading"),
        Para("OBJECTE.", 0, (0, 0, 0, 0), kind="heading"),
        Para("Text.", 0, (0, 0, 0, 0)),
    ]
    doc = parse_structure(paras, "ORDENANÇA DE PROVA", "ca")

    # ACT
    md = render_markdown(doc, "plain")

    # ASSERT
    assert "Article 1.\nOBJECTE\n" in md


def test_wrapped_line_after_comma_does_not_split():
    # ARRANGE
    lines = [
        make_line("España se constituye en un Estado de", y=100),
        make_line("Derecho, que propugna la libertad.", y=112),
    ]

    # ACT
    paragraphs = build_paragraphs(lines, page_width=595)

    # ASSERT
    assert len(paragraphs) == 1
    assert "Estado de Derecho" in paragraphs[0].text


def test_should_break_on_paragraph_gap():
    # ARRANGE
    prev = make_line("Primer párrafo terminado.", y=100)
    line = make_line("Segundo párrafo.", y=160)

    # ACT
    result = should_break(prev, line, [prev], 250.0, 10.0, 12.0)

    # ASSERT
    assert result


def test_bare_list_marker_detects_letter_marker():
    # ARRANGE
    marker = "a)"

    # ACT
    is_marker = is_bare_list_marker(marker)

    # ASSERT
    assert is_marker


def test_bare_list_marker_detects_ordinal_marker():
    # ARRANGE
    marker = "1.ª"

    # ACT
    is_marker = is_bare_list_marker(marker)

    # ASSERT
    assert is_marker


def test_bare_list_marker_rejects_marker_with_content():
    # ARRANGE
    marker = "a) Primera condición."

    # ACT
    is_marker = is_bare_list_marker(marker)

    # ASSERT
    assert not is_marker


def test_bare_letter_marker_joins_its_content():
    # ARRANGE
    lines = [
        make_line("a)", y=100, width=20),
        make_line("A expresar libremente las ideas y opiniones.", y=112, width=460),
    ]

    # ACT
    paragraphs = build_paragraphs(lines, page_width=595)

    # ASSERT
    assert len(paragraphs) == 1
    assert paragraphs[0].kind == "list"
    assert paragraphs[0].text.startswith("a) A expresar")


def test_article_label_is_spanish_in_spanish_text():
    # ARRANGE
    paras = [
        Para("Artículo 1.", 0, (0, 0, 0, 0), kind="heading"),
        Para("OBJETO.", 0, (0, 0, 0, 0), kind="heading"),
    ]

    # ACT
    doc = parse_structure(paras, "T", "es")

    # ASSERT
    assert doc.blocks[0].role == "articulo"
    assert doc.blocks[0].heading == "Artículo 1. OBJETO"


def test_article_label_is_catalan_in_catalan_text():
    # ARRANGE
    paras = [
        Para("Artículo 1.", 0, (0, 0, 0, 0), kind="heading"),
        Para("OBJETO.", 0, (0, 0, 0, 0), kind="heading"),
    ]

    # ACT
    doc = parse_structure(paras, "T", "ca")

    # ASSERT
    assert doc.blocks[0].heading == "Article 1. OBJETO"


def test_detect_language_identifies_spanish():
    # ARRANGE
    text = (
        "La Constitución Española garantiza también la igualdad de todos "
        "los españoles ante la ley y prohíbe la discriminación."
    )

    # ACT
    lang, confidence = detect_language(text)

    # ASSERT
    assert lang == "es" and confidence > 0.6


def test_detect_language_identifies_catalan():
    # ARRANGE
    text = (
        "La present ordenança té per objecte regular la conservació de "
        "l'àmbit territorial i els drets dels ciutadans."
    )

    # ACT
    lang, confidence = detect_language(text)

    # ASSERT
    assert lang == "ca" and confidence > 0.6


def test_trim_tail_index_removes_final_analytical_index():
    # ARRANGE
    paragraphs = [Para(f"Texto {i}", i // 3, (0, 0, 0, 0)) for i in range(10)]
    paragraphs[6] = Para("ÍNDICE ANALÍTICO", 2, (0, 0, 0, 0))

    # ACT
    trimmed, removed = trim_tail_index(paragraphs)

    # ASSERT
    assert removed is True
    assert len(trimmed) == 6


def test_trim_tail_index_keeps_document_without_index():
    # ARRANGE
    paragraphs = [Para(f"Texto {i}", i // 3, (0, 0, 0, 0)) for i in range(10)]
    paragraphs[6] = Para("ÍNDICE ANALÍTICO", 2, (0, 0, 0, 0))
    head = paragraphs[:6]

    # ACT
    result = trim_tail_index(head)

    # ASSERT
    assert result[1] is False


def test_merge_cross_page_joins_sentence():
    # ARRANGE
    paragraphs = [
        Para("los poderes públicos están sujetos a la", 0, (0, 0, 0, 0)),
        Para("Constitución y al resto del ordenamiento.", 1, (0, 0, 0, 0)),
    ]

    # ACT
    merged = merge_cross_page(paragraphs)

    # ASSERT
    assert len(merged) == 1
    assert merged[0].text == (
        "los poderes públicos están sujetos a la Constitución y al resto del ordenamiento."
    )


def test_merge_cross_page_joins_list_continuation():
    # ARRANGE
    paragraphs = [
        Para("1. Las Comunidades Autónomas podrán:", 0, (0, 0, 0, 0), kind="list"),
        Para("asumir las competencias enumeradas.", 1, (0, 0, 0, 0)),
    ]

    # ACT
    merged = merge_cross_page(paragraphs)

    # ASSERT
    assert len(merged) == 1
    assert merged[0].text.endswith("asumir las competencias enumeradas.")


def test_consecutive_list_items_have_no_blank_line():
    # ARRANGE
    doc = LegalDoc(
        "T",
        [
            Para("a) Primera.", 0, (0, 0, 0, 0), role="item", kind="list"),
            Para("b) Segunda.", 0, (0, 0, 0, 0), role="item", kind="list"),
        ],
    )

    # ACT
    md = render_markdown(doc)

    # ASSERT
    assert "   a) Primera.\n   b) Segunda.\n" in md


def test_word_article_number_parses_word_without_title():
    # ARRANGE
    heading = "Artículo tercero."

    # ACT
    result = word_article_number(heading)

    # ASSERT
    assert result == (3, "")


def test_word_article_number_parses_word_with_title():
    # ARRANGE
    heading = "Artículo veintiuno. Impago de los gastos"

    # ACT
    result = word_article_number(heading)

    # ASSERT
    assert result == (21, "Impago de los gastos")


def test_word_article_number_ignores_numeric_reference():
    # ARRANGE
    heading = "Artículo 396 del Código Civil"

    # ACT
    result = word_article_number(heading)

    # ASSERT
    assert result is None


def test_word_numbered_article_becomes_heading():
    # ARRANGE
    paras = [
        Para("Artículo tercero.", 0, (0, 0, 0, 0), kind="heading"),
        Para("En el régimen de propiedad corresponde a cada piso:", 0, (0, 0, 0, 0)),
    ]

    # ACT
    doc = parse_structure(paras, "LEY DE PRUEBA", "es")

    # ASSERT
    article = next(p for p in doc.blocks if p.role == "articulo")
    assert article.heading == "Artículo 3."


def test_word_article_reference_with_law_is_not_heading():
    # ARRANGE
    heading = "Artículo tercero de la Ley 7/1985"

    # ACT
    result = match_article(heading, None)

    # ASSERT
    assert result is None


def test_word_article_reference_with_dot_leaders_is_not_heading():
    # ARRANGE
    heading = "Artículo diecisiete. . . . . 13"

    # ACT
    result = match_article(heading, None)

    # ASSERT
    assert result is None


def test_lowercase_article_line_is_not_heading():
    # ARRANGE
    line = make_line("artículo 5.", y=112)

    # ACT
    is_heading = is_heading_line(line, body_size=10)

    # ASSERT
    assert is_heading is False


def test_lowercase_article_shape_is_not_heading():
    # ARRANGE
    heading = "artículo 5."

    # ACT
    is_heading = is_article_heading_shape(heading)

    # ASSERT
    assert is_heading is False


def test_capitalized_article_shape_is_heading():
    # ARRANGE
    heading = "Artículo 5."

    # ACT
    is_heading = is_article_heading_shape(heading)

    # ASSERT
    assert is_heading is True


def test_lowercase_article_reference_stays_in_paragraph():
    # ARRANGE
    lines = [
        make_line("a) A las comunidades constituidas con arreglo a lo dispuesto en el", y=100),
        make_line("artículo 5.", y=112),
    ]

    # ACT
    paragraphs = build_paragraphs(lines, page_width=595)

    # ASSERT
    assert len(paragraphs) == 1
    assert paragraphs[0].text.endswith("el artículo 5.")


def test_index_with_spaced_dot_leaders_is_detected():
    # ARRANGE
    lines = [make_line("ÍNDICE", y=60)]
    for i in range(8):
        lines.append(
            make_line(
                f"Artículo {i + 1}. . . . . . . . . . . . . . . . . . . {i + 3}",
                y=100 + i * 20,
            )
        )

    # ACT
    detected = is_index_page(lines, page_index=1, page_count=20)

    # ASSERT
    assert detected


def test_article_reference_with_paragraph_is_not_matched():
    # ARRANGE
    text = "Art. 17 Pr. 2 i 3, el titular del gual"

    # ACT
    result = match_article(text, 25)

    # ASSERT
    assert result is None


def test_long_prose_sentence_is_not_title_like():
    # ARRANGE
    text = "Les reserves especials a que fa referència aquest capítol, prohibiran"

    # ACT
    result = looks_title_like(text)

    # ASSERT
    assert result is False


def test_standalone_dash_is_ocr_noise():
    # ARRANGE
    dash = Line(
        words=[Word("-", (0, 0, 5, 5))],
        bbox=(0, 0, 5, 5),
        source="ocr",
    )

    # ACT
    noise = is_ocr_noise(dash)

    # ASSERT
    assert noise is True


def test_article_heading_line_is_not_ocr_noise():
    # ARRANGE
    heading = Line(
        words=[Word("Art. 4.-", (0, 0, 50, 5))],
        bbox=(0, 0, 50, 5),
        source="ocr",
    )

    # ACT
    noise = is_ocr_noise(heading)

    # ASSERT
    assert noise is False


def test_target_announcement_trims_other_documents():
    # ARRANGE
    paragraphs = [
        Para("Projecte d'obres d'un altre anunci", 0, (0, 0, 0, 0)),
        Para("ANUNCI", 0, (0, 0, 0, 0)),
        Para(
            "Reglament de règim intern del Servei d'Oficials d'Oficis",
            0,
            (0, 0, 0, 0),
            kind="heading",
        ),
        Para("Article 1. Objecte", 0, (0, 0, 0, 0), kind="heading"),
        Para("Text del reglament.", 0, (0, 0, 0, 0)),
        Para("Badia del Vallès", 1, (0, 0, 0, 0)),
        Para("ANUNCI", 1, (0, 0, 0, 0)),
        Para("Altre document aliè.", 1, (0, 0, 0, 0)),
    ]

    # ACT
    trimmed, meta = select_target_announcement(
        paragraphs, "Reglament de règim intern del Servei d'Oficials d'Oficis"
    )

    # ASSERT
    assert meta["trimmed_to_target"] is True
    assert trimmed[0].text == "ANUNCI"
    assert all("Altre document" not in p.text for p in trimmed)
    assert all("Projecte d'obres" not in p.text for p in trimmed)


def test_nested_lists_get_deeper_indentation():
    # ARRANGE
    paras = [
        Para("Article 1.", 0, (0, 0, 0, 0), kind="heading"),
        Para("1. Parent.", 0, (0, 0, 0, 0)),
        Para("a) Child.", 0, (0, 0, 0, 0)),
        Para("b) Child.", 0, (0, 0, 0, 0)),
        Para("2. Next.", 0, (0, 0, 0, 0)),
    ]
    doc = parse_structure(paras, "T", "ca")

    # ACT
    md = render_markdown(doc)

    # ASSERT
    assert "   1. Parent." in md
    assert "      a) Child." in md
    assert "      b) Child." in md
    assert "   2. Next." in md


def test_continuation_after_number_inherits_indent():
    # ARRANGE
    paras = [
        Para("Artículo 7.", 0, (0, 0, 0, 0), kind="heading"),
        Para("1. First.", 0, (0, 0, 0, 0)),
        Para("Continuation of first.", 0, (0, 0, 0, 0)),
        Para("2. Second.", 0, (0, 0, 0, 0)),
        Para("Continuation of second.", 0, (0, 0, 0, 0)),
    ]
    doc = parse_structure(paras, "T", "es")

    # ACT
    md = render_markdown(doc)

    # ASSERT
    assert "   1. First." in md
    assert "   Continuation of first." in md
    assert "   2. Second." in md
    assert "   Continuation of second." in md


def test_article_title_split_across_paragraphs_is_joined():
    # ARRANGE
    paras = [
        Para("Artículo 547-10. Efectos de", 0, (0, 0, 0, 0), kind="heading"),
        Para("la extinción.", 0, (0, 0, 0, 0)),
        Para("1. La extinción de la propiedad...", 0, (0, 0, 0, 0)),
    ]

    # ACT
    doc = parse_structure(paras, "T", "es")

    # ASSERT
    article = next(p for p in doc.blocks if p.role == "articulo")
    assert article.heading == "Artículo 547-10. Efectos de la extinción."
    assert not any(p.text == "la extinción." for p in doc.blocks)


def test_article_title_same_line_keeps_period():
    # ARRANGE
    paras = [
        Para("Artículo 552-1.  Concepto.", 0, (0, 0, 0, 0), kind="heading"),
        Para("1. La comunidad ordinaria...", 0, (0, 0, 0, 0)),
    ]

    # ACT
    doc = parse_structure(paras, "T", "es")

    # ASSERT
    article = next(p for p in doc.blocks if p.role == "articulo")
    assert article.heading == "Artículo 552-1. Concepto."
