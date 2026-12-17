"""Preprocesado: inclinaciÃ³n, altura de la x y rayas."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from ocr.internal import preprocess

pytestmark = pytest.mark.skipif(not preprocess.available(), reason="Falta opencv/numpy")

TEXT = [
    "Les comunitats autonomes podran assumir",
    "competencies en les seguents materies:",
    "organitzacio de les seves institucions",
    "ordenacio del territori i urbanisme",
    "obres publiques d'interes autonomic",
    "ferrocarrils i carreteres dins el territori",
] * 3


def _page(font_size=30, width=1300, ink=20, paper=245) -> Image.Image:
    image = Image.new("L", (width, 60 + len(TEXT) * int(font_size * 1.8)), paper)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=font_size)
    for index, text in enumerate(TEXT):
        draw.text((50, 40 + index * int(font_size * 1.8)), text, fill=ink, font=font)
    return image


def test_ink_edges_adjusts_a_box_to_its_ink():
    # ARRANGE
    image = Image.new("L", (200, 100), 255)
    ImageDraw.Draw(image).rectangle((30, 20, 90, 50), fill=0)

    # ACT
    (x0, _, x1, _), = preprocess.ink_edges(image, [(10, 10, 150, 80)])

    # ASSERT
    assert 29 <= x0 <= 31 and 90 <= x1 <= 92


def test_deskew_recovers_a_tilted_page():
    # ARRANGE
    tilted = _page().rotate(2.0, resample=Image.BICUBIC, fillcolor=245)

    # ACT
    corrected, angle = preprocess.deskew(tilted)

    # ASSERT
    assert abs(angle + 2.0) < 0.4
    assert preprocess.estimate_skew(np.asarray(corrected)) == 0.0


def test_deskew_leaves_a_straight_page_untouched():
    # ARRANGE
    page = _page()

    # ACT
    result, angle = preprocess.deskew(page)

    # ASSERT
    assert angle == 0.0
    assert result is page


def test_blank_page_is_not_rotated():
    # ARRANGE
    blank = Image.new("L", (600, 800), 250)

    # ACT
    _, angle = preprocess.deskew(blank)

    # ASSERT
    assert angle == 0.0


def test_rescale_factor_is_one_inside_the_target_range():
    # ARRANGE
    heights = (30, 0)

    # ACT
    factors = [preprocess.rescale_factor(height) for height in heights]

    # ASSERT
    assert factors == [1.0, 1.0]


def test_rescale_factor_respects_the_pixel_budget():
    # ARRANGE
    pixels = 30_000_000

    # ACT
    factor = preprocess.rescale_factor(10, pixels=pixels)

    # ASSERT
    assert factor * factor * pixels <= 40_000_000 + 1


def test_small_text_is_enlarged_to_the_target_x_height():
    # ARRANGE
    page = _page(font_size=14)

    # ACT
    scaled, factor = preprocess.rescale_to_x_height(page)

    # ASSERT
    assert factor > 1.0
    assert scaled.width == round(page.width * factor)


def test_noise_specks_and_a_dirty_border_do_not_break_the_x_height():
    # ARRANGE
    clean = np.asarray(_page(font_size=30)).copy()
    expected = preprocess.estimate_x_height(clean)
    noisy = clean.copy()
    noisy[:, :6][::2] = 0
    for x in range(860, 1160, 10):
        for y in range(30, 330, 10):
            noisy[y:y + 5, x:x + 3] = 0

    # ACT
    measured = preprocess.estimate_x_height(noisy)

    # ASSERT
    assert measured == expected


def test_letters_survive_rule_removal():
    # ARRANGE
    page = _page()
    ink_before = (np.asarray(page) < 128).sum()

    # ACT
    cleaned, removed = preprocess.remove_rules(page)

    # ASSERT
    assert removed == 0
    assert (np.asarray(cleaned) < 128).sum() == ink_before


def test_horizontal_underline_is_removed():
    # ARRANGE
    page = np.asarray(_page()).copy()
    page[70:73, 40:900] = 0

    # ACT
    cleaned, removed = preprocess.remove_rules(Image.fromarray(page))

    # ASSERT
    assert removed > 0
    assert (np.asarray(cleaned)[70:73, 40:900] < 128).mean() < 0.2



def test_a_grey_shaded_page_gets_a_white_background_and_keeps_its_ink():
    # ARRANGE
    page = np.asarray(_page(paper=170, ink=90), dtype=np.float32)
    shade = np.linspace(0.75, 1.0, page.shape[1], dtype=np.float32)
    shaded = Image.fromarray((page * shade).astype(np.uint8), mode="L")

    # ACT
    cleaned, changed = preprocess.normalize_background(shaded)

    # ASSERT
    level, variation = preprocess.paper_level(np.asarray(cleaned))
    ink = np.asarray(cleaned)[np.asarray(shaded) < 100]
    assert changed and level >= preprocess.PAPER_WHITE and variation <= preprocess.PAPER_MAX_VARIATION
    assert np.median(ink) < 160


def test_a_white_page_is_not_touched_by_background_normalization():
    # ARRANGE
    page = _page(paper=255, ink=20)

    # ACT
    cleaned, changed = preprocess.normalize_background(page)

    # ASSERT
    assert not changed and cleaned is page


def test_a_low_contrast_page_gets_its_contrast_stretched():
    # ARRANGE
    page = _page(paper=240, ink=150)
    before = preprocess.contrast(np.asarray(page))

    # ACT
    enhanced, changed = preprocess.enhance_contrast(page)

    # ASSERT
    assert changed
    assert preprocess.contrast(np.asarray(enhanced)) > before


def test_a_normal_contrast_page_is_not_touched():
    # ARRANGE
    page = _page(paper=255, ink=20)

    # ACT
    enhanced, changed = preprocess.enhance_contrast(page)

    # ASSERT
    assert not changed and enhanced is page


def test_deskew_recovers_a_page_tilted_beyond_five_degrees():
    # ARRANGE
    tilted = _page().rotate(8.0, resample=Image.BICUBIC, fillcolor=245)

    # ACT
    corrected, angle = preprocess.deskew(tilted)

    # ASSERT
    assert abs(angle + 8.0) < 0.4
    assert preprocess.estimate_skew(np.asarray(corrected)) == 0.0


def test_color_ink_is_dropped_and_black_text_is_kept():
    # ARRANGE
    page = np.asarray(_page().convert("RGB")).copy()
    page[20:40, 600:700] = (200, 30, 30)
    black_text = np.asarray(_page().convert("L")) < 100

    # ACT
    cleaned = np.asarray(preprocess.drop_color_ink(Image.fromarray(page)))

    # ASSERT
    assert (cleaned[20:40, 600:700] > 200).all()
    assert (cleaned[black_text & (np.arange(page.shape[0])[:, None] > 60)] < 100).mean() > 0.95


def test_a_grayscale_page_has_no_color_ink_to_drop():
    # ARRANGE
    page = _page()

    # ACT
    result = preprocess.drop_color_ink(page)

    # ASSERT
    assert result is page


def _photographed(page: Image.Image) -> Image.Image:
    margin = 120
    desk = np.full((page.height + 2 * margin, page.width + 2 * margin), 60, np.uint8)
    desk[margin:margin + page.height, margin:margin + page.width] = np.asarray(page)
    corners = np.float32([[margin, margin], [margin + page.width, margin],
                          [margin + page.width, margin + page.height], [margin, margin + page.height]])
    moved = corners + np.float32([[25, 10], [-20, 30], [-10, -25], [30, -15]])
    matrix = cv2.getPerspectiveTransform(corners, moved)
    return Image.fromarray(cv2.warpPerspective(desk, matrix, desk.shape[::-1], borderValue=60))


def test_a_photographed_page_is_cropped_to_the_page_and_flattened():
    # ARRANGE
    page = _page()
    photo = _photographed(page)

    # ACT
    flattened, corrected = preprocess.rectify_perspective(photo)

    # ASSERT
    assert corrected
    assert abs(flattened.width - page.width) < 0.12 * page.width
    assert abs(flattened.height - page.height) < 0.12 * page.height
    assert np.asarray(flattened)[:5].mean() > 150


def test_a_page_without_a_desk_around_it_is_not_warped():
    # ARRANGE
    page = _page()

    # ACT
    result, corrected = preprocess.rectify_perspective(page)

    # ASSERT
    assert not corrected and result is page

