"""Trozos de una parte de la página: se trocea solo lo que los VLM reducirían, y siempre entre renglones."""
from __future__ import annotations

from ocr.internal.tiles import MIN_TILE_HEIGHT, model_scale, split, tile_height

PITCH = 60.0
HEIGHT = 40.0


def _rows(count: int, width: float) -> list[tuple[float, float, float, float, float]]:
    return [(20.0, 20 + i * PITCH, width - 20, 20 + i * PITCH + HEIGHT, 0.9) for i in range(count)]


def test_a_tall_page_column_is_cut_between_rows_into_tiles_the_models_barely_reduce():
    # ARRANGE
    width, rows = 1250, _rows(75, 1250)
    height = int(rows[-1][3] + 20)

    # ACT
    tiles = split(width, height, rows)

    # ASSERT
    assert len(tiles) > 1
    assert [tile.top for tile in tiles][0] == 0 and tiles[-1].bottom == height
    assert all(previous.bottom == following.top for previous, following in zip(tiles, tiles[1:]))
    assert sum(len(tile.boxes) for tile in tiles) == len(rows)
    for tile in tiles:
        assert all(tile.top <= box[1] and box[3] <= tile.bottom for box in tile.boxes)
        # El corte a media distancia entre renglones añade unos píxeles al alto calculado.
        assert model_scale(width + 48, tile.bottom - tile.top + 48) > 0.98


def test_a_part_the_models_read_at_full_size_is_not_cut():
    # ARRANGE
    width, rows = 1200, _rows(14, 1200)

    # ACT
    tiles = split(width, 900, rows)

    # ASSERT
    assert [(tile.top, tile.bottom, len(tile.boxes)) for tile in tiles] == [(0, 900, 14)]


def test_a_part_so_wide_that_tiles_would_be_strips_of_a_few_rows_is_not_cut():
    # ARRANGE
    width, rows = 3100, _rows(60, 3100)

    # ACT
    tiles = split(width, 3800, rows)

    # ASSERT
    assert tile_height(width) < MIN_TILE_HEIGHT
    assert len(tiles) == 1


def test_overlapping_boxes_of_one_row_stay_in_the_same_tile():
    # ARRANGE
    rows = _rows(75, 1250)
    halves = [(x0, y0, 600.0, y1, s) for x0, y0, _, y1, s in rows] + [(620.0, y0 + 3, x1, y1 + 3, s) for _, y0, x1, y1, s in rows]

    # ACT
    tiles = split(1250, int(rows[-1][3] + 20), halves)

    # ASSERT
    for tile in tiles:
        tops = {round(box[1] - 20) // int(PITCH) for box in tile.boxes}
        assert all(sum(1 for box in tile.boxes if round(box[1] - 20) // int(PITCH) == row) == 2 for row in tops)
