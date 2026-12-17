"""Tests for the Doppler centroid model and the ESD shift estimate."""

from __future__ import annotations

from typing import TYPE_CHECKING
import zipfile

import numpy as np
import pytest

from s1bursts.esd import (
    MIN_BLOCKS,
    DopplerCentroid,
    _EsdBlock,
    _estimate_shift,
    _min_block_pixels,
    doppler_centroid,
)
from tests.esd_annotation import BOUNDS, UTM32, annotation, expected_doppler, write_slc

if TYPE_CHECKING:
    from pathlib import Path

_SHIFT = 15e-6


def test_the_model_follows_the_annotation(tmp_path: Path) -> None:
    model = doppler_centroid(write_slc(tmp_path / "slc.zip"), UTM32, BOUNDS)

    rng = np.random.default_rng(0)
    x = rng.uniform(BOUNDS[0], BOUNDS[2], 500)
    y = rng.uniform(BOUNDS[1], BOUNDS[3], 500)
    expected = expected_doppler(x, y)
    # The sweep spans kilohertz across the burst; a hertz is 1e-4 rad at 15 us.
    assert np.ptp(expected) > 2000
    np.testing.assert_allclose(model(x, y), expected, atol=1.0)


def test_the_model_survives_its_tag(tmp_path: Path) -> None:
    model = doppler_centroid(write_slc(tmp_path / "slc.zip"), UTM32, BOUNDS)

    assert DopplerCentroid.from_tag(model.to_tag()) == model


@pytest.mark.parametrize(
    "text",
    [
        "N/A",
        '{"origin": [0, 0], "scale_m": 1, "degree": 3}',
        '{"origin": [0, 0], "scale_m": 1, "degree": 2, "coefficients": [0, 0, 0, 0, 0, 0]}',
        '{"origin": [0, 0], "scale_m": 1, "degree": 3, "coefficients": [0, 0]}',
        '{"origin": [0, 0], "scale_m": 1, "degree": 3, "coefficients": [NaN' + ", 0" * 9 + "]}",
        '{"origin": [0, 0], "scale_m": 0, "degree": 3, "coefficients": [0' + ", 0" * 9 + "]}",
    ],
)
def test_a_malformed_tag_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="Doppler centroid model"):
        DopplerCentroid.from_tag(text)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        (annotation(bursts=2), "2 bursts, not one"),
        (annotation().replace("radarFrequency", "frequency"), "radarFrequency"),
        (annotation().replace("azimuthFmRate>", "fmRate>"), "azimuth FM rate"),
        (annotation().replace("<velocity>", "<v>").replace("</velocity>", "</v>"), "velocity"),
    ],
)
def test_an_incomplete_annotation_is_refused(tmp_path: Path, text: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        doppler_centroid(write_slc(tmp_path / "slc.zip", text), UTM32, BOUNDS)


def test_a_zip_without_one_annotation_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "slc.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("X.SAFE/manifest.safe", "")

    with pytest.raises(ValueError, match="0 annotations"):
        doppler_centroid(path, UTM32, BOUNDS)


def test_an_unreadable_slc_is_a_value_error(tmp_path: Path) -> None:
    """A truncated zip or annotation fails like a missing value, so one burst fails alone."""
    not_a_zip = tmp_path / "truncated.zip"
    not_a_zip.write_bytes(b"PK\x03\x04")
    truncated_xml = write_slc(tmp_path / "slc.zip", annotation()[:500])

    for path in (not_a_zip, truncated_xml):
        with pytest.raises(ValueError, match="unreadable annotation"):
            doppler_centroid(path, UTM32, BOUNDS)


def _block(
    shift: float,
    *,
    seam: tuple[int, int] = (0, 1),
    consistency: float = 1.0,
    weight: float = 1.0,
    difference: float = 4800.0,
) -> _EsdBlock:
    phase = 2 * np.pi * difference * shift
    return _EsdBlock(
        seam=seam,
        phase_sum=complex(consistency * 1000 * np.exp(1j * phase)),
        magnitude_sum=1000.0,
        doppler_difference=difference,
        weight=weight,
    )


@pytest.mark.parametrize(
    ("grid_spacing", "pixels"), [(10.0, 300), (20.0, 300), (40.0, 75), (120.0, 30)]
)
def test_a_coarse_grid_needs_the_same_block_area(grid_spacing: float, pixels: int) -> None:
    """A 2 km overlap at 120 m holds about 300 pixels per block, never 300 coherent ones."""
    assert _min_block_pixels(grid_spacing) == pixels


def test_the_shift_is_the_weighted_median_of_the_accepted_blocks() -> None:
    blocks = [
        _block(_SHIFT, seam=(0, 1)),
        _block(_SHIFT, seam=(1, 2), difference=-4800.0),
        _block(_SHIFT, seam=(0, 2), difference=1200.0),
        # Coherent ground motion, outweighed by the rest.
        _block(80e-6, seam=(0, 1), weight=2.0),
        _block(_SHIFT, seam=(1, 2), weight=2.0),
        # Noise: its phase points anywhere.
        _block(-90e-6, seam=(2, 3), consistency=0.3, weight=50.0),
    ]

    estimate = _estimate_shift(blocks)

    assert estimate.shift == pytest.approx(_SHIFT)
    assert (estimate.blocks, estimate.accepted, estimate.seams) == (6, 5, 3)
    # The motion block steps its seam; the others are flat.
    steps = dict(zip([(0, 1), (0, 2), (1, 2)], estimate.seam_steps, strict=True))
    assert steps[(0, 2)] == pytest.approx(0.0, abs=1e-9)
    assert steps[(1, 2)] == pytest.approx(0.0, abs=1e-9)
    assert steps[(0, 1)] > 0.1


def test_too_few_accepted_blocks_leave_the_shift_unknown() -> None:
    blocks = [_block(_SHIFT)] * (MIN_BLOCKS - 1) + [_block(_SHIFT, consistency=0.5)] * 10

    estimate = _estimate_shift(blocks)

    assert estimate.shift is None
    assert (estimate.blocks, estimate.accepted, estimate.seams) == (MIN_BLOCKS + 9, 2, 1)
    assert estimate.seam_steps == ()


def test_a_block_without_magnitude_is_not_consistent() -> None:
    block = _EsdBlock(
        seam=(0, 1), phase_sum=0j, magnitude_sum=0.0, doppler_difference=4800.0, weight=1.0
    )

    assert block.consistency == 0.0
