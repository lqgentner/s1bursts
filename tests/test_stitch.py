"""Tests for stitching per-burst interferograms by orbit and pair."""

from __future__ import annotations

from typing import TYPE_CHECKING

from freezebase.raster import rasterio_open
import numpy as np
from pandas import Timestamp
from pyproj import CRS
import pytest
from rasterio.transform import from_origin

from s1bursts import stitch
from s1bursts.burst import Burst
from s1bursts.errors import InconsistentInputsError
from s1bursts.filemanager import FileManager
from s1bursts.product import InterferogramProduct
from s1bursts.stitch import stitch_interferograms, stitched_name

if TYPE_CHECKING:
    from pathlib import Path

_UTM32 = CRS("EPSG:32632")
_RES = 10.0
# A 15 x 3 window on a 10 m grid trims 4 pixels: its azimuth half-width plus the
# dark first line, 2.5 x 14 m. The tests disable the trim unless they test it.
_TAGS = {
    "COHERENCE_WINDOW_RANGE": "15",
    "COHERENCE_WINDOW_AZIMUTH": "3",
    "POLARIZATION": "VV",
}


def _product(
    burst_id: int,
    *,
    primary: str = "2026-08-03",
    secondary: str = "2026-08-15",
    orbit: int = 66,
) -> InterferogramProduct:
    return InterferogramProduct(
        burst_id=burst_id,
        sub_swath="IW2",
        crs=_UTM32,
        date_primary=Timestamp(primary),
        date_secondary=Timestamp(secondary),
        polarization="VV",
        pass_direction="Descending",
        _rel_orbit_number=orbit,
    )


def _write(
    fm: FileManager,
    product: InterferogramProduct,
    *,
    west: float,
    width: int,
    phase: float | np.ndarray,
    coherence: float,
    crs: str = "EPSG:32632",
    tags: dict[str, str] | None = None,
) -> None:
    path = fm.get_product_path(product)
    path.parent.mkdir(parents=True, exist_ok=True)
    height = 200
    angle = np.broadcast_to(np.asarray(phase, dtype=np.float32), (height, width))
    real = np.cos(angle)
    imag = np.sin(angle)
    coh = np.full((height, width), coherence, dtype=np.float32)
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "count": 3,
        "height": height,
        "width": width,
        "crs": crs,
        "transform": from_origin(west, 5_100_000.0, _RES, _RES),
        "nodata": float("nan"),
    }
    with rasterio_open(path, "w", **profile) as ds:
        ds.write(np.stack([real, imag, coh]))
        ds.update_tags(0, **{**_TAGS, "BURST_ID": str(product.burst_id), **(tags or {})})


@pytest.fixture
def fm(tmp_path: Path) -> FileManager:
    return FileManager(tmp_path)


def test_overlap_is_split_at_its_midline_without_averaging(
    fm: FileManager, tmp_path: Path
) -> None:
    a, b = _product(1), _product(2)
    # Columns 0-59 and 40-99 of the union: a 20-pixel overlap.
    _write(fm, a, west=400_000.0, width=60, phase=0.0, coherence=0.5)
    _write(fm, b, west=400_400.0, width=60, phase=np.pi / 2, coherence=0.7)

    [result] = stitch_interferograms([b, a], fm, tmp_path / "out", burst_edge_trim=False)

    with rasterio_open(result.path) as ds:
        phase, coherence = ds.read()
        assert ds.descriptions == ("phase", "coherence")
        assert ds.units == ("rad", None)
        assert ds.width == 100
        tags = ds.tags()
    row = phase[100]
    np.testing.assert_allclose(row[:50], 0.0, atol=1e-6)
    np.testing.assert_allclose(row[50:], np.pi / 2, atol=1e-6)
    # Phase and coherence share the seam.
    np.testing.assert_allclose(coherence[100, :50], 0.5)
    np.testing.assert_allclose(coherence[100, 50:], 0.7)
    assert tags["STITCHED_BURSTS"] == "1_IW2,2_IW2"
    assert "BURST_ID" not in tags  # differs between the bursts
    assert tags["POLARIZATION"] == "VV"


def test_edge_trim_follows_the_coherence_window(fm: FileManager, tmp_path: Path) -> None:
    a = _product(1)
    _write(fm, a, west=400_000.0, width=60, phase=0.0, coherence=0.5)

    [result] = stitch_interferograms([a], fm, tmp_path / "out")

    with rasterio_open(result.path) as ds:
        phase = ds.read(1)
        assert ds.tags()["BURST_EDGE_TRIM_PX"] == "4"
    assert np.isnan(phase[100, :4]).all()
    assert np.isfinite(phase[100, 4:56]).all()
    assert np.isnan(phase[100, 56:]).all()


def test_one_raster_per_orbit_and_pair(fm: FileManager, tmp_path: Path) -> None:
    products = [
        _product(1),
        _product(2),
        _product(1, primary="2026-08-09", secondary="2026-08-21"),
        _product(3, orbit=139),
    ]
    for i, product in enumerate(products):
        _write(fm, product, west=400_000.0 + 400 * i, width=60, phase=0.0, coherence=0.5)

    results = stitch_interferograms(products, fm, tmp_path / "out", burst_edge_trim=False)

    assert [(r.rel_orbit_number, len(r.sources)) for r in results] == [(66, 2), (66, 1), (139, 1)]
    assert [r.path.name for r in results] == [
        "S1_IFG12_O066D_VV_20260803_20260815.tif",
        "S1_IFG12_O066D_VV_20260809_20260821.tif",
        "S1_IFG12_O139D_VV_20260803_20260815.tif",
    ]


def test_overviews_do_not_average_the_wrapped_phase(fm: FileManager, tmp_path: Path) -> None:
    # Fringes one pixel wide: an averaged or cubic overview would show ~0 rad.
    width = 1100
    phase = np.where(np.arange(width) % 2 == 0, 3.0, -3.0)
    _write(fm, _product(1), west=400_000.0, width=width, phase=phase, coherence=0.5)

    (result,) = stitch_interferograms([_product(1)], fm, tmp_path / "out", burst_edge_trim=False)

    with rasterio_open(result.path) as ds:
        assert ds.overviews(1)
        assert ds.tags(ns="IMAGE_STRUCTURE")["OVERVIEW_RESAMPLING"] == "NEAREST"
    with rasterio_open(result.path, overview_level=0) as ov:
        values = ov.read(1)
    np.testing.assert_allclose(np.abs(values[np.isfinite(values)]), 3.0, atol=1e-5)


def test_bursts_seconds_apart_share_one_raster(fm: FileManager, tmp_path: Path) -> None:
    # Neighbouring bursts of one pass are acquired about 2.8 s apart.
    a = _product(1, primary="2026-08-03 05:30:01", secondary="2026-08-15 05:30:02")
    b = _product(2, primary="2026-08-03 05:30:04", secondary="2026-08-15 05:30:05")
    _write(fm, a, west=400_000.0, width=60, phase=0.0, coherence=0.5)
    _write(fm, b, west=400_400.0, width=60, phase=0.0, coherence=0.5)

    [result] = stitch_interferograms([a, b], fm, tmp_path / "out", burst_edge_trim=False)

    assert len(result.sources) == 2
    assert result.path.name == "S1_IFG12_O066D_VV_20260803_20260815.tif"


def test_geometry_tags(fm: FileManager, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = _product(1), _product(2)
    _write(fm, a, west=400_000.0, width=60, phase=0.0, coherence=0.5)
    _write(fm, b, west=400_400.0, width=60, phase=0.0, coherence=0.5)
    for p in (a, b):
        for date in (p.date_primary, p.date_secondary):
            slc = fm.get_slc_path(
                Burst(
                    burst_id=p.burst_id,
                    sub_swath=p.sub_swath,
                    polarization=p.polarization,
                    date=date,
                    _rel_orbit_number=p.rel_orbit_number,
                    _pass_direction=p.pass_direction,
                )
            )
            slc.parent.mkdir(parents=True, exist_ok=True)
            slc.write_bytes(b"")
    baselines = iter([-100.0, -110.0])
    monkeypatch.setattr(stitch, "perpendicular_baseline", lambda *_: next(baselines))

    [result] = stitch_interferograms([a, b], fm, tmp_path / "out", burst_edge_trim=False)

    with rasterio_open(result.path) as ds:
        tags = ds.tags()
    assert tags["PASS_DIRECTION"] == "Descending"
    assert tags["LOOK_DIRECTION"] == "right"
    assert tags["PERPENDICULAR_BASELINE"] == "-105.0 m"


def test_baseline_is_left_out_without_slcs(fm: FileManager, tmp_path: Path) -> None:
    a = _product(1)
    _write(fm, a, west=400_000.0, width=60, phase=0.0, coherence=0.5)

    [result] = stitch_interferograms([a], fm, tmp_path / "out", burst_edge_trim=False)

    with rasterio_open(result.path) as ds:
        tags = ds.tags()
    assert tags["PASS_DIRECTION"] == "Descending"
    assert "PERPENDICULAR_BASELINE" not in tags


def test_bursts_on_another_grid_are_refused(fm: FileManager, tmp_path: Path) -> None:
    a, b = _product(1), _product(2)
    _write(fm, a, west=400_000.0, width=60, phase=0.0, coherence=0.5)
    _write(fm, b, west=400_405.0, width=60, phase=0.0, coherence=0.5)

    with pytest.raises(InconsistentInputsError, match="fraction of a pixel"):
        stitch_interferograms([a, b], fm, tmp_path / "out")


def test_bursts_in_another_crs_are_refused(fm: FileManager, tmp_path: Path) -> None:
    a, b = _product(1), _product(2)
    _write(fm, a, west=400_000.0, width=60, phase=0.0, coherence=0.5)
    _write(fm, b, west=400_400.0, width=60, phase=0.0, coherence=0.5, crs="EPSG:32631")

    with pytest.raises(InconsistentInputsError, match="grid of the other bursts"):
        stitch_interferograms([a, b], fm, tmp_path / "out")


def test_stitched_name() -> None:
    assert stitched_name([_product(1)]) == "S1_IFG12_O066D_VV_20260803_20260815.tif"
