"""Tests for stitching per-burst interferograms by orbit and pair."""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Any

from freezebase.raster import rasterio_open
import numpy as np
from pandas import Timestamp
from pyproj import CRS
import pytest
from rasterio.transform import from_origin

from s1bursts import stitch
from s1bursts.burst import Burst
from s1bursts.errors import InconsistentInputsError, ProductSettingsMismatchError
from s1bursts.esd import DopplerCentroid
from s1bursts.filemanager import FileManager
from s1bursts.product import CoherenceProduct, InterferogramProduct, StitchedInterferogram
from s1bursts.stitch import stitch_interferograms

if TYPE_CHECKING:
    from pathlib import Path

    from s1bursts.query import Polarization

_UTM32 = CRS("EPSG:32632")
_RES = 10.0
# A 15 x 3 window on a 10 m grid trims 4 pixels: its azimuth half-width plus the
# dark first line, 2.5 x 14 m. The tests disable the trim unless they test it.
# No Doppler centroid anywhere: ESD finds no lever in any overlap and leaves the
# phase as it is. The ESD tests give the bursts models of their own.
_NO_DOPPLER = DopplerCentroid(x0=0.0, y0=0.0, scale=1e4, coefficients=(0.0,) * 10)
_TAGS = {
    "COHERENCE_WINDOW_RANGE": "15",
    "COHERENCE_WINDOW_AZIMUTH": "3",
    "POLARIZATION": "VV",
    "DOPPLER_CENTROID": _NO_DOPPLER.to_tag(),
}


def _product(
    burst_id: int,
    *,
    primary: str = "2026-08-03",
    secondary: str = "2026-08-15",
    orbit: int = 66,
    polarization: Polarization = "VV",
) -> InterferogramProduct:
    return InterferogramProduct(
        burst_id=burst_id,
        sub_swath="IW2",
        crs=_UTM32,
        date_primary=Timestamp(primary),
        date_secondary=Timestamp(secondary),
        polarization=polarization,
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
    coherence: float | np.ndarray,
    crs: str = "EPSG:32632",
    tags: dict[str, str] | None = None,
    north: float = 5_100_000.0,
    height: int = 200,
    amplitude: float | np.ndarray = 1.0,
) -> None:
    path = fm.get_product_path(product)
    path.parent.mkdir(parents=True, exist_ok=True)
    angle = np.broadcast_to(np.asarray(phase, dtype=np.float32), (height, width))
    real = amplitude * np.cos(angle)
    imag = amplitude * np.sin(angle)
    coh = np.broadcast_to(np.asarray(coherence, dtype=np.float32), (height, width))
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "count": 3,
        "height": height,
        "width": width,
        "crs": crs,
        "transform": from_origin(west, north, _RES, _RES),
        "nodata": float("nan"),
    }
    with rasterio_open(path, "w", **profile) as ds:
        ds.write(np.stack([real, imag, coh]))
        ds.update_tags(0, **{**_TAGS, "BURST_ID": str(product.burst_id), **(tags or {})})


@pytest.fixture
def fm(tmp_path: Path) -> FileManager:
    return FileManager(tmp_path)


def _retag(fm: FileManager, product: StitchedInterferogram, *, drop: str) -> None:
    """Rewrite a stitched raster without one of its tags."""
    with fm.open(product) as src:
        profile, data, tags = src.profile, src.read(), src.tags()
    del tags[drop]
    # A COG refuses an update in place.
    with rasterio_open(fm.get_product_path(product), "w", **{**profile, "driver": "GTiff"}) as dst:
        dst.write(data)
        dst.update_tags(0, **tags)


def _stitched_bursts(fm: FileManager, product: StitchedInterferogram) -> str:
    with fm.open(product) as ds:
        return ds.tags()["STITCHED_BURSTS"]


def test_overlap_is_split_at_its_midline_without_averaging(fm: FileManager) -> None:
    a, b = _product(1), _product(2)
    # Columns 0-59 and 40-99 of the union: a 20-pixel overlap.
    _write(fm, a, west=400_000.0, width=60, phase=0.0, coherence=0.5)
    _write(fm, b, west=400_400.0, width=60, phase=np.pi / 2, coherence=0.7)

    [result] = stitch_interferograms([b, a], fm, burst_edge_trim=False)

    with rasterio_open(fm.get_product_path(result)) as ds:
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


def test_blocks_and_threads_do_not_change_the_mosaic(
    fm: FileManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(0)
    a, b, c = _product(1), _product(2), _product(3)
    # A ragged edge and a hole in a, an overlap of a and b, and c apart from both,
    # so that some blocks hold no burst at all.
    coh_a = rng.uniform(0.2, 0.9, (90, 70)).astype(np.float32)
    coh_a[np.tril_indices(90, -40, 70)] = np.nan
    coh_a[40:45, 20:25] = np.nan
    phase_a = np.where(np.isnan(coh_a), np.nan, rng.uniform(-3, 3, (90, 70)))
    _write(fm, a, west=400_000.0, width=70, phase=phase_a, coherence=coh_a, height=90)
    _write(
        fm,
        b,
        west=400_500.0,
        width=50,
        phase=rng.uniform(-3, 3, (80, 50)),
        coherence=rng.uniform(0.2, 0.9, (80, 50)),
        height=80,
        north=5_099_900.0,
    )
    _write(fm, c, west=401_200.0, width=30, phase=1.0, coherence=0.5, height=30, north=5_099_300.0)

    def stitched(block: int, workers: int) -> np.ndarray:
        monkeypatch.setattr(stitch, "_BLOCK", block)
        monkeypatch.setattr(stitch, "_workers", lambda: workers)
        [result] = stitch_interferograms([a, b, c], fm, overwrite=True)
        with rasterio_open(fm.get_product_path(result)) as ds:
            return ds.read()

    whole = stitched(1024, workers=1)
    np.testing.assert_array_equal(whole, stitched(16, workers=1))
    # Blocks finish out of order on several threads, and are written in order.
    np.testing.assert_array_equal(whole, stitched(16, workers=4))
    # One handle per thread: every burst a block needs closes the one before.
    monkeypatch.setattr(stitch, "_OPEN_HANDLES", 2)
    np.testing.assert_array_equal(whole, stitched(16, workers=2))
    coherence = whole[1]
    assert (coherence == 0.5).any()  # c is stitched
    assert np.isnan(coherence[80:90, :30]).all()  # beyond a's ragged edge


def test_edge_trim_follows_the_coherence_window(fm: FileManager) -> None:
    a = _product(1)
    _write(fm, a, west=400_000.0, width=60, phase=0.0, coherence=0.5)

    [result] = stitch_interferograms([a], fm)

    with rasterio_open(fm.get_product_path(result)) as ds:
        phase = ds.read(1)
        assert ds.tags()["BURST_EDGE_TRIM_PX"] == "4"
    assert np.isnan(phase[100, :4]).all()
    assert np.isfinite(phase[100, 4:56]).all()
    assert np.isnan(phase[100, 56:]).all()


def test_a_single_burst_stitches_without_an_esd_warning(
    fm: FileManager, caplog: pytest.LogCaptureFixture
) -> None:
    a = _product(1)
    _write(fm, a, west=400_000.0, width=60, phase=0.0, coherence=0.5)

    [result] = stitch_interferograms([a], fm)

    assert "ESD" not in caplog.text
    with rasterio_open(fm.get_product_path(result)) as ds:
        assert ds.tags()["ESD_AZIMUTH_SHIFT"] == "N/A"


def test_one_raster_per_orbit_and_pair(fm: FileManager) -> None:
    products = [
        _product(1),
        _product(2),
        _product(1, primary="2026-08-09", secondary="2026-08-21"),
        _product(3, orbit=139),
    ]
    for i, product in enumerate(products):
        _write(fm, product, west=400_000.0 + 400 * i, width=60, phase=0.0, coherence=0.5)

    results = stitch_interferograms(products, fm, burst_edge_trim=False)

    assert [r.rel_orbit_number for r in results] == [66, 66, 139]
    assert [_stitched_bursts(fm, r) for r in results] == ["1_IW2,2_IW2", "1_IW2", "3_IW2"]
    assert [fm.get_product_path(r).name for r in results] == [
        "S1_IFG12_O066D_VV_20260803_20260815.tif",
        "S1_IFG12_O066D_VV_20260809_20260821.tif",
        "S1_IFG12_O139D_VV_20260803_20260815.tif",
    ]


def test_overviews_do_not_average_the_wrapped_phase(fm: FileManager) -> None:
    # Fringes one pixel wide: an averaged or cubic overview would show ~0 rad.
    width = 1100
    phase = np.where(np.arange(width) % 2 == 0, 3.0, -3.0)
    _write(fm, _product(1), west=400_000.0, width=width, phase=phase, coherence=0.5)

    (result,) = stitch_interferograms([_product(1)], fm, burst_edge_trim=False)

    with rasterio_open(fm.get_product_path(result)) as ds:
        assert ds.overviews(1)
        assert ds.tags(ns="IMAGE_STRUCTURE")["OVERVIEW_RESAMPLING"] == "NEAREST"
    with rasterio_open(fm.get_product_path(result), overview_level=0) as ov:
        values = ov.read(1)
    np.testing.assert_allclose(np.abs(values[np.isfinite(values)]), 3.0, atol=1e-5)


def test_bursts_seconds_apart_share_one_raster(fm: FileManager) -> None:
    # Neighbouring bursts of one pass are acquired about 2.8 s apart.
    a = _product(1, primary="2026-08-03 05:30:01", secondary="2026-08-15 05:30:02")
    b = _product(2, primary="2026-08-03 05:30:04", secondary="2026-08-15 05:30:05")
    _write(fm, a, west=400_000.0, width=60, phase=0.0, coherence=0.5)
    _write(fm, b, west=400_400.0, width=60, phase=0.0, coherence=0.5)

    [result] = stitch_interferograms([a, b], fm, burst_edge_trim=False)

    assert _stitched_bursts(fm, result) == "1_IW2,2_IW2"
    assert fm.get_product_path(result).name == "S1_IFG12_O066D_VV_20260803_20260815.tif"


def _write_slcs(fm: FileManager, p: InterferogramProduct) -> None:
    """Place empty SLC files for both dates of a product, so the baseline is attempted."""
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


def test_geometry_tags(fm: FileManager, monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = _product(1), _product(2)
    _write(fm, a, west=400_000.0, width=60, phase=0.0, coherence=0.5)
    _write(fm, b, west=400_400.0, width=60, phase=0.0, coherence=0.5)
    for p in (a, b):
        _write_slcs(fm, p)
    baselines = iter([-100.0, -110.0])
    monkeypatch.setattr(stitch, "perpendicular_baseline", lambda *_: next(baselines))

    [result] = stitch_interferograms([a, b], fm, burst_edge_trim=False)

    with rasterio_open(fm.get_product_path(result)) as ds:
        tags = ds.tags()
    assert tags["PASS_DIRECTION"] == "Descending"
    assert tags["LOOK_DIRECTION"] == "right"
    assert tags["PERPENDICULAR_BASELINE"] == "-105.0 m"


def test_baseline_is_unknown_without_slcs(fm: FileManager) -> None:
    a = _product(1)
    _write(fm, a, west=400_000.0, width=60, phase=0.0, coherence=0.5)

    [result] = stitch_interferograms([a], fm, burst_edge_trim=False)

    with rasterio_open(fm.get_product_path(result)) as ds:
        tags = ds.tags()
    assert tags["PASS_DIRECTION"] == "Descending"
    assert tags["PERPENDICULAR_BASELINE"] == "N/A"


def test_an_unreadable_annotation_leaves_the_baseline_unknown(
    fm: FileManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = _product(1)
    _write(fm, a, west=400_000.0, width=60, phase=0.0, coherence=0.5)
    _write_slcs(fm, a)

    def no_grid_point(*_: object) -> float:
        msg = "no geolocation grid point inside the burst"
        raise ValueError(msg)

    monkeypatch.setattr(stitch, "perpendicular_baseline", no_grid_point)

    [result] = stitch_interferograms([a], fm, burst_edge_trim=False)

    with rasterio_open(fm.get_product_path(result)) as ds:
        assert ds.tags()["PERPENDICULAR_BASELINE"] == "N/A"


def test_a_product_of_another_type_is_refused(fm: FileManager) -> None:
    coherence = CoherenceProduct(
        burst_id=1,
        sub_swath="IW2",
        crs=_UTM32,
        date_primary=Timestamp("2026-08-03"),
        date_secondary=Timestamp("2026-08-15"),
        polarization="VV",
        pass_direction="Descending",
        _rel_orbit_number=66,
    )

    with pytest.raises(TypeError, match="InterferogramProduct"):
        # pyrefly: ignore[bad-argument-type]  # the wrong type under test
        stitch_interferograms([coherence], fm)


def test_bursts_on_another_grid_are_refused(fm: FileManager) -> None:
    a, b = _product(1), _product(2)
    _write(fm, a, west=400_000.0, width=60, phase=0.0, coherence=0.5)
    _write(fm, b, west=400_405.0, width=60, phase=0.0, coherence=0.5)

    with pytest.raises(InconsistentInputsError, match="fraction of a pixel"):
        stitch_interferograms([a, b], fm)


def test_bursts_in_another_crs_are_refused(fm: FileManager) -> None:
    a, b = _product(1), _product(2)
    _write(fm, a, west=400_000.0, width=60, phase=0.0, coherence=0.5)
    _write(fm, b, west=400_400.0, width=60, phase=0.0, coherence=0.5, crs="EPSG:32631")

    with pytest.raises(InconsistentInputsError, match="target grid is EPSG:32632"):
        stitch_interferograms([a, b], fm)


def test_stitched_rasters_are_found_again(fm: FileManager) -> None:
    products = [_product(1), _product(2, orbit=139)]
    for i, product in enumerate(products):
        _write(fm, product, west=400_000.0 + 400 * i, width=60, phase=0.0, coherence=0.5)

    results = stitch_interferograms(products, fm, burst_edge_trim=False)

    assert fm.get_product_path(results[0]).parent == fm.comp_dir
    assert fm.find(StitchedInterferogram) == results
    assert fm.find(StitchedInterferogram, rel_orbit_number=139, baseline_days=12) == results[1:]
    # The per-burst products of the same pair are another type.
    assert len(fm.find(InterferogramProduct)) == 2


def test_polarizations_are_stitched_apart(fm: FileManager) -> None:
    vv, vh = _product(1), _product(1, polarization="VH")
    _write(fm, vv, west=400_000.0, width=60, phase=0.0, coherence=0.5)
    _write(fm, vh, west=400_000.0, width=60, phase=1.0, coherence=0.5, tags={"POLARIZATION": "VH"})

    results = stitch_interferograms([vv, vh], fm, burst_edge_trim=False)

    assert [r.polarization for r in results] == ["VH", "VV"]
    with fm.open(results[0]) as ds:
        np.testing.assert_allclose(ds.read(1)[100, 30], 1.0, atol=1e-6)
        assert ds.tags()["POLARIZATION"] == "VH"


def test_a_product_given_twice_is_stitched_once(fm: FileManager) -> None:
    a = _product(1)
    _write(fm, a, west=400_000.0, width=60, phase=0.0, coherence=0.5)

    [result] = stitch_interferograms([a, _product(1)], fm, burst_edge_trim=False)

    assert _stitched_bursts(fm, result) == "1_IW2"


def test_tags_describe_the_stitched_raster(fm: FileManager) -> None:
    a, b = _product(1), _product(2)
    burst_tags = {"PRODUCT_LEVEL": "L2", "PIPELINE_SOFTWARE_VERSION": "0.0.1", "DEM": "Copernicus"}
    _write(fm, a, west=400_000.0, width=60, phase=0.0, coherence=0.5, tags=burst_tags)
    _write(fm, b, west=400_400.0, width=60, phase=0.0, coherence=0.5, tags=burst_tags)

    [result] = stitch_interferograms([a, b], fm, burst_edge_trim=False)

    with fm.open(result) as ds:
        tags = ds.tags()
    # Stamped by the stitcher, not copied from the bursts.
    assert tags["PRODUCT_LEVEL"] == "L3"
    assert tags["PIPELINE_SOFTWARE_VERSION"] != "0.0.1"
    assert tags["PRODUCT_TYPE"] == "IFG_STITCHED"
    assert tags["RELATIVE_ORBIT_NUMBER"] == "66"
    assert tags["DATE_PRIMARY"] == "2026-08-03"
    assert tags["TEMPORAL_BASELINE_DAYS"] == "12"
    # Inherited from the bursts, which agree on them.
    assert tags["DEM"] == "Copernicus"
    assert tags["COHERENCE_WINDOW_RANGE"] == "15"


@pytest.mark.parametrize(
    ("tags", "match"),
    [
        ({"COHERENCE_WINDOW_RANGE": "25"}, "differ on COHERENCE_WINDOW_RANGE"),
        ({"MULTILOOK_RANGE": "4"}, "differ on MULTILOOK_RANGE"),
        ({"DEM": "SRTM 1Sec HGT"}, "same DEM"),
        ({"PROCESSING_SOFTWARE_VERSION": "13.0.0"}, "same SNAP version"),
    ],
)
def test_bursts_made_with_other_settings_are_refused(
    fm: FileManager, tags: dict[str, str], match: str
) -> None:
    a, b = _product(1), _product(2)
    shared = {"DEM": "Copernicus 30m Global DEM", "PROCESSING_SOFTWARE_VERSION": "14.0.0"}
    _write(fm, a, west=400_000.0, width=60, phase=0.0, coherence=0.5, tags=shared)
    _write(fm, b, west=400_400.0, width=60, phase=0.0, coherence=0.5, tags={**shared, **tags})

    with pytest.raises(InconsistentInputsError, match=match):
        stitch_interferograms([a, b], fm)
    assert fm.find(StitchedInterferogram) == []


class TestExisting:
    @pytest.fixture
    def bursts(self, fm: FileManager) -> list[InterferogramProduct]:
        bursts = [_product(1), _product(2), _product(3)]
        for i, product in enumerate(bursts):
            _write(fm, product, west=400_000.0 + 400 * i, width=60, phase=0.0, coherence=0.5)
        return bursts

    def test_the_same_request_keeps_the_raster(
        self, fm: FileManager, bursts: list[InterferogramProduct]
    ) -> None:
        [first] = stitch_interferograms(bursts[:2], fm)
        path = fm.get_product_path(first)
        written = path.stat().st_mtime_ns
        # Rewritten bursts would change the result; a kept raster reads none of them.
        for product in bursts[:2]:
            fm.get_product_path(product).unlink()

        [again] = stitch_interferograms(reversed(bursts[:2]), fm)

        assert again == first
        assert path.stat().st_mtime_ns == written

    def test_other_bursts_are_refused(
        self, fm: FileManager, bursts: list[InterferogramProduct]
    ) -> None:
        # Previously the wider raster silently replaced the narrower one.
        stitch_interferograms(bursts[:2], fm)

        with pytest.raises(ProductSettingsMismatchError, match="STITCHED_BURSTS") as excinfo:
            stitch_interferograms(bursts, fm)

        assert excinfo.value.differences == {
            "STITCHED_BURSTS": ("1_IW2,2_IW2", "1_IW2,2_IW2,3_IW2")
        }

    def test_another_trim_is_refused(
        self, fm: FileManager, bursts: list[InterferogramProduct]
    ) -> None:
        stitch_interferograms(bursts, fm)

        with pytest.raises(ProductSettingsMismatchError, match="burst_edge_trim") as excinfo:
            stitch_interferograms(bursts, fm, burst_edge_trim=False)

        assert excinfo.value.differences == {"BURST_EDGE_TRIM_PX": ("4", "0")}

    def test_overwrite_replaces_the_raster(
        self, fm: FileManager, bursts: list[InterferogramProduct]
    ) -> None:
        stitch_interferograms(bursts[:2], fm)

        [result] = stitch_interferograms(bursts, fm, overwrite=True)

        assert _stitched_bursts(fm, result) == "1_IW2,2_IW2,3_IW2"

    def test_nothing_is_written_when_one_existing_raster_differs(
        self, fm: FileManager, bursts: list[InterferogramProduct]
    ) -> None:
        later = _product(1, primary="2026-08-15", secondary="2026-08-27")
        _write(fm, later, west=400_000.0, width=60, phase=0.0, coherence=0.5)
        stitch_interferograms([later], fm)

        with pytest.raises(ProductSettingsMismatchError):
            stitch_interferograms([*bursts, later], fm, burst_edge_trim=False)

        assert len(fm.find(StitchedInterferogram)) == 1

    def test_a_raster_without_the_tags_is_refused(
        self, fm: FileManager, bursts: list[InterferogramProduct]
    ) -> None:
        [result] = stitch_interferograms(bursts, fm, burst_edge_trim=False)
        _retag(fm, result, drop="STITCHED_BURSTS")

        with pytest.raises(ProductSettingsMismatchError, match="recorded none"):
            stitch_interferograms(bursts, fm, burst_edge_trim=False)

    def test_a_trim_that_cannot_be_derived_is_refused(
        self, fm: FileManager, bursts: list[InterferogramProduct]
    ) -> None:
        [result] = stitch_interferograms(bursts, fm, burst_edge_trim=False)
        _retag(fm, result, drop="COHERENCE_WINDOW_RANGE")

        with pytest.raises(ValueError, match="does not record COHERENCE_WINDOW_RANGE"):
            stitch_interferograms(bursts, fm)


def test_stitched_product_keeps_the_day_of_its_dates() -> None:
    burst = _product(1, primary="2026-08-03 05:30:01", secondary="2026-08-15 05:30:02")

    stitched = StitchedInterferogram.from_interferogram(burst)

    assert stitched.date_primary == Timestamp("2026-08-03")
    assert stitched.baseline_days == 12
    assert stitched.product_type == "IFG_STITCHED"


def test_stitched_product_refuses_an_unknown_pass_direction() -> None:
    with pytest.raises(ValueError, match="pass_direction"):
        StitchedInterferogram(
            rel_orbit_number=66,
            # pyrefly: ignore[bad-argument-type]  # the invalid value under test
            pass_direction="Sideways",
            polarization="VV",
            date_primary=Timestamp("2026-08-03"),
            date_secondary=Timestamp("2026-08-15"),
        )


_SHIFT = 15e-6
_BASE_PHASE = 0.3


def _doppler(hertz: float) -> dict[str, str]:
    """Tags giving a burst a constant Doppler centroid."""
    model = DopplerCentroid(x0=0.0, y0=0.0, scale=1e4, coefficients=(hertz,) + (0.0,) * 9)
    return {"DOPPLER_CENTROID": model.to_tag()}


class TestEsd:
    """Two bursts seen 4.8 kHz apart, misregistered by 15 us: 0.45 rad at the seam."""

    @staticmethod
    def _pair(
        fm: FileManager, *, height: int = 800, shift: float = _SHIFT
    ) -> tuple[InterferogramProduct, ...]:
        a, b = _product(1), _product(2)
        # A 20-pixel overlap, 800 rows long: four 2.5 km blocks once the edges are trimmed.
        for product, west, hertz in ((a, 400_000.0, 2400.0), (b, 400_400.0, -2400.0)):
            _write(
                fm,
                product,
                west=west,
                width=60,
                height=height,
                phase=_BASE_PHASE + 2 * np.pi * hertz * shift,
                coherence=0.9,
                tags=_doppler(hertz),
            )
        return a, b

    def test_the_shift_is_found_and_removed(self, fm: FileManager) -> None:
        a, b = self._pair(fm)

        [result] = stitch_interferograms([a, b], fm, burst_edge_trim=False)

        with fm.open(result) as ds:
            phase = ds.read(1)
            tags = ds.tags()
        np.testing.assert_allclose(phase, _BASE_PHASE, atol=1e-5)
        assert tags["ESD"] == "true"
        assert tags["ESD_AZIMUTH_SHIFT"] == "15.000 us"
        assert (tags["ESD_BLOCKS"], tags["ESD_BLOCKS_ACCEPTED"], tags["ESD_SEAMS"]) == (
            "4",
            "4",
            "1",
        )
        assert tags["ESD_SEAM_STEP_MAX"] == "0.000 rad"
        assert "phase consistency of 0.4" in tags["ESD_METHOD"]

    def test_without_esd_the_seam_steps(self, fm: FileManager) -> None:
        a, b = self._pair(fm)

        [result] = stitch_interferograms([a, b], fm, burst_edge_trim=False, esd=False)

        with fm.open(result) as ds:
            row = ds.read(1)[400]
            tags = ds.tags()
        step = 2 * np.pi * 4800.0 * _SHIFT
        np.testing.assert_allclose(row[:50] - row[50:].mean(), step, atol=1e-5)
        assert tags["ESD"] == "false"
        assert "ESD_AZIMUTH_SHIFT" not in tags

    def test_a_large_shift_is_removed_and_warned_about(
        self, fm: FileManager, caplog: pytest.LogCaptureFixture
    ) -> None:
        a, b = self._pair(fm, shift=60e-6)

        [result] = stitch_interferograms([a, b], fm, burst_edge_trim=False)

        with fm.open(result) as ds:
            np.testing.assert_allclose(ds.read(1), _BASE_PHASE, atol=1e-5)
        assert "orbits of the pair may be wrong" in caplog.text

    def test_threads_do_not_change_the_estimate(
        self, fm: FileManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        a, b = self._pair(fm)

        def stitched(workers: int) -> tuple[np.ndarray, dict[str, str]]:
            monkeypatch.setattr(stitch, "_workers", lambda: workers)
            [result] = stitch_interferograms([a, b], fm, burst_edge_trim=False, overwrite=True)
            with fm.open(result) as ds:
                return ds.read(), ds.tags()

        (serial, serial_tags), (parallel, parallel_tags) = stitched(1), stitched(4)

        np.testing.assert_array_equal(serial, parallel)
        assert {k: v for k, v in serial_tags.items() if k.startswith("ESD")} == {
            k: v for k, v in parallel_tags.items() if k.startswith("ESD")
        }

    def test_bright_pixels_do_not_carry_a_block_of_noise(self, fm: FileManager) -> None:
        """Every pixel votes once, so 2 % bright pixels cannot make noise look consistent."""
        # When blocks summed I1 conj(I2) as it is, the bright pixels made such blocks pass.
        a, b = _product(1), _product(2)
        rng = np.random.default_rng(0)
        bright = np.zeros((800, 60), dtype=bool)
        bright[::7, ::7] = True
        noise = rng.uniform(-np.pi, np.pi, (800, 60))
        for product, west, hertz, phase in (
            (a, 400_000.0, 2400.0, np.where(bright, 2 * np.pi * 2400.0 * 60e-6, 0.0)),
            (b, 400_400.0, -2400.0, np.where(bright, -2 * np.pi * 2400.0 * 60e-6, noise)),
        ):
            _write(
                fm,
                product,
                west=west,
                width=60,
                height=800,
                phase=phase,
                coherence=0.9,
                tags=_doppler(hertz),
                amplitude=np.where(bright, 30.0, 1.0),
            )

        [result] = stitch_interferograms([a, b], fm, burst_edge_trim=False)

        with fm.open(result) as ds:
            tags = ds.tags()
        assert tags["ESD_AZIMUTH_SHIFT"] == "N/A"
        assert (tags["ESD_BLOCKS"], tags["ESD_BLOCKS_ACCEPTED"]) == ("4", "0")

    def test_pixels_without_amplitude_form_no_block(self, fm: FileManager) -> None:
        a, b = _product(1), _product(2)
        for product, west, hertz, amplitude in (
            (a, 400_000.0, 2400.0, 1.0),
            (b, 400_400.0, -2400.0, 0.0),
        ):
            _write(
                fm,
                product,
                west=west,
                width=60,
                height=800,
                phase=0.0,
                coherence=0.9,
                tags=_doppler(hertz),
                amplitude=amplitude,
            )

        [result] = stitch_interferograms([a, b], fm, burst_edge_trim=False)

        with fm.open(result) as ds:
            assert ds.tags()["ESD_BLOCKS"] == "0"

    def test_a_single_burst_needs_no_doppler_centroid(self, fm: FileManager) -> None:
        a = _product(1)
        _write(
            fm,
            a,
            west=400_000.0,
            width=60,
            phase=0.0,
            coherence=0.5,
            tags={"DOPPLER_CENTROID": "N/A"},
        )

        [result] = stitch_interferograms([a], fm, burst_edge_trim=False)

        with fm.open(result) as ds:
            assert ds.tags()["ESD"] == "true"

    def test_too_few_blocks_leave_the_phase_as_it_is(
        self, fm: FileManager, caplog: pytest.LogCaptureFixture
    ) -> None:
        a, b = self._pair(fm, height=200)

        [result] = stitch_interferograms([a, b], fm, burst_edge_trim=False)

        with fm.open(result) as ds:
            row = ds.read(1)[100]
            tags = ds.tags()
        np.testing.assert_allclose(row[:50], _BASE_PHASE + 2 * np.pi * 2400.0 * _SHIFT, atol=1e-5)
        assert tags["ESD_AZIMUTH_SHIFT"] == "N/A"
        assert tags["ESD_BLOCKS_ACCEPTED"] == "1"
        assert tags["ESD_SEAM_STEP_MEDIAN"] == tags["ESD_SEAM_STEP_MAX"] == "N/A"
        assert "without the azimuth correction" in caplog.text

    def test_another_esd_setting_is_refused(self, fm: FileManager) -> None:
        a, b = self._pair(fm)
        stitch_interferograms([a, b], fm, burst_edge_trim=False)

        with pytest.raises(ProductSettingsMismatchError, match="ESD"):
            stitch_interferograms([a, b], fm, burst_edge_trim=False, esd=False)

    def test_a_burst_without_its_doppler_centroid_stops_before_any_write(
        self, fm: FileManager
    ) -> None:
        a, b = self._pair(fm)
        # A second pair, stitched first, whose bursts lack the model.
        c = _product(1, primary="2026-07-22", secondary="2026-08-03")
        _write(fm, c, west=400_000.0, width=60, phase=0.0, coherence=0.5)
        d = _product(2, primary="2026-07-22", secondary="2026-08-03")
        _write(
            fm,
            d,
            west=400_400.0,
            width=60,
            phase=0.0,
            coherence=0.5,
            tags={"DOPPLER_CENTROID": "N/A"},
        )

        with pytest.raises(ValueError, match="records no Doppler centroid"):
            stitch_interferograms([a, b, c, d], fm, burst_edge_trim=False)

        assert not list(fm.comp_dir.rglob("*.tif"))


def test_a_large_extent_is_written_as_bigtiff(
    fm: FileManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A whole orbit exceeds 4 GB uncompressed, which a classic TIFF cannot hold."""
    # Previously failed with "error occurred while writing a dirty block" past 4 GB.
    a = _product(1)
    _write(fm, a, west=400_000.0, width=60, phase=0.0, coherence=0.5)
    opened: list[dict[str, Any]] = []
    real_open = stitch.rasterio_open

    def recording_open(*args: Any, **kwargs: Any) -> Any:
        """Record the profile of each raster opened for writing."""
        if args[1:2] == ("w",):
            opened.append(kwargs)
        return real_open(*args, **kwargs)

    monkeypatch.setattr(stitch, "rasterio_open", recording_open)

    stitch_interferograms([a], fm, burst_edge_trim=False)

    assert [kwargs.get("BIGTIFF") for kwargs in opened] == ["IF_SAFER"]
    assert stitch._DEFAULT_PROFILE["BIGTIFF"] == "IF_SAFER"


@pytest.mark.parametrize("stage", ["_footprint", "_esd_block", "_stitch_block"])
def test_a_failing_task_stops_the_stitch_and_its_threads(
    fm: FileManager, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    a, b = TestEsd._pair(fm)
    monkeypatch.setattr(stitch, "_BLOCK", 16)
    monkeypatch.setattr(stitch, "_workers", lambda: 3)

    def fail(*_: object) -> None:
        msg = "read failed"
        raise OSError(msg)

    monkeypatch.setattr(stitch, stage, fail)
    before = threading.active_count()

    with pytest.raises(OSError, match="read failed"):
        stitch_interferograms([a, b], fm, burst_edge_trim=False)

    assert threading.active_count() == before
    assert not list(fm.comp_dir.rglob("*.tif"))


def test_the_pool_yields_in_order_whatever_finishes_first() -> None:
    rng = np.random.default_rng(0)
    delays = rng.uniform(0, 0.005, 40)

    def task(_: object, i: int) -> int:
        time.sleep(delays[i])
        return i

    with stitch._SourcePool([], 4) as pool:
        assert list(pool.map(task, range(40), ahead=40)) == list(range(40))


def test_an_error_cancels_the_tasks_no_thread_has_started() -> None:
    """The caller does not wait for a whole stage's reads after an error."""
    release = threading.Event()
    ran: list[int] = []

    def task(_: object, i: int) -> None:
        if i == 0:
            msg = "read failed"
            raise OSError(msg)
        ran.append(i)
        release.wait()

    timer = threading.Timer(0.2, release.set)
    timer.start()
    with pytest.raises(OSError, match="read failed"), stitch._SourcePool([], 1) as pool:
        list(pool.map(task, range(100), ahead=100))
    timer.join()

    # Task 1 may have started before the error reached the caller; no later one did.
    assert ran in ([], [1])


def test_threads_started_before_one_fails_are_ended(monkeypatch: pytest.MonkeyPatch) -> None:
    started = 0
    real_start = threading.Thread.start

    def start(thread: threading.Thread) -> None:
        nonlocal started
        if started == 2:
            msg = "can't start new thread"
            raise RuntimeError(msg)
        started += 1
        real_start(thread)

    monkeypatch.setattr(threading.Thread, "start", start)
    before = threading.active_count()

    with pytest.raises(RuntimeError, match="can't start"):
        stitch._SourcePool([], 4)

    assert threading.active_count() == before


def test_a_thread_past_its_handle_cap_closes_them_all(fm: FileManager) -> None:
    a, b = _product(1), _product(2)
    _write(fm, a, west=400_000.0, width=60, phase=0.0, coherence=0.5)
    _write(fm, b, west=400_400.0, width=60, phase=1.0, coherence=0.5)
    paths = [fm.get_product_path(a), fm.get_product_path(b)]
    sources = stitch._Sources(paths, cap=1)
    try:
        first = sources[0]
        assert sources[0] is first
        second = sources[1]
        assert first.closed
        assert not second.closed
    finally:
        sources.close()
    assert second.closed
