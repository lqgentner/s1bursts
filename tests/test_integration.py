"""Live integration tests against CDSE and a local SNAP install.

Deselected by default (see ``addopts`` in pyproject.toml); run with::

    uv run pytest -m integration

Each test skips itself when its prerequisites (network credentials, SNAP)
are not configured, so the suite degrades gracefully on machines without a
full setup. Credentials are read from the environment or a ``.env`` file in
the working directory — on a development machine, symlink or copy the
project ``.env`` here (it is gitignored).
"""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import TYPE_CHECKING

from freezebase.raster import rasterio_open
import numpy as np
from pandas import Timestamp
import pyproj
import pyproj.datadir
import pytest

from s1bursts import (
    BurstCatalog,
    BurstProcessor,
    CoherenceConfig,
    FileManager,
    GTCConfig,
    InterferogramConfig,
    MGRSGeoBox,
    ResolutionWeighter,
    SearchQuery,
    SNAPConfig,
    TimeRange,
    stitch_interferograms,
)
from s1bursts.burst import BurstPairCollection
from s1bursts.config import get_settings
from s1bursts.dem import _get_transformer
from s1bursts.errors import ConfigurationError
from s1bursts.esd import MIN_BLOCKS, DopplerCentroid
from s1bursts.product import Layer, RTCLRWComposite
from s1bursts.snap_client import (
    _EPHEMERIS_JAR,
    EXTERNAL_DEM_FIXED_IN,
    _module_version,
    _resolve_gpt_path,
    external_dem_needs_half_pixel_shift,
    snap_dem_module_version,
)
from tests.dem_probe import PROBE_CENTRE, measure_dem_sampling
from tests.safe_conformance import check_burst_safe, compare_burst_safes

if TYPE_CHECKING:
    from collections.abc import Callable

    from s1bursts.burst import Burst, BurstCollection
    from s1bursts.product import InterferogramProduct
    from tests.dem_probe import DEMProbe

pytestmark = pytest.mark.integration

# Aletsch glacier burst used across all live tests (~100 MB download)
BURST_ID = 30346
SUB_SWATH = "IW1"
POLARIZATION = "VV"
TIME_RANGE = TimeRange("2022-08-20", "2022-08-29")
# Interferometric processing needs a second acquisition of the same burst: the
# 12-day repeat that follows the one above, which is also the pair the HyP3
# coherence validation uses for this burst (see tests/insar_validation.py).
PAIR_TIME_RANGE = TimeRange("2022-08-20", "2022-09-09")
PAIR_BASELINE_DAYS = 12

_settings = get_settings()

requires_cdse_credentials = pytest.mark.skipif(
    _settings.cdse.username is None or _settings.cdse.password is None,
    reason="CDSE_USERNAME / CDSE_PASSWORD not configured",
)
requires_cdse_s3 = pytest.mark.skipif(
    _settings.cdse.s3.profile is None
    and (_settings.cdse.s3.access_key_id is None or _settings.cdse.s3.secret_access_key is None),
    reason="CDSE_S3_PROFILE or CDSE_S3_ACCESS_KEY_ID / CDSE_S3_SECRET_ACCESS_KEY not configured",
)


def _gpt_available() -> bool:
    try:
        _resolve_gpt_path(None, _settings.snap)
    except ConfigurationError:
        return False
    return True


_skip_without_gpt = pytest.mark.skipif(
    not _gpt_available(),
    reason="SNAP `gpt` executable not resolvable (set SNAP_BIN or add gpt to PATH)",
)


def requires_snap[F: Callable[..., None]](test: F) -> F:
    """Mark a test as SNAP-dependent, and skip it where `gpt` cannot be resolved.

    The `snap` marker travels with the skip so that the two cannot drift apart.
    The SNAP-version matrix in `integration.yml` selects `integration and snap`
    for every leg after the first, and a SNAP test carrying only the skip would
    be deselected there rather than run against the second version.

    Parameters
    ----------
    test : callable
        The test function to mark.

    Returns
    -------
    callable
        The same test, marked `snap` and skipped where SNAP is unavailable.
    """
    return pytest.mark.snap(_skip_without_gpt(test))


@pytest.fixture(scope="module")
def file_manager(tmp_path_factory: pytest.TempPathFactory) -> FileManager:
    return FileManager(base_dir=tmp_path_factory.mktemp("s1bursts-integration"))


@pytest.fixture(scope="module")
def catalog(file_manager: FileManager) -> BurstCatalog:
    return BurstCatalog(file_manager=file_manager)


@pytest.fixture(scope="module")
def query() -> SearchQuery:
    return SearchQuery(
        time_range=TIME_RANGE,
        burst_id=BURST_ID,
        sub_swath=SUB_SWATH,
        polarization=POLARIZATION,
    )


class TestCatalogSearch:
    """Catalog search needs network access but no credentials."""

    def test_search_returns_expected_burst(
        self,
        catalog: BurstCatalog,
        query: SearchQuery,
    ) -> None:
        bursts = catalog.search(query)

        assert len(bursts) >= 1
        burst = bursts[0]
        assert burst.burst_id == BURST_ID
        assert burst.sub_swath == SUB_SWATH
        assert burst.date in TIME_RANGE
        assert burst.cdse_id is not None
        assert burst.parent_product_name is not None

    def test_near_identical_timestamp_products_are_deduplicated(
        self,
        catalog: BurstCatalog,
    ) -> None:
        """CDSE returns two products for this burst whose timestamps differ by ~6 us.

        They come from two overlapping parent SLC slices and differ in extent. The
        collection must collapse them to a single burst, keeping the more complete
        product (more samples/lines) rather than merely the most recent, and warn.
        """
        query = SearchQuery(
            burst_id=78124,
            sub_swath="IW1",
            polarization="VH",
            time_range=TimeRange("2018-07-24", "2018-07-26"),
        )

        with pytest.warns(UserWarning, match="most complete"):
            bursts = catalog.search(query)

        days = [burst.date.normalize() for burst in bursts]
        # No two surviving bursts share a calendar day.
        assert len(days) == len(set(days))
        # The fuller product (23281 vs 22424 samples/burst) is kept, even though it
        # has the slightly earlier sensing time.
        kept = next(b for b in bursts if b.date.normalize() == Timestamp("2018-07-25", tz="UTC"))
        assert kept.cdse_id == "e756a6f6-91a2-4d7e-b818-b2b3c3988cf6"


@pytest.fixture(scope="module")
def downloaded_bursts(catalog: BurstCatalog, query: SearchQuery) -> BurstCollection:
    """Download one burst via the OData endpoint (skips without credentials)."""
    if _settings.cdse.username is None or _settings.cdse.password is None:
        pytest.skip("CDSE_USERNAME / CDSE_PASSWORD not configured")
    bursts = catalog.search(query)[0:1]
    summary = catalog.download(bursts, endpoint="odata")
    assert summary.n_failed == 0, [str(item.error) for item in summary.failed_items]
    return bursts


class TestDownload:
    @requires_cdse_credentials
    def test_odata_download_produces_slc_zip(
        self,
        catalog: BurstCatalog,
        downloaded_bursts: BurstCollection,
    ) -> None:
        slc_path = catalog.file_manager.get_slc_path(downloaded_bursts[0])

        assert slc_path.exists()
        assert slc_path.stat().st_size > 10_000_000  # sanity: tens of MB

    @requires_cdse_s3
    def test_s3_extraction_produces_slc_zip(self, s3_extracted_burst: Path) -> None:
        assert s3_extracted_burst.exists()
        assert s3_extracted_burst.stat().st_size > 10_000_000


@pytest.fixture(scope="module")
def s3_extracted_burst(
    catalog: BurstCatalog,
    query: SearchQuery,
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """Extract the reference burst from S3 with this package's own extractor."""
    if _settings.cdse.s3.profile is None and (
        _settings.cdse.s3.access_key_id is None or _settings.cdse.s3.secret_access_key is None
    ):
        pytest.skip("CDSE S3 credentials not configured")

    burst: Burst = catalog.search(query)[0]
    assert burst.parent_product_name is not None
    save_path = tmp_path_factory.mktemp("s3-extract") / "burst-from-s3.zip"

    catalog.client.download_burst_from_s3(
        save_path=save_path,
        parent_product_name=burst.parent_product_name,
        polarization=burst.polarization,
        sub_swath=burst.sub_swath,
        burst_id=burst.burst_id,
    )
    return save_path


class TestReferenceConformance:
    """Validate the S3 extractor against CDSE's own product for the same burst.

    Products served by CDSE's OData burst endpoint are the behavioral source of
    truth for the S3 fallback wherever the two endpoints overlap.
    """

    @requires_cdse_s3
    def test_extracted_burst_satisfies_the_reference_contract(
        self,
        s3_extracted_burst: Path,
    ) -> None:
        violations = check_burst_safe(s3_extracted_burst, sub_swath=SUB_SWATH)

        assert violations == [], "\n".join(violations)

    @requires_cdse_credentials
    @requires_cdse_s3
    def test_matches_the_burst_cdse_serves_for_the_same_id(
        self,
        s3_extracted_burst: Path,
        downloaded_bursts: BurstCollection,
        catalog: BurstCatalog,
    ) -> None:
        """The S3 extraction must equal CDSE's own burst, file for file and pixel for pixel.

        The single tolerated difference is the GCP row offset some CDSE products
        carry; it is reported explicitly rather than ignored (see
        ``tests/safe_conformance._diff_gcps``).
        """
        reference = catalog.file_manager.get_slc_path(downloaded_bursts[0])
        assert Path(str(reference)).exists(), "OData reference burst was not downloaded"

        differences = compare_burst_safes(s3_extracted_burst, Path(str(reference)))
        unexpected = [d for d in differences if not d.startswith("KNOWN DEVIATION:")]

        assert unexpected == [], "\n".join(unexpected)


@pytest.fixture(scope="module")
def downloaded_pair(catalog: BurstCatalog) -> BurstPairCollection:
    """Download both bursts of one 12-day pair (skips without credentials).

    Shares the module's file manager with :func:`downloaded_bursts`, so the
    primary is only downloaded once when both fixtures are used.
    """
    if _settings.cdse.username is None or _settings.cdse.password is None:
        pytest.skip("CDSE_USERNAME / CDSE_PASSWORD not configured")
    bursts = catalog.search(
        SearchQuery(
            time_range=PAIR_TIME_RANGE,
            burst_id=BURST_ID,
            sub_swath=SUB_SWATH,
            polarization=POLARIZATION,
        ),
    )
    pairs = bursts.find_pairs(baseline=PAIR_BASELINE_DAYS)[0:1]
    assert len(pairs) == 1, (
        f"no {PAIR_BASELINE_DAYS}-day pair for burst {BURST_ID} in {PAIR_TIME_RANGE}"
    )
    summary = catalog.download(pairs, endpoint="odata")
    assert summary.n_failed == 0, [str(item.error) for item in summary.failed_items]
    return pairs


@pytest.fixture(scope="module")
def downloaded_strip(
    catalog: BurstCatalog, downloaded_pair: BurstPairCollection
) -> BurstPairCollection:
    """Download the same pair of the next burst along the track as well."""
    bursts = catalog.search(
        SearchQuery(
            time_range=PAIR_TIME_RANGE,
            burst_id=BURST_ID + 1,
            sub_swath=SUB_SWATH,
            polarization=POLARIZATION,
        ),
    )
    neighbour = bursts.find_pairs(baseline=PAIR_BASELINE_DAYS)[0]
    first = downloaded_pair[0]
    # One data take, so the two bursts are seconds apart.
    assert neighbour.primary.date.normalize() == first.primary.date.normalize()
    strip = BurstPairCollection.from_pairs([first, neighbour])
    summary = catalog.download(strip, endpoint="odata")
    assert summary.n_failed == 0, [str(item.error) for item in summary.failed_items]
    return strip


class TestSnapProcessing:
    @requires_cdse_credentials
    @requires_snap
    def test_gpt_creates_rtc_backscatter(
        self,
        file_manager: FileManager,
        downloaded_bursts: BurstCollection,
    ) -> None:
        """End-to-end GPT smoke test: SLC zip -> RTC GeoTIFF (takes minutes)."""
        # Explicit modest resource budget: the machine-wide SNAP_MAX_RAM_GB /
        # SNAP_MAX_WORKERS may be tuned for a larger production VM, and an
        # oversized -Xmx gets the JVM OOM-killed on smaller dev machines.
        # A single-burst RTC fits in a ~3 GB heap.
        processor = BurstProcessor(
            file_manager,
            SNAPConfig(max_workers=1, max_ram_gb=6),
            show_progress=False,
            continue_on_error=False,
        )

        summary = processor.create_backscatter(
            downloaded_bursts,
            crs=pyproj.CRS("EPSG:32632"),
        )

        assert summary.n_failed == 0, [str(item.error) for item in summary.failed_items]
        product_path = file_manager.get_product_path(summary.products[0])
        assert product_path.exists()
        with rasterio_open(product_path) as src:
            assert src.count == 2  # gamma0 + scattering_area
            assert src.crs.to_epsg() == 32632
            # SNAP's GeoTIFF writer drops the NODATA tag; _finalize_product re-stamps it
            assert src.nodata is not None
            assert np.isnan(src.nodata)

            bands = src.read()

        valid = np.isfinite(bands)
        assert valid.mean() > 0.1
        # gamma0 is a power ratio and scattering_area an area: both positive where
        # defined. This is also what catches a no-data marker that survived
        # `_normalize_nodata` — the sentinel is finite, so nothing else would.
        assert (bands[valid] > 0).all()

    @requires_cdse_s3
    @requires_snap
    def test_gpt_processes_the_exact_s3_extracted_artifact(
        self,
        catalog: BurstCatalog,
        query: SearchQuery,
        s3_extracted_burst: Path,
        tmp_path_factory: pytest.TempPathFactory,
    ) -> None:
        """The S3-extracted ZIP itself must be readable by SNAP, not merely well formed.

        The archive produced by :func:`extract_burst_from_s3` is placed where the
        file manager expects the SLC, so GPT consumes that exact byte stream.
        """
        bursts = catalog.search(query)[0:1]
        file_manager = FileManager(base_dir=tmp_path_factory.mktemp("s3-snap"))
        slc_path = Path(str(file_manager.get_slc_path(bursts[0])))
        slc_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(s3_extracted_burst, slc_path)

        processor = BurstProcessor(
            file_manager,
            SNAPConfig(max_workers=1, max_ram_gb=6),
            show_progress=False,
            continue_on_error=False,
        )
        summary = processor.create_backscatter(bursts, crs=pyproj.CRS("EPSG:32632"))

        assert summary.n_failed == 0, [str(item.error) for item in summary.failed_items]
        with rasterio_open(file_manager.get_product_path(summary.products[0])) as src:
            assert src.crs.to_epsg() == 32632
            assert src.count == 2
            # A burst that decoded correctly has real signal, not an empty frame.
            assert np.isfinite(src.read(1)).any()

    @requires_cdse_credentials
    @requires_snap
    def test_gpt_creates_gtc_backscatter(
        self,
        file_manager: FileManager,
        downloaded_bursts: BurstCollection,
    ) -> None:
        """The un-flattened branch of the backscatter graph: SLC zip -> GTC GeoTIFF.

        RTC is covered above; this runs the same graph with Terrain-Flattening
        removed, which is a different node chain and a different output band.
        """
        processor = BurstProcessor(
            file_manager,
            SNAPConfig(max_workers=1, max_ram_gb=6),
            show_progress=False,
            continue_on_error=False,
        )
        config = GTCConfig()

        summary = processor.create_backscatter(
            downloaded_bursts,
            crs=pyproj.CRS("EPSG:32632"),
            config=config,
        )

        assert summary.n_failed == 0, [str(item.error) for item in summary.failed_items]
        product_path = file_manager.get_product_path(summary.products[0])
        assert product_path.exists()

        with rasterio_open(product_path) as src:
            # beta0 alone: no Terrain-Flattening, so no scattering_area.
            assert src.count == len(config.output_bands) == 1
            assert src.descriptions == tuple(config.output_bands)
            assert src.crs.to_epsg() == 32632
            assert src.nodata is not None
            assert np.isnan(src.nodata)

            beta0 = src.read(1)

        valid = np.isfinite(beta0)
        assert valid.mean() > 0.1
        # Radar brightness is a power ratio: positive wherever it is defined.
        assert (beta0[valid] > 0).all()

    @requires_cdse_credentials
    @requires_snap
    def test_gpt_creates_coherence(
        self,
        file_manager: FileManager,
        downloaded_pair: BurstPairCollection,
    ) -> None:
        """End-to-end GPT smoke test for the coherence graph: two SLC zips -> coherence.

        `pytest -m validation` compares these numbers against ASF HyP3; what is
        asserted here is that the graph runs and that its product satisfies the
        definition of coherence — one band, bounded to [0, 1], on the standard
        grid.
        """
        # The interferogram test's budget: this graph also subtracts topographic phase.
        processor = BurstProcessor(
            file_manager,
            SNAPConfig(max_workers=1, max_ram_gb=8, threads_per_job=2),
            show_progress=False,
            continue_on_error=False,
        )
        config = CoherenceConfig()

        summary = processor.create_coherences(
            downloaded_pair,
            crs=pyproj.CRS("EPSG:32632"),
            config=config,
        )

        assert summary.n_failed == 0, [str(item.error) for item in summary.failed_items]
        product_path = file_manager.get_product_path(summary.products[0])
        assert product_path.exists()

        with rasterio_open(product_path) as src:
            assert src.count == len(config.output_bands) == 1
            assert src.descriptions == tuple(config.output_bands)
            assert src.crs.to_epsg() == 32632
            assert src.nodata is not None
            assert np.isnan(src.nodata)
            spacing = config.grid_spacing
            assert src.res == (spacing, spacing)
            assert src.transform.c % spacing == pytest.approx(0.0)
            assert src.transform.f % spacing == pytest.approx(0.0)

            coh = src.read(1)

        valid = np.isfinite(coh)
        # A geocoded burst is a parallelogram in its box, so much of it is NaN.
        assert valid.mean() > 0.1
        # A normalised correlation magnitude: outside [0, 1] means the wrong band.
        assert coh[valid].min() >= 0.0
        assert coh[valid].max() <= 1.0
        # An exact zero means `replace_zeros_with_nan` silently stopped.
        assert not (coh[valid] == 0).any()
        # Some alpine ground stays correlated over 12 days; noise would sit near zero.
        assert np.median(coh[valid]) > 0.1

    @requires_cdse_credentials
    @requires_snap
    def test_gpt_creates_interferogram(
        self,
        file_manager: FileManager,
        downloaded_pair: BurstPairCollection,
    ) -> None:
        """End-to-end GPT test for the interferometric graph: two SLC zips -> IFG.

        The phase is validated against HyP3 by `pytest -m validation`, so what is
        asserted of it here is that the graph runs and that its product is shaped
        like a geocoded complex interferogram. The coherence band is compared with
        the coherence product of the same pair.
        """
        # A larger budget than the RTC tests above, and fewer threads: the peak
        # is InterferogramOp's topographic-phase step, which triangulates the
        # DEM per tile, so concurrent tiles multiply it. 6 GB across the default
        # eight threads runs out of Java heap there; 8 GB across two does not.
        processor = BurstProcessor(
            file_manager,
            SNAPConfig(max_workers=1, max_ram_gb=8, threads_per_job=2),
            show_progress=False,
            continue_on_error=False,
        )
        config = InterferogramConfig()
        crs = pyproj.CRS("EPSG:32632")

        summary = processor.create_interferograms(downloaded_pair, crs=crs, config=config)

        assert summary.n_failed == 0, [str(item.error) for item in summary.failed_items]
        product_path = file_manager.get_product_path(summary.products[0])
        assert product_path.exists()

        with rasterio_open(product_path) as src:
            assert src.count == len(config.output_bands) == 3
            assert src.descriptions == tuple(config.output_bands)
            assert src.crs.to_epsg() == 32632
            # SNAP's GeoTIFF writer drops the NODATA tag; _finalize_product re-stamps it
            assert src.nodata is not None
            assert np.isnan(src.nodata)
            # Single-look output on the standard grid: no Multilook step changes
            # the posting, and pixel corners sit on multiples of the spacing.
            spacing = config.grid_spacing
            assert src.res == (spacing, spacing)
            assert src.transform.c % spacing == pytest.approx(0.0)
            assert src.transform.f % spacing == pytest.approx(0.0)
            bounds = src.bounds

            ifg_real, ifg_imag, coherence = src.read()

        valid = np.isfinite(ifg_real)
        # A geocoded burst is a parallelogram in its bounding box, so a large
        # share of the frame is legitimately NaN — but most of it is not.
        assert valid.mean() > 0.1
        # Real and imaginary parts are the two halves of one complex sample and
        # are therefore valid over exactly the same pixels. Their coherence is
        # estimated over a window, so it also covers a sample without a phase.
        assert np.array_equal(valid, np.isfinite(ifg_imag))
        assert np.isfinite(coherence[valid]).all()
        # Interferometric phase, not a magnitude image: both components take
        # either sign.
        for band, name in ((ifg_real, "ifg_real"), (ifg_imag, "ifg_imag")):
            assert (band[valid] > 0).any(), f"{name} has no positive samples"
            assert (band[valid] < 0).any(), f"{name} has no negative samples"

        # The Interferogram operator's coherence is the Coherence operator's with
        # its SNAP 14 options off, so the band is the coherence product of the
        # same pair. A SNAP whose two operators diverge fails here.
        coherences = processor.create_coherences(
            downloaded_pair,
            crs=crs,
            config=CoherenceConfig(window=config.window),
        )
        assert coherences.n_failed == 0, [str(item.error) for item in coherences.failed_items]
        with rasterio_open(file_manager.get_product_path(coherences.products[0])) as src:
            assert src.bounds == bounds
            reference = src.read(1)
        np.testing.assert_array_equal(coherence, reference)

    @requires_cdse_credentials
    @requires_snap
    def test_gpt_stitches_multilooked_interferograms(
        self,
        file_manager: FileManager,
        downloaded_strip: BurstPairCollection,
    ) -> None:
        """Two neighbouring bursts of one pair, multilooked and stitched into one raster."""
        # Other looks than the products the tests above made of this pair, so
        # these get a product directory of their own beside the shared SLCs.
        file_manager = FileManager(file_manager.base_dir / "multilooked", file_manager.slc_dir)
        processor = BurstProcessor(
            file_manager,
            SNAPConfig(max_workers=1, max_ram_gb=8, threads_per_job=2),
            show_progress=False,
            continue_on_error=False,
        )
        config = InterferogramConfig(multilook=(4, 1))
        crs = pyproj.CRS("EPSG:32632")
        products = (
            processor.create_interferograms(downloaded_strip, crs=crs, config=config)
            .raise_on_failure()
            .products
        )
        assert len(products) == 2

        # The looks average the estimate of either operator alike, so the band
        # is still the coherence product made with the same looks.
        first = min(products, key=lambda product: product.burst_id)
        coherences = processor.create_coherences(
            downloaded_strip.filter(burst_id=first.burst_id),
            crs=crs,
            config=CoherenceConfig(window=config.window, multilook=config.multilook),
        ).raise_on_failure()
        with rasterio_open(file_manager.get_product_path(coherences.products[0])) as src:
            reference = src.read(1)
        with rasterio_open(file_manager.get_product_path(first)) as src:
            np.testing.assert_array_equal(src.read(3), reference)

        # Without ESD first, so that every pixel is its burst's own phase.
        (stitched,) = stitch_interferograms(products, file_manager, overwrite=True, esd=False)

        path = file_manager.get_product_path(stitched)
        with rasterio_open(path) as src:
            assert src.descriptions == ("phase", "coherence")
            assert src.res == (config.grid_spacing, config.grid_spacing)
            assert src.tags()["STITCHED_BURSTS"].count(",") == 1
            window_of = src.window
            phase, coherence = src.read()
        valid = np.isfinite(phase)
        assert np.abs(phase[valid]).max() <= np.float32(np.pi)
        assert coherence[valid].min() >= 0.0
        assert coherence[valid].max() <= 1.0

        # Every pixel is one burst's own sample, never a blend, and both
        # bursts supply some: the seam is a cut.
        taken = np.zeros(phase.shape, dtype=bool)
        for product in products:
            with rasterio_open(file_manager.get_product_path(product)) as src:
                real, imag, burst_coherence = src.read()
                window = window_of(*src.bounds)
                row, col = round(window.row_off), round(window.col_off)
            rows, cols = slice(row, row + real.shape[0]), slice(col, col + real.shape[1])
            own = np.zeros(phase.shape, dtype=bool)
            own[rows, cols] = burst_coherence == coherence[rows, cols]
            # More than the overlap, which either burst could have filled.
            assert own.sum() > 0.3 * valid.sum()
            # arctan2 rounds the last bit differently from one array to the next.
            np.testing.assert_allclose(
                phase[rows, cols][own[rows, cols]],
                np.arctan2(imag, real)[own[rows, cols]],
                atol=1e-6,
            )
            taken |= own
        assert taken[valid].all()

        _check_esd(products, file_manager, phase, taken)


def _check_esd(
    products: list[InterferogramProduct],
    file_manager: FileManager,
    phase: np.ndarray,
    taken: np.ndarray,
) -> None:
    """Stitch again with ESD: each burst's phase turns by 2 pi f_DC dt, f_DC from its tag."""
    models = []
    for product in products:
        with rasterio_open(file_manager.get_product_path(product)) as src:
            model = DopplerCentroid.from_tag(src.tags()["DOPPLER_CENTROID"])
            rows, cols = np.mgrid[0 : src.height : 50, 0 : src.width : 50]
            x, y = src.xy(rows.ravel(), cols.ravel())
        # The TOPS sweep runs through kilohertz along a burst.
        assert 3000 < np.ptp(model(np.asarray(x), np.asarray(y))) < 20000
        models.append(model)
    (stitched,) = stitch_interferograms(products, file_manager, overwrite=True)
    with rasterio_open(file_manager.get_product_path(stitched)) as src:
        tags = src.tags()
        corrected = src.read(1)
        rows, cols = np.nonzero(taken)
        x, y = src.xy(rows, cols)
    assert tags["ESD"] == "true"
    assert int(tags["ESD_BLOCKS_ACCEPTED"]) >= MIN_BLOCKS
    shift = float(tags["ESD_AZIMUTH_SHIFT"].removesuffix(" us")) * 1e-6
    turn = phase[rows, cols] - corrected[rows, cols]
    expected = 2 * np.pi * shift * np.array([m(np.asarray(x), np.asarray(y)) for m in models])
    # Which burst supplied a pixel is not recorded, so each must match one of them.
    misfit = np.abs(np.angle(np.exp(1j * (turn - expected))))
    assert misfit.min(axis=0).max() < 1e-3


# The MGRS cell over the Aletsch glacier below Konkordiaplatz, inside the
# footprint of BURST_ID.
COMPOSITE_CELL = "32TMS24"


class TestComposite:
    @requires_cdse_credentials
    @requires_snap
    def test_composes_one_cell_from_snap_products(
        self,
        file_manager: FileManager,
        downloaded_pair: BurstPairCollection,
    ) -> None:
        """Select a cell's bursts, process them in its zone, and compose it.

        The pair's two acquisitions keep it to two GPT runs, one of which the
        RTC test above may already have made, while still giving the composite
        more than one observation to weigh.
        """
        cell = MGRSGeoBox.from_mgrs(COMPOSITE_CELL)
        crs = cell.crs
        assert crs is not None
        bursts = downloaded_pair.unpair().intersecting(cell)
        assert len(bursts) == 2
        processor = BurstProcessor(
            file_manager,
            SNAPConfig(max_workers=1, max_ram_gb=6),
            show_progress=False,
            continue_on_error=False,
        )
        rtc = processor.create_backscatter(bursts, crs=crs).raise_on_failure().products

        weighter = ResolutionWeighter(file_manager)
        window = TimeRange(bursts.df.date.min(), bursts.df.date.max())
        composite = weighter.compose_rtc_lrw(rtc, cell, write_qa=True, time_range=window)
        by_pass = weighter.compose_rtc_by_pass(rtc, cell, time_range=window)

        assert composite.layers == {Layer.MEASUREMENT, Layer.QA_NUM, Layer.QA_CQM}
        assert file_manager.find(RTCLRWComposite, mgrs_code=COMPOSITE_CELL) == [composite]
        assert set(by_pass) == {"Ascending"}
        layers = {}
        for layer in composite.layers:
            with rasterio_open(file_manager.get_product_path(composite, layer)) as src:
                assert src.crs.to_epsg() == crs.epsg
                assert src.transform == cell.affine
                assert src.shape == tuple(cell.shape)
                layers[layer] = src.read(1)
        with rasterio_open(file_manager.get_product_path(by_pass["Ascending"])) as src:
            ascending = src.read(1)

        gamma0 = layers[Layer.MEASUREMENT]
        num = layers[Layer.QA_NUM]
        cqm = layers[Layer.QA_CQM]
        valid = num > 0
        # The cell lies inside the burst, so both dates reach nearly all of it.
        assert (num == 2).mean() > 0.9
        assert set(np.unique(num)) <= {0, 1, 2}
        assert np.isfinite(gamma0[valid]).all()
        assert (gamma0[valid] > 0).all()
        assert np.isnan(gamma0[~valid]).all()
        assert (cqm[valid] > 0).all()
        # One orbit sees both dates alike, so weighting them barely moves the
        # result from their plain mean.
        assert np.median(np.abs(gamma0[valid] / ascending[valid] - 1)) < 0.05


class TestVerticalDatumGrids:
    """Downloading a PROJ grid must make it usable without restarting Python.

    PROJ answers grid availability from a cache held by its context, and pyproj
    keeps one context per thread for the life of the process. Only a real PROJ
    install shows that, so the unit suite cannot: against stand-ins, a group
    rebuilt after a download simply reports whatever the stand-in was told to.
    """

    @staticmethod
    def test_downloaded_grid_is_usable_in_the_same_process(tmp_path: Path) -> None:
        # EGM96 reaches EPSG:4979 through a single operation needing a single
        # open-license grid, so nothing else can account for a success here.
        grid = Path(pyproj.datadir.get_user_data_dir(create=True)) / "us_nga_egm96_15.tif"
        stashed = tmp_path / grid.name
        if grid.exists():
            shutil.move(grid, stashed)

        try:
            assert not grid.exists()
            transformer = _get_transformer(
                pyproj.CRS("EPSG:4326+5773"),
                download_missing_grids=True,
            )
            assert grid.is_file()

            # Bernese Alps: EGM96 sits roughly 50 m above the ellipsoid there.
            _, _, ellipsoidal = transformer.transform(7.5, 46.5, 2000.0, errcheck=True)
            assert ellipsoidal == pytest.approx(2050.0, abs=2.0)
        finally:
            if stashed.exists():
                shutil.move(stashed, grid)


@pytest.fixture(scope="module")
def dem_sampling(tmp_path_factory: pytest.TempPathFactory) -> DEMProbe:
    """Measure the installed SNAP's external-DEM handling once for the class below."""
    return measure_dem_sampling(
        _resolve_gpt_path(None, _settings.snap),
        tmp_path_factory.mktemp("s1bursts-dem-probe"),
    )


@requires_snap
def test_the_orbit_module_version_is_readable() -> None:
    """The annotated-orbit warning reads this jar, so its path must match the installation."""
    gpt = _resolve_gpt_path(None, _settings.snap)

    assert _module_version(gpt, _EPHEMERIS_JAR) is not None


class TestExternalDEMSampling:
    """The two SNAP behaviours `prepare_dem_for_snap` exists to compensate for.

    Both are reported bugs, so both should be fixed one day — and from that
    release on the compensation is itself the error. Nothing else here would
    notice: the unit tests assert that the shift and the vertical conversion are
    applied, not that SNAP still needs them, and every graph the integration
    tests run reads the built-in Copernicus DEM rather than a file. These tests
    fail when SNAP changes, which is what they are for.

    See `tests/dem_probe.py` for how the two are measured.
    """

    @requires_snap
    def test_external_dem_offset_is_what_the_module_version_predicts(
        self,
        dem_sampling: DEMProbe,
    ) -> None:
        """The installed SNAP samples where `external_dem_needs_half_pixel_shift` says.

        The half-pixel offset is fixed in the ``snap-dem`` module from
        `EXTERNAL_DEM_FIXED_IN` on, and that module is updated separately from
        SNAP itself, so this is what notices an update that moves the boundary:
        a fix backported to the 13.x line, or one that turns out to start later.
        """
        gpt = _resolve_gpt_path(None, _settings.snap)
        module = snap_dem_module_version(gpt)
        needs_shift = external_dem_needs_half_pixel_shift(gpt.parent)
        offset = dem_sampling.raw
        # A rigid shift, not a resampling artefact that a tolerance could absorb.
        assert offset.scatter < 0.01
        expected = 0.5 if needs_shift else 0.0
        message = (
            f"snap-dem {module} samples an external DEM at "
            f"({offset.column:+.3f}, {offset.row:+.3f}) px, but the module version "
            f"(fixed from {EXTERNAL_DEM_FIXED_IN}) predicts {expected:+.1f}: "
            "EXTERNAL_DEM_FIXED_IN no longer matches SNAP"
        )
        assert offset.column == pytest.approx(expected, abs=0.01), message
        assert offset.row == pytest.approx(expected, abs=0.01), message

    @requires_snap
    def test_prepared_dem_is_sampled_where_its_georeferencing_says(
        self,
        dem_sampling: DEMProbe,
    ) -> None:
        """The compensation is exact: the same probe, on a prepared DEM, finds no offset."""
        offset = dem_sampling.prepared
        assert offset.scatter < 0.01
        assert offset.column == pytest.approx(0.0, abs=0.01)
        assert offset.row == pytest.approx(0.0, abs=0.01)

    @requires_snap
    def test_snap_converts_dem_heights_with_egm96(self, dem_sampling: DEMProbe) -> None:
        """The geoid SNAP applies is EGM96, whichever geoid the data is referenced to.

        That is why `prepare_dem_for_snap` converts heights itself and why
        `external_dem_apply_egm` defaults to False: SNAP's own conversion is
        right only for an EGM96 DEM, and the Copernicus DEM is EGM2008. The
        built-in Copernicus path is not probed, since that would need the tiles;
        it calls the same `EarthGravitationalModel96`.
        """
        transformer = _get_transformer(
            pyproj.CRS("EPSG:4326+5773"),
            download_missing_grids=True,
        )
        _, _, egm96 = transformer.transform(*PROBE_CENTRE, 0.0, errcheck=True)

        # EGM2008 sits about 1.2 m higher over the probe, so this tolerance —
        # wide enough for the difference between SNAP's bicubic EGM96 and PROJ's
        # own — still tells the two models apart.
        assert dem_sampling.undulation == pytest.approx(egm96, abs=0.3)
