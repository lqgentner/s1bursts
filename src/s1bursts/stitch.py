"""Stitch the per-burst interferograms of one orbit and pair into one raster.

The bursts are joined as a composite joins them: each burst loses the pixels
along its data edge that the coherence window or multilooking has darkened,
and each remaining pixel comes from the burst it lies deepest in, so the seam
lies on the midline of every overlap. Seams are never averaged, which would
mix the phase of two bursts.

By default the azimuth misregistration the bursts' geometric coregistration
leaves is estimated from their overlaps and removed from every burst before
the bursts are joined (Enhanced Spectral Diversity, see ``s1bursts.esd``), so
the phase does not step at the seams.
"""

from __future__ import annotations

from collections import defaultdict, deque
from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import combinations
import logging
import os
from pathlib import Path
import queue
import tempfile
import threading
from typing import TYPE_CHECKING, Any, Self
import zipfile

from freezebase.raster import rasterio_open, rewrite_tiff
import numpy as np
from rasterio.transform import Affine
from rasterio.windows import Window

from s1bursts import _mosaic
from s1bursts.baseline import perpendicular_baseline
from s1bursts.burst import Burst
from s1bursts.esd import (
    BLOCK_SIZE_M,
    LARGE_SHIFT_S,
    MIN_BLOCKS,
    MIN_COHERENCE,
    MIN_DOPPLER_DIFFERENCE_HZ,
    DopplerCentroid,
    _EsdBlock,
    _estimate_shift,
    _min_block_pixels,
)
from s1bursts.product import InterferogramProduct, StitchedInterferogram
from s1bursts.product_tags import UNKNOWN, stitched_interferogram_metadata
from s1bursts.resolution_weighter import _agreed_tags, _check_product_type
from s1bursts.settings_check import _check_stitched

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
    from types import TracebackType

    from numpy.typing import NDArray
    from rasterio.crs import CRS
    from rasterio.io import DatasetReader
    from upath import UPath

    from s1bursts.filemanager import FileManager

logger = logging.getLogger(__name__)

# Bands of a per-burst interferogram product, 1-based.
_REAL, _IMAG, _COHERENCE = 1, 2, 3

_DEFAULT_PROFILE: dict[str, object] = {
    "driver": "COG",
    "dtype": "float32",
    "nodata": float("nan"),
    "compress": "zstd",
    "predictor": 3,
    "blocksize": 512,
    # A wrapped angle cannot be averaged, and GDAL would default to cubic.
    "overview_resampling": "nearest",
    # An orbit's stitched extent can exceed 4 GB uncompressed. GDAL's default,
    # IF_NEEDED, cannot predict a compressed size and writes a classic TIFF,
    # which fails at 4 GB.
    "BIGTIFF": "IF_SAFER",
    # Tiles are compressed in parallel; the bytes written are the same.
    "NUM_THREADS": "ALL_CPUS",
}


def stitch_interferograms(
    products: Iterable[InterferogramProduct],
    manager: FileManager,
    *,
    burst_edge_trim: bool = True,
    esd: bool = True,
    overwrite: bool = False,
    profile: Mapping[str, object] | None = None,
) -> list[StitchedInterferogram]:
    """Stitch per-burst interferograms into one raster per orbit, polarization and pair.

    Each raster covers the bursts given for it, on their shared grid, and is
    written to the file manager's ``comp_dir``. It holds the wrapped phase in
    radians, the angle of the stitched complex interferogram, and the
    coherence. Its name states the orbit and pair but not the bursts, so one
    directory holds one extent per orbit and pair.

    With ``esd``, the azimuth misregistration of the pair is estimated from
    the phase of the burst overlaps and removed from every burst before they
    are joined, with Enhanced Spectral Diversity ([1], [2]). A raster whose
    overlaps hold fewer than three coherent, phase-consistent 2.5 km blocks
    is stitched without the correction, and its ``ESD_AZIMUTH_SHIFT`` tag
    reads ``N/A``.

    Parameters
    ----------
    products
        Per-burst interferogram products, of any number of orbits,
        polarizations and pairs.
    manager
        File manager that locates the products and the stitched rasters.
    burst_edge_trim
        Drop the pixels along each burst's data edge that the coherence window
        or multilooking has darkened. ``False`` keeps every pixel.
    esd
        Estimate and remove the azimuth misregistration (Enhanced Spectral
        Diversity). Needs the ``DOPPLER_CENTROID`` tag every per-burst
        interferogram records.
    overwrite
        Stitch again what already exists. By default an existing raster is
        kept if it was stitched from the same bursts with the same trim and
        ESD setting.
    profile
        Overrides of the output profile, a zstd-compressed float32 COG.

    Returns
    -------
    list of StitchedInterferogram
        One product per orbit, polarization and pair, ordered by orbit and
        date, including those kept as existing.

    Raises
    ------
    TypeError
        If a product is not an ``InterferogramProduct``.
    BurstMapUnavailableError
        If a product does not record its pass direction and the burst-ID map
        that would give it cannot be loaded.
    InconsistentInputsError
        If the products of one raster differ in CRS, pixel size or grid, or
        in the processing settings, DEM or SNAP version they record.
    ProductSettingsMismatchError
        If ``overwrite`` is false and an existing raster was stitched from
        other bursts, with another trim or ESD setting, or does not record
        one of them. Nothing is written then.
    ValueError
        If ``overwrite`` is false and the trim of an existing raster cannot be
        derived from the settings it records, or if ``esd`` is true and a
        per-burst product to stitch records no Doppler centroid. Nothing is
        written then.
    OSError
        If a per-burst product is missing or cannot be read.

    References
    ----------
    .. [1] Prats-Iraola, P., Scheiber, R., Marotti, L., Wollstadt, S., &
       Reigber, A. (2012). TOPS Interferometry With TerraSAR-X. IEEE
       Transactions on Geoscience and Remote Sensing, 50(8), 3179-3188.
       https://doi.org/10.1109/TGRS.2011.2178247
    .. [2] Yague-Martinez, N., Prats-Iraola, P., Rodriguez Gonzalez, F.,
       Brcic, R., Shau, R., Geudtner, D., Eineder, M., & Bamler, R. (2016).
       Interferometric Processing of Sentinel-1 TOPS Data. IEEE Transactions
       on Geoscience and Remote Sensing, 54(4), 2220-2234.
       https://doi.org/10.1109/TGRS.2015.2497902
    """
    products = list(products)
    _check_product_type(products, InterferogramProduct, "products")
    groups: defaultdict[StitchedInterferogram, dict[InterferogramProduct, None]] = defaultdict(
        dict
    )
    for product in sorted(products, key=lambda p: (p.burst_id, p.sub_swath)):
        # A dict, so that a product given twice is stitched once.
        groups[StitchedInterferogram.from_interferogram(product)][product] = None
    ordered = sorted(
        groups,
        key=lambda s: (s.rel_orbit_number, s.date_primary, s.date_secondary, s.polarization),
    )
    # Every existing raster is checked before the first is written.
    pending = []
    for stitched in ordered:
        path = manager.get_product_path(stitched)
        if not overwrite and path.exists():
            _check_stitched(path, list(groups[stitched]), burst_edge_trim=burst_edge_trim, esd=esd)
            logger.debug("stitched interferogram already exists: '%s'", path.name)
        else:
            pending.append(stitched)
    # Read before the first write, so that a product without one stops nothing half-done.
    # A single burst has no seam, so it needs no model: an empty list still records ESD.
    models = {
        stitched: (
            _doppler_centroids(groups[stitched], manager) if len(groups[stitched]) > 1 else []
        )
        if esd
        else None
        for stitched in pending
    }
    out_profile = {**_DEFAULT_PROFILE, **(profile or {})}
    for stitched in pending:
        _stitch_one(
            stitched,
            list(groups[stitched]),
            manager,
            burst_edge_trim=burst_edge_trim,
            models=models[stitched],
            profile=out_profile,
        )
    return ordered


def _doppler_centroids(
    members: Iterable[InterferogramProduct], manager: FileManager
) -> list[DopplerCentroid]:
    """Read the Doppler centroid model each per-burst interferogram records."""
    models = []
    for product in members:
        path = manager.get_product_path(product)
        with rasterio_open(path) as src:
            text = src.tags().get("DOPPLER_CENTROID")
        if text is None or text == UNKNOWN:
            msg = (
                f"'{path.name}' records no Doppler centroid, which ESD needs; make it "
                "again with create_interferograms(..., overwrite=True), or pass esd=False"
            )
            raise ValueError(msg)
        models.append(DopplerCentroid.from_tag(text))
    return models


def _stitch_one(
    stitched: StitchedInterferogram,
    members: Sequence[InterferogramProduct],
    manager: FileManager,
    *,
    burst_edge_trim: bool,
    models: Sequence[DopplerCentroid] | None,
    profile: Mapping[str, object],
) -> None:
    paths = [manager.get_product_path(p) for p in members]
    crs, res, tags = _shared_grid(paths)
    bounds = _union_bounds(paths)
    west, south, east, north = bounds
    height, width = round((north - south) / res), round((east - west) / res)
    trim_px = (
        _mosaic.auto_edge_trim_px(tags, coherence=True, grid_spacing=res) if burst_edge_trim else 0
    )
    baseline = _perpendicular_baseline(members, manager)
    dst = manager.get_product_path(stitched)
    dst.parent.mkdir(parents=True, exist_ok=True)
    workers = _workers()
    with (
        tempfile.TemporaryDirectory(prefix="s1bursts-stitch-") as tmp,
        _SourcePool(paths, workers) as pool,
    ):

        def place(sources: _Sources, k: int) -> _Footprint:
            return _footprint(sources[k], paths[k].name, crs, res, bounds)

        footprints = list(pool.map(place, range(len(paths)), ahead=len(paths)))
        staging = Path(tmp) / "stitched.tif"
        gtiff = {
            "driver": "GTiff",
            "dtype": "float32",
            "count": 2,
            "height": height,
            "width": width,
            "crs": crs,
            "transform": Affine(res, 0.0, west, 0.0, -res, north),
            "nodata": float("nan"),
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "compress": "zstd",
            "BIGTIFF": "IF_SAFER",
            "NUM_THREADS": "ALL_CPUS",
        }
        # The depth is exact, since every burst is read whole, so the cap is never reached.
        cap = max(height, width) + 1
        grid = _Grid(west, north, res)
        estimate = None
        correction = None
        if models is not None:
            # The darkened edge would bias the overlaps whether or not the output keeps it.
            esd_trim = _mosaic.auto_edge_trim_px(tags, coherence=True, grid_spacing=res)
            blocks = _esd_blocks(pool, footprints, models, grid, esd_trim, cap)
            estimate = _estimate_shift(blocks)
            if estimate.shift is not None:
                correction = _Correction(models, estimate.shift, grid)
                if abs(estimate.shift) > LARGE_SHIFT_S:
                    logger.warning(
                        "%s: an azimuth shift of %.1f us, beyond the %.0f us precise orbits "
                        "leave; the orbits of the pair may be wrong, and a shift past about "
                        "100 us is ambiguous.",
                        dst.name,
                        estimate.shift * 1e6,
                        LARGE_SHIFT_S * 1e6,
                    )
            # A single burst has no seam to correct.
            elif len(members) > 1:
                logger.warning(
                    "%s: %d of %d overlap blocks pass the ESD gate, fewer than %d; "
                    "stitched without the azimuth correction.",
                    dst.name,
                    estimate.accepted,
                    estimate.blocks,
                    MIN_BLOCKS,
                )
        metadata = stitched_interferogram_metadata(
            stitched,
            bursts=members,
            burst_edge_trim_px=trim_px,
            source_tags=tags,
            perpendicular_baseline_m=baseline,
            esd=estimate,
        )
        windows = [
            Window(col, row, min(_BLOCK, width - col), min(_BLOCK, height - row))
            for row in range(0, height, _BLOCK)
            for col in range(0, width, _BLOCK)
        ]

        def stitch_block(
            sources: _Sources, block: Window
        ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
            return _stitch_block(
                stitched, members, sources, footprints, block, trim_px, cap, correction
            )

        # Blocks are mosaicked in parallel and written in order, by this thread alone.
        with rasterio_open(staging, "w", **gtiff) as dst_ds:
            mosaicked = pool.map(stitch_block, windows, ahead=2 * workers)
            for block, (phase, coherence) in zip(windows, mosaicked, strict=True):
                dst_ds.write(phase, 1, window=block)
                dst_ds.write(coherence, 2, window=block)
        rewrite_tiff(
            staging,
            dst,
            dict(profile),
            band_names=metadata.band_names,
            tags=metadata.tags,
            band_tags=metadata.band_tags,
            units=metadata.units,
            move=True,
        )


# More threads would mostly wait: the writing thread and GDAL's compression
# threads limit the gain first.
_MAX_WORKERS = 8

# Handles all threads together keep open, well below macOS's default limit of
# 256 open files. Reopening a burst takes about 15 ms, and the cap is wide of
# the bursts one row of blocks crosses, so a thread seldom reopens one.
_OPEN_HANDLES = 128


def _workers() -> int:
    """Return the threads a stitch reads and mosaics with: one per usable CPU, at most 8."""
    # os.cpu_count counts CPUs the process may not run on.
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return max(1, min(_MAX_WORKERS, cpus or 1))


class _Sources:
    """One thread's handles on the bursts' rasters, opened on use and all closed past a cap."""

    def __init__(self, paths: Sequence[Path | UPath], cap: int) -> None:
        self._paths = paths
        self._cap = cap
        self._stack = ExitStack()
        self._open: dict[int, DatasetReader] = {}

    def __getitem__(self, k: int) -> DatasetReader:
        if k not in self._open:
            if len(self._open) >= self._cap:
                # Each handle holds a rasterio environment nested in the one
                # before, so they can only be closed newest first.
                self.close()
            self._open[k] = self._stack.enter_context(rasterio_open(self._paths[k]))
        return self._open[k]

    def close(self) -> None:
        """Close every handle, newest first."""
        self._stack.close()
        self._open.clear()


type _Task = tuple[Future[Any], Callable[[_Sources, Any], Any], Any]


class _SourcePool:
    """Worker threads that each open, use and close their own handles on the bursts.

    A GDAL dataset must not be read from two threads at once, and freezebase
    opens each in a rasterio environment of the opening thread, which only that
    thread can close.
    """

    def __init__(self, paths: Sequence[Path | UPath], workers: int) -> None:
        self._paths = paths
        self._cap = max(1, _OPEN_HANDLES // workers)
        self._tasks: queue.SimpleQueue[_Task | None] = queue.SimpleQueue()
        self._threads: list[threading.Thread] = []
        try:
            for _ in range(workers):
                thread = threading.Thread(target=self._work, daemon=True)
                thread.start()
                self._threads.append(thread)
        except BaseException:
            self._stop()
            raise

    def _work(self) -> None:
        sources = _Sources(self._paths, self._cap)
        try:
            while (task := self._tasks.get()) is not None:
                future, fn, item = task
                try:
                    future.set_result(fn(sources, item))
                except BaseException as err:  # noqa: BLE001 - handed to the caller
                    future.set_exception(err)
        finally:
            sources.close()

    def map[T, R](
        self, fn: Callable[[_Sources, T], R], items: Iterable[T], *, ahead: int
    ) -> Iterator[R]:
        """Yield ``fn(sources, item)`` for each item in order, at most ``ahead`` in flight."""
        pending: deque[Future[R]] = deque()
        for item in items:
            future: Future[R] = Future()
            self._tasks.put((future, fn, item))
            pending.append(future)
            if len(pending) >= ahead:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()

    def _stop(self) -> None:
        """Cancel the tasks no thread has started, then end every thread."""
        # After an error, the queue may still hold a whole stage's reads.
        while True:
            try:
                task = self._tasks.get_nowait()
            except queue.Empty:
                break
            if task is not None:
                task[0].cancel()
        for _ in self._threads:
            self._tasks.put(None)
        for thread in self._threads:
            thread.join()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._stop()


# Rows and columns of the stitched raster mosaicked at a time, which bounds
# the memory a stitch takes however many bursts it joins, to about 100 MB per
# thread where six bursts meet. GDAL's block cache
# (GDAL_CACHEMAX, 5 % of RAM by default) then holds the largest share.
_BLOCK = 1024


@dataclass(frozen=True)
class _Footprint:
    """Where one burst's raster lies on the stitched grid, and where its data ends."""

    window: Window
    extents: _mosaic.EdgeExtents


def _footprint(
    src: DatasetReader, name: str, crs: CRS, res: float, bounds: _mosaic.Bounds
) -> _Footprint:
    """Place one burst on the stitched grid and find the edges of its coherence band."""
    union = _mosaic.grid_window(src, name, crs, res, bounds)
    window = Window(-union.col_off, -union.row_off, src.width, src.height)
    finite = np.isfinite(src.read(_COHERENCE))
    return _Footprint(window, _mosaic.EdgeExtents.of(finite))


def _stitch_block(
    stitched: StitchedInterferogram,
    members: Sequence[InterferogramProduct],
    sources: _Sources,
    footprints: Sequence[_Footprint],
    block: Window,
    trim_px: int,
    cap: int,
    correction: _Correction | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Mosaic one block: its wrapped phase and coherence, each burst ESD-corrected if asked."""
    shape = (int(block.height), int(block.width))
    # The midline index comes from the coherence band, whose footprint the
    # complex pair shares; the same index then selects every band.
    present: list[tuple[int, Window, Window]] = []
    trimmed = []
    for i, footprint in enumerate(footprints):
        overlap = _intersection(block, footprint.window)
        if overlap is None:
            continue
        in_block, in_source = overlap
        data = np.full(shape, np.nan, dtype=np.float32)
        depth = np.zeros(shape, dtype=np.int32)
        values = sources[i].read(_COHERENCE, window=in_source).astype(np.float32)
        local = footprint.extents.depth(*in_source.toslices(), cap)
        values[local <= trim_px] = np.nan
        data[in_block.toslices()] = values
        depth[in_block.toslices()] = local
        # `_mosaic` types its products as the composable ones, but only carries
        # them along; an interferogram is grouped by its primary date like coherence.
        # pyrefly: ignore[bad-argument-type]
        trimmed.append(_mosaic.TrimmedBurst(members[i], data, depth, cap))
        present.append((i, in_block, in_source))
    if not trimmed:
        empty = np.full(shape, np.nan, dtype=np.float32)
        return empty, empty
    key = (stitched.rel_orbit_number, stitched.date_primary)
    label = f"orbit {stitched.rel_orbit_number} {stitched.date_primary:%Y-%m-%d}"
    mosaic = _mosaic.mosaic_at_midline(trimmed, key, label)

    phase = np.full(shape, np.nan, dtype=np.float32)
    for position, (i, in_block, in_source) in enumerate(present):
        chosen = mosaic.index[in_block.toslices()] == position
        if not chosen.any():
            continue
        real = sources[i].read(_REAL, window=in_source)[chosen]
        imag = sources[i].read(_IMAG, window=in_source)[chosen]
        angle = np.arctan2(imag, real).astype(np.float64)
        if correction is not None:
            rows, cols = np.nonzero(chosen)
            x, y = correction.grid.centres(
                block.row_off + in_block.row_off + rows, block.col_off + in_block.col_off + cols
            )
            angle -= 2 * np.pi * correction.models[i](x, y) * correction.shift
            angle = np.angle(np.exp(1j * angle))
        phase[in_block.toslices()][chosen] = angle
    phase[mosaic.index < 0] = np.nan
    return phase, mosaic.data


@dataclass(frozen=True)
class _Grid:
    """Origin and pixel size of the stitched grid."""

    west: float
    north: float
    res: float

    def centres(
        self, rows: NDArray[np.integer[Any]], cols: NDArray[np.integer[Any]]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Map coordinates of the centres of stitched pixels."""
        x = self.west + self.res * (cols.astype(np.float64) + 0.5)
        y = self.north - self.res * (rows.astype(np.float64) + 0.5)
        return x, y


@dataclass(frozen=True)
class _Correction:
    """The azimuth shift ESD removes, and the Doppler centroids that turn it into phase."""

    models: Sequence[DopplerCentroid]
    shift: float
    grid: _Grid


def _esd_blocks(
    pool: _SourcePool,
    footprints: Sequence[_Footprint],
    models: Sequence[DopplerCentroid],
    grid: _Grid,
    trim_px: int,
    cap: int,
) -> list[_EsdBlock]:
    """Cut every overlap of two bursts into square blocks of the stitched grid."""
    side = max(1, round(BLOCK_SIZE_M / grid.res))
    min_pixels = _min_block_pixels(grid.res)
    tiles = []
    for i, j in combinations(range(len(footprints)), 2):
        overlap = _intersection(footprints[i].window, footprints[j].window)
        if overlap is None:
            continue
        # The first window of the pair, in stitched pixels.
        area = footprints[i].window
        row0 = int(area.row_off + overlap[0].row_off)
        col0 = int(area.col_off + overlap[0].col_off)
        row1, col1 = row0 + int(overlap[0].height), col0 + int(overlap[0].width)
        for row in range(row0 - row0 % side, row1, side):
            for col in range(col0 - col0 % side, col1, side):
                top, left = max(row, row0), max(col, col0)
                tile = Window(left, top, min(col + side, col1) - left, min(row + side, row1) - top)
                tiles.append(((i, j), tile))

    def sum_tile(sources: _Sources, seam_tile: tuple[tuple[int, int], Window]) -> _EsdBlock | None:
        seam, tile = seam_tile
        return _esd_block(sources, footprints, models, grid, seam, tile, trim_px, cap, min_pixels)

    return [
        block for block in pool.map(sum_tile, tiles, ahead=len(tiles) + 1) if block is not None
    ]


def _esd_block(
    sources: _Sources,
    footprints: Sequence[_Footprint],
    models: Sequence[DopplerCentroid],
    grid: _Grid,
    seam: tuple[int, int],
    tile: Window,
    trim_px: int,
    cap: int,
    min_pixels: int,
) -> _EsdBlock | None:
    """Sum one block of an overlap, None if it has too few coherent pixels or too little lever."""
    windows = []
    for k in seam:
        overlap = _intersection(tile, footprints[k].window)
        if overlap is None:
            return None
        windows.append(overlap[1])
    coherence = [sources[k].read(_COHERENCE, window=w) for k, w in zip(seam, windows, strict=True)]
    usable = np.ones(coherence[0].shape, dtype=bool)
    for k, w, values in zip(seam, windows, coherence, strict=True):
        with np.errstate(invalid="ignore"):
            usable &= values > MIN_COHERENCE
        usable &= footprints[k].extents.depth(*w.toslices(), cap) > trim_px
    if usable.sum() < min_pixels:
        return None
    rows, cols = np.nonzero(usable)
    x, y = grid.centres(tile.row_off + rows, tile.col_off + cols)
    first, second = (models[k](x, y) for k in seam)
    difference = float(np.mean(first - second))
    if abs(difference) < MIN_DOPPLER_DIFFERENCE_HZ:
        return None
    pair = [
        sources[k].read(_REAL, window=w)[usable].astype(np.float64)
        + 1j * sources[k].read(_IMAG, window=w)[usable].astype(np.float64)
        for k, w in zip(seam, windows, strict=True)
    ]
    product = pair[0] * np.conj(pair[1])
    magnitude = np.abs(product)
    # A pixel without magnitude has no phase to vote with.
    kept = np.isfinite(product) & (magnitude > 0)
    if kept.sum() < min_pixels:
        return None
    phasors = product[kept] / magnitude[kept]
    weakest = np.minimum(coherence[0][usable], coherence[1][usable])[kept].astype(np.float64)
    return _EsdBlock(
        seam=seam,
        phase_sum=complex((weakest * phasors).sum()),
        consistency=float(abs(phasors.mean())),
        doppler_difference=difference,
        weight=float((weakest**2).sum()) * difference**2,
    )


def _intersection(block: Window, footprint: Window) -> tuple[Window, Window] | None:
    """Return the overlap of a block and a burst, in the block's pixels and the burst's."""
    row0 = max(block.row_off, footprint.row_off)
    col0 = max(block.col_off, footprint.col_off)
    row1 = min(block.row_off + block.height, footprint.row_off + footprint.height)
    col1 = min(block.col_off + block.width, footprint.col_off + footprint.width)
    if row1 <= row0 or col1 <= col0:
        return None
    height, width = row1 - row0, col1 - col0
    in_block = Window(col0 - block.col_off, row0 - block.row_off, width, height)
    in_source = Window(col0 - footprint.col_off, row0 - footprint.row_off, width, height)
    return in_block, in_source


def _shared_grid(paths: Sequence[Path | UPath]) -> tuple[CRS, float, dict[str, str]]:
    """CRS and pixel size of the first burst, and the tags all agree on, as ``_agreed_tags``.

    Each burst is checked against that grid when it is placed on it.
    """
    with rasterio_open(paths[0]) as src:
        crs, res = src.crs, float(src.res[0])
    every_tags = []
    for path in paths:
        with rasterio_open(path) as src:
            every_tags.append(dict(src.tags()))
    return crs, res, _agreed_tags(every_tags)


def _union_bounds(paths: Sequence[Path | UPath]) -> _mosaic.Bounds:
    """West, south, east and north of the union of the bursts' rasters."""
    boxes = []
    for path in paths:
        with rasterio_open(path) as src:
            boxes.append(tuple(src.bounds))
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _perpendicular_baseline(
    members: Sequence[InterferogramProduct], manager: FileManager
) -> float | None:
    """Mean perpendicular baseline of the bursts in metres, None unless every SLC gives one."""
    baselines = []
    for p in members:
        primary, secondary = (
            manager.get_slc_path(
                Burst(
                    burst_id=p.burst_id,
                    sub_swath=p.sub_swath,
                    polarization=p.polarization,
                    date=date,
                    _rel_orbit_number=p.rel_orbit_number,
                    _pass_direction=p.pass_direction,
                )
            )
            for date in (p.date_primary, p.date_secondary)
        )
        if not (primary.exists() and secondary.exists()):
            logger.warning(
                "No SLCs of burst %s_%s at hand: the perpendicular baseline is unknown.",
                p.burst_id,
                p.sub_swath,
            )
            return None
        # The baseline is an optional tag, so an unreadable annotation only drops it.
        try:
            baselines.append(perpendicular_baseline(primary, secondary))
        except (ValueError, OSError, zipfile.BadZipFile) as err:
            logger.warning(
                "No perpendicular baseline for burst %s_%s (%s): it is recorded as unknown.",
                p.burst_id,
                p.sub_swath,
                err,
            )
            return None
    return float(np.mean(baselines))


__all__ = ["StitchedInterferogram", "stitch_interferograms"]
