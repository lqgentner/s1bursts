"""Stitch the per-burst interferograms of one orbit and pair into one raster.

The bursts are joined as a composite joins them: each burst loses the pixels
along its data edge that the coherence window or multilooking has darkened,
and each remaining pixel comes from the burst it lies deepest in, so the seam
lies on the midline of every overlap. Seams are never averaged, which would
mix the phase of two bursts.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
import logging
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING
import zipfile

from freezebase.raster import rasterio_open, rewrite_tiff
import numpy as np
from rasterio.transform import Affine
from rasterio.windows import Window

from s1bursts import _mosaic
from s1bursts.baseline import perpendicular_baseline
from s1bursts.burst import Burst
from s1bursts.product import InterferogramProduct, StitchedInterferogram
from s1bursts.product_tags import stitched_interferogram_metadata
from s1bursts.resolution_weighter import _agreed_tags, _check_product_type
from s1bursts.settings_check import _check_stitched

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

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
}


def stitch_interferograms(
    products: Iterable[InterferogramProduct],
    manager: FileManager,
    *,
    burst_edge_trim: bool = True,
    overwrite: bool = False,
    profile: Mapping[str, object] | None = None,
) -> list[StitchedInterferogram]:
    """Stitch per-burst interferograms into one raster per orbit, polarization and pair.

    Each raster covers the bursts given for it, on their shared grid, and is
    written to the file manager's ``comp_dir``. It holds the wrapped phase in
    radians, the angle of the stitched complex interferogram, and the
    coherence. Its name states the orbit and pair but not the bursts, so one
    directory holds one extent per orbit and pair.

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
    overwrite
        Stitch again what already exists. By default an existing raster is
        kept if it was stitched from the same bursts with the same trim.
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
        other bursts or with another trim, or records neither. Nothing is
        written then.
    ValueError
        If ``overwrite`` is false and the trim of an existing raster cannot be
        derived from the settings it records.
    OSError
        If a per-burst product is missing or cannot be read.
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
            _check_stitched(path, list(groups[stitched]), burst_edge_trim=burst_edge_trim)
            logger.debug("stitched interferogram already exists: '%s'", path.name)
        else:
            pending.append(stitched)
    out_profile = {**_DEFAULT_PROFILE, **(profile or {})}
    for stitched in pending:
        _stitch_one(
            stitched,
            list(groups[stitched]),
            manager,
            burst_edge_trim=burst_edge_trim,
            profile=out_profile,
        )
    return ordered


def _stitch_one(
    stitched: StitchedInterferogram,
    members: Sequence[InterferogramProduct],
    manager: FileManager,
    *,
    burst_edge_trim: bool,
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
    metadata = stitched_interferogram_metadata(
        stitched,
        bursts=members,
        burst_edge_trim_px=trim_px,
        source_tags=tags,
        perpendicular_baseline_m=_perpendicular_baseline(members, manager),
    )
    dst = manager.get_product_path(stitched)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="s1bursts-stitch-") as tmp, ExitStack() as stack:
        sources = [stack.enter_context(rasterio_open(path)) for path in paths]
        footprints = [
            _footprint(src, path.name, crs, res, bounds)
            for src, path in zip(sources, paths, strict=True)
        ]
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
        }
        # The depth is exact, since every burst is read whole, so the cap is never reached.
        cap = max(height, width) + 1
        with rasterio_open(staging, "w", **gtiff) as dst_ds:
            for row in range(0, height, _BLOCK):
                for col in range(0, width, _BLOCK):
                    block = Window(col, row, min(_BLOCK, width - col), min(_BLOCK, height - row))
                    phase, coherence = _stitch_block(
                        stitched, members, sources, footprints, block, trim_px, cap
                    )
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


# Rows and columns of the stitched raster mosaicked at a time, which bounds
# the memory a stitch takes however many bursts it joins. GDAL's block cache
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
    sources: Sequence[DatasetReader],
    footprints: Sequence[_Footprint],
    block: Window,
    trim_px: int,
    cap: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Mosaic one block: its wrapped phase and coherence."""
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

    real = np.full(shape, np.nan, dtype=np.float32)
    imag = np.full(shape, np.nan, dtype=np.float32)
    for position, (i, in_block, in_source) in enumerate(present):
        chosen = mosaic.index[in_block.toslices()] == position
        if not chosen.any():
            continue
        for band, out in ((_REAL, real), (_IMAG, imag)):
            out[in_block.toslices()][chosen] = sources[i].read(band, window=in_source)[chosen]
    phase = np.arctan2(imag, real).astype(np.float32)
    phase[mosaic.index < 0] = np.nan
    return phase, mosaic.data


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
