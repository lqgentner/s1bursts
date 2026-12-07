"""Stitch the per-burst interferograms of one orbit and pair into one raster.

The bursts are joined as a composite joins them: each burst loses the pixels
along its data edge that the coherence window or multilooking has darkened,
and each remaining pixel comes from the burst it lies deepest in, so the seam
lies on the midline of every overlap. Seams are never averaged, which would
mix the phase of two bursts.
"""

from __future__ import annotations

from collections import defaultdict
import logging
import math
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING

from freezebase.raster import rasterio_open, rewrite_tiff
import numpy as np
from rasterio.transform import Affine
from rasterio.windows import from_bounds

from s1bursts import _mosaic
from s1bursts.baseline import perpendicular_baseline
from s1bursts.burst import Burst
from s1bursts.errors import InconsistentInputsError
from s1bursts.product import StitchedInterferogram
from s1bursts.product_tags import stitched_interferogram_metadata
from s1bursts.resolution_weighter import _agreed_tags
from s1bursts.settings_check import _check_stitched

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from numpy.typing import NDArray
    from rasterio.crs import CRS
    from upath import UPath

    from s1bursts.filemanager import FileManager
    from s1bursts.product import InterferogramProduct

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
    InconsistentInputsError
        If the products of one raster differ in CRS, pixel size or grid, or
        in the processing settings, DEM or SNAP version they record.
    ProductSettingsMismatchError
        If ``overwrite`` is false and an existing raster was stitched from
        other bursts or with another trim, or records neither. Nothing is
        written then.
    """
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
    margin = math.ceil(_mosaic.EDGE_SEARCH_MARGIN_M / res)
    trim_px = (
        _mosaic.auto_edge_trim_px(tags, coherence=True, grid_spacing=res) if burst_edge_trim else 0
    )
    key = (stitched.rel_orbit_number, stitched.date_primary)
    label = f"orbit {stitched.rel_orbit_number} {stitched.date_primary:%Y-%m-%d}"

    # The midline index comes from the coherence band, whose footprint the
    # complex pair shares; the same index then selects every band.
    trimmed = [
        # `_mosaic` types its products as the composable ones, but only carries
        # them along; an interferogram is grouped by its primary date like coherence.
        # pyrefly: ignore[bad-argument-type]
        _mosaic.trim(p, _read(path, bounds, _COHERENCE, margin, res), margin, trim_px)
        for p, path in zip(members, paths, strict=True)
    ]
    mosaic = _mosaic.mosaic_at_midline(trimmed, key, label)
    coherence = mosaic.data
    index = mosaic.index
    del trimmed

    real = _select(paths, bounds, _REAL, res, index)
    imag = _select(paths, bounds, _IMAG, res, index)
    phase = np.arctan2(imag, real).astype(np.float32)
    phase[index < 0] = np.nan
    del real, imag

    west, _, _, north = bounds
    metadata = stitched_interferogram_metadata(
        stitched,
        bursts=members,
        burst_edge_trim_px=trim_px,
        source_tags=tags,
        perpendicular_baseline_m=_perpendicular_baseline(members, manager),
    )
    dst = manager.get_product_path(stitched)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="s1bursts-stitch-") as tmp:
        staging = Path(tmp) / "stitched.tif"
        height, width = phase.shape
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
            "compress": "zstd",
        }
        with rasterio_open(staging, "w", **gtiff) as ds:
            ds.write(phase, 1)
            ds.write(coherence, 2)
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


def _shared_grid(paths: Sequence[Path | UPath]) -> tuple[CRS, float, dict[str, str]]:
    """CRS and pixel size of the bursts, and the tags they agree on, as ``_agreed_tags``."""
    with rasterio_open(paths[0]) as src:
        crs, ref, (res, res_y) = src.crs, src.transform, src.res
        every_tags = [dict(src.tags())]
    if res != res_y:
        msg = f"'{paths[0].name}' has non-square pixels {(res, res_y)}."
        raise InconsistentInputsError(msg)
    for path in paths[1:]:
        with rasterio_open(path) as src:
            if src.crs != crs or src.res != (res, res_y):
                msg = f"'{path.name}' is not on the grid of the other bursts ({crs}, {res} m)."
                raise InconsistentInputsError(msg)
            if not _aligned(src.transform, ref, res):
                msg = f"'{path.name}' is offset from the other bursts by a fraction of a pixel."
                raise InconsistentInputsError(msg)
            every_tags.append(dict(src.tags()))
    return crs, float(res), _agreed_tags(every_tags)


# Largest offset, in pixels, still read as grid-aligned.
_ALIGNMENT_TOLERANCE = 1e-6


def _aligned(a: Affine, b: Affine, res: float) -> bool:
    dx = (a.c - b.c) / res
    dy = (a.f - b.f) / res
    return (
        abs(dx - round(dx)) < _ALIGNMENT_TOLERANCE and abs(dy - round(dy)) < _ALIGNMENT_TOLERANCE
    )


def _union_bounds(paths: Sequence[Path | UPath]) -> tuple[float, float, float, float]:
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


def _read(
    path: Path | UPath,
    bounds: tuple[float, float, float, float],
    band: int,
    margin: int,
    res: float,
) -> NDArray[np.float32]:
    """Read one band on the union grid, widened by ``margin`` pixels, NaN outside."""
    west, south, east, north = bounds
    pad = margin * res
    with rasterio_open(path) as src:
        win = from_bounds(west - pad, south - pad, east + pad, north + pad, src.transform)
        win = win.round_lengths().round_offsets()
        data = src.read(band, window=win, boundless=True, fill_value=np.nan)
    return data.astype(np.float32)


def _select(
    paths: Sequence[Path | UPath],
    bounds: tuple[float, float, float, float],
    band: int,
    res: float,
    index: NDArray[np.intp],
) -> NDArray[np.float32]:
    """Take each pixel of ``band`` from the burst ``index`` names; NaN where none."""
    out = np.full(index.shape, np.nan, dtype=np.float32)
    for i, path in enumerate(paths):
        sel = index == i
        if sel.any():
            out[sel] = _read(path, bounds, band, 0, res)[sel]
    return out


def _perpendicular_baseline(
    members: Sequence[InterferogramProduct], manager: FileManager
) -> float | None:
    """Mean perpendicular baseline of the bursts in metres, None unless every SLC is at hand."""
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
                "No SLCs of burst %s_%s at hand: the perpendicular baseline is left out.",
                p.burst_id,
                p.sub_swath,
            )
            return None
        baselines.append(perpendicular_baseline(primary, secondary))
    return float(np.mean(baselines))


__all__ = ["StitchedInterferogram", "stitch_interferograms"]
