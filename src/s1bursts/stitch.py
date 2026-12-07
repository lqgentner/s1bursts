"""Stitch the per-burst interferograms of one orbit and pair into one raster.

The bursts are joined as a composite joins them: each burst loses the pixels
along its data edge that the coherence window or multilooking has darkened,
and each remaining pixel comes from the burst it lies deepest in, so the seam
lies on the midline of every overlap. Seams are never averaged, which would
mix the phase of two bursts.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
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

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from numpy.typing import NDArray
    from pandas import Timestamp
    from rasterio.crs import CRS
    from upath import UPath

    from s1bursts.filemanager import FileManager
    from s1bursts.product import InterferogramProduct

type PairKey = tuple[int, Timestamp, Timestamp]

logger = logging.getLogger(__name__)

# Bands of a per-burst interferogram product, 1-based.
_REAL, _IMAG, _COHERENCE = 1, 2, 3

_STITCHED_BANDS = ("phase", "coherence")
_STITCHED_UNITS = ("rad", "")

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


@dataclass(frozen=True)
class StitchedInterferogram:
    """One orbit and pair, stitched from its bursts.

    Parameters
    ----------
    path
        The written raster.
    rel_orbit_number
        Relative orbit.
    date_primary
        Primary acquisition date.
    date_secondary
        Secondary acquisition date.
    sources
        The per-burst products, in tie-break order.
    """

    path: Path | UPath
    rel_orbit_number: int
    date_primary: Timestamp
    date_secondary: Timestamp
    sources: tuple[InterferogramProduct, ...]


def stitched_name(products: Sequence[InterferogramProduct]) -> str:
    """File name of the stitched interferogram of one orbit and pair.

    Parameters
    ----------
    products
        Per-burst products of one orbit and pair.

    Returns
    -------
    str
        For example ``S1_IFG12_O066D_VV_20260803_20260815.tif``.
    """
    first = products[0]
    direction = first.pass_direction[0]
    return (
        f"S1_IFG{first.baseline_days}_O{first.rel_orbit_number:03d}{direction}_"
        f"{first.polarization}_{first.date_primary:%Y%m%d}_{first.date_secondary:%Y%m%d}.tif"
    )


def stitch_interferograms(
    products: Iterable[InterferogramProduct],
    manager: FileManager,
    out_dir: Path | UPath,
    *,
    burst_edge_trim: bool = True,
    profile: Mapping[str, object] | None = None,
) -> list[StitchedInterferogram]:
    """Stitch per-burst interferograms into one raster per orbit and pair.

    The output covers every burst of its orbit and pair, on their shared grid.
    It holds the wrapped phase in radians, the angle of the stitched complex
    interferogram, and the coherence. Its tags are those all its bursts share.

    Parameters
    ----------
    products
        Per-burst interferogram products, of any number of orbits and pairs.
    manager
        File manager that locates the products.
    out_dir
        Directory, local or S3, that receives the stitched rasters.
    burst_edge_trim
        Drop the pixels along each burst's data edge that the coherence window
        or multilooking has darkened. ``False`` keeps every pixel.
    profile
        Overrides of the output profile, a zstd-compressed float32 COG.

    Returns
    -------
    list of StitchedInterferogram
        One entry per orbit and pair, ordered by orbit and date.

    Raises
    ------
    InconsistentInputsError
        If the products of one orbit and pair differ in CRS, pixel size or
        grid, or in a processing setting they record.
    """
    groups: defaultdict[PairKey, list[InterferogramProduct]] = defaultdict(list)
    for product in sorted(products, key=lambda p: (p.burst_id, p.sub_swath)):
        # Neighbouring bursts are acquired seconds apart: group by day.
        key = (
            product.rel_orbit_number,
            product.date_primary.normalize(),
            product.date_secondary.normalize(),
        )
        groups[key].append(product)
    out_profile = {**_DEFAULT_PROFILE, **(profile or {})}
    return [
        _stitch_one(
            members, manager, out_dir, burst_edge_trim=burst_edge_trim, profile=out_profile
        )
        for _, members in sorted(groups.items())
    ]


def _stitch_one(
    members: Sequence[InterferogramProduct],
    manager: FileManager,
    out_dir: Path | UPath,
    *,
    burst_edge_trim: bool,
    profile: Mapping[str, object],
) -> StitchedInterferogram:
    paths = [manager.get_product_path(p) for p in members]
    crs, res, tags = _shared_grid(paths)
    bounds = _union_bounds(paths)
    margin = math.ceil(_mosaic.EDGE_SEARCH_MARGIN_M / res)
    trim_px = (
        max(
            _mosaic.auto_edge_trim_px(tags, coherence=True, grid_spacing=res),
            _mosaic.auto_edge_trim_px(tags, coherence=False, grid_spacing=res),
        )
        if burst_edge_trim
        else 0
    )
    first = members[0]
    key = (first.rel_orbit_number, first.date_primary.normalize())
    label = f"orbit {first.rel_orbit_number} {first.date_primary:%Y-%m-%d}"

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
    out_transform = Affine(res, 0.0, west, 0.0, -res, north)
    out_tags = {
        **tags,
        "MEASUREMENT_TYPE": "Wrapped interferogram",
        "STITCHED_BURSTS": ",".join(f"{p.burst_id}_{p.sub_swath}" for p in members),
        "STITCH_METHOD": "midline of each burst overlap, not averaged",
        "BURST_EDGE_TRIM_PX": str(trim_px),
        **_geometry_tags(members, manager),
    }
    dst = out_dir / stitched_name(members)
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
            "transform": out_transform,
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
            band_names=list(_STITCHED_BANDS),
            tags=out_tags,
            band_tags=[{"LAYER_NAME": name} for name in _STITCHED_BANDS],
            units=list(_STITCHED_UNITS),
            move=True,
        )
    return StitchedInterferogram(
        path=dst,
        rel_orbit_number=first.rel_orbit_number,
        date_primary=first.date_primary,
        date_secondary=first.date_secondary,
        sources=tuple(members),
    )


def _shared_grid(paths: Sequence[Path | UPath]) -> tuple[CRS, float, dict[str, str]]:
    """CRS and pixel size of the bursts, and the tags whose value they all share.

    A tag that differs between bursts, such as the burst ID, describes no
    stitched raster and is left out.
    """
    with rasterio_open(paths[0]) as src:
        crs, ref, (res, res_y) = src.crs, src.transform, src.res
        shared = dict(src.tags())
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
            tags = src.tags()
        shared = {k: v for k, v in shared.items() if tags.get(k) == v}
    return crs, float(res), shared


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


__all__ = ["StitchedInterferogram", "stitch_interferograms", "stitched_name"]


def _geometry_tags(
    members: Sequence[InterferogramProduct], manager: FileManager
) -> dict[str, str]:
    """Pass and look direction, and the perpendicular baseline if the SLCs are at hand."""
    first = members[0]
    tags = {"PASS_DIRECTION": first.pass_direction, "LOOK_DIRECTION": "right"}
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
            return tags
        baselines.append(perpendicular_baseline(primary, secondary))
    tags["PERPENDICULAR_BASELINE"] = f"{np.mean(baselines):.1f} m"
    tags["PERPENDICULAR_BASELINE_SIGN"] = (
        "positive when the secondary orbit lies above the primary's line of sight"
    )
    return tags
