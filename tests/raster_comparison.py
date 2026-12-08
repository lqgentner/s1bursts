"""Raster grid handling shared by the scientific cross-validation campaigns.

Each campaign compares a SNAP-derived product against a raster produced by an
independent processor, so each needs the same two operations: a window over the
shared geographic extent that involves no resampling, and averaging over blocks
of valid pixels. The metrics themselves belong to the quantity under
comparison and live with the campaign that defines them.
"""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING, Any

import numpy as np
import rasterio
from rasterio.windows import Window

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


def _grid_offsets(
    reference: rasterio.DatasetReader,
    other: rasterio.DatasetReader,
) -> tuple[float, float]:
    """Origin offset of ``other`` from ``reference``, in pixels.

    Raises
    ------
    ValueError
        If the two rasters differ in CRS or resolution, or their origins differ
        by a fraction of a pixel, which would make any window a resampling.
    """
    if reference.crs != other.crs:
        msg = f"CRS mismatch: {reference.crs} vs {other.crs}"
        raise ValueError(msg)
    if reference.res != other.res:
        msg = f"resolution mismatch: {reference.res} vs {other.res}"
        raise ValueError(msg)

    res_x, res_y = reference.res
    offset_x = (other.transform.c - reference.transform.c) / res_x
    offset_y = (reference.transform.f - other.transform.f) / res_y
    if abs(offset_x - round(offset_x)) > 1e-6 or abs(offset_y - round(offset_y)) > 1e-6:
        msg = (
            "rasters are not on a common grid: origins differ by "
            f"({offset_x}, {offset_y}) pixels, which is not whole"
        )
        raise ValueError(msg)
    return offset_x, offset_y


type Band = str | int
"""A band, by its description or by its 1-based index."""


def _band_index(src: rasterio.DatasetReader, band: Band) -> int:
    """1-based index of ``band`` in ``src``.

    Raises
    ------
    ValueError
        If ``src`` has no band with that index, or not exactly one band with
        that description.
    """
    if isinstance(band, int):
        if not 1 <= band <= src.count:
            msg = f"{src.name} has no band {band}; it has {src.count}"
            raise ValueError(msg)
        return band
    matches = src.descriptions.count(band)
    if matches != 1:
        problem = "no band" if matches == 0 else f"{matches} bands"
        msg = (
            f"{src.name} has {problem} described as {band!r}; "
            f"its band descriptions are {src.descriptions}"
        )
        raise ValueError(msg)
    return src.descriptions.index(band) + 1


def read_aligned(
    path_a: Path,
    path_b: Path,
    *,
    band_a: Band,
    band_b: Band,
    companions: Sequence[tuple[Path, Band]] = (),
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], dict[str, Any]]:
    """Read one band from each of two rasters over their shared geographic extent.

    Products of the same burst from different processors have different extents
    *and* different origins, so cropping both from ``(0, 0)`` compares pixels
    hundreds of columns apart. The window is computed in world coordinates
    instead; the origins differ by whole pixels, so it is exact and involves no
    resampling.

    Parameters
    ----------
    path_a, path_b : pathlib.Path
        Rasters to compare. They must share a CRS and resolution.
    band_a, band_b : str or int
        Band of ``path_a`` and of ``path_b`` to read, by its description or by
        its 1-based index. A raster that sets no band descriptions, such as a
        HyP3 coherence GeoTIFF, can only be read by index.
    companions : sequence of (pathlib.Path, str or int), optional
        Further rasters to read -- a layover/shadow mask, say -- each with the
        band to read from it, over the window ``path_a`` and ``path_b`` share
        rather than over one of their own. A companion windowed on its own
        extent only lines up with the compared arrays while its bounds match
        theirs exactly, and a mask applied one pixel out is precisely the error
        these comparisons exist to detect. Each must be on the same grid and
        cover the shared window.

    Returns
    -------
    tuple of (numpy.ndarray, numpy.ndarray, list of numpy.ndarray, dict)
        The two bands on the shared window, the companion bands on that same
        window, and the alignment it used.

    Raises
    ------
    ValueError
        If the rasters differ in CRS or resolution, sit on incompatible grids,
        do not overlap, or a companion does not cover the shared window, or if
        a raster has no band with the requested description or index.
    """
    with rasterio.open(path_a) as src_a, rasterio.open(path_b) as src_b:
        offset_x, offset_y = _grid_offsets(src_a, src_b)
        res_x, res_y = src_a.res

        left = max(src_a.bounds.left, src_b.bounds.left)
        right = min(src_a.bounds.right, src_b.bounds.right)
        bottom = max(src_a.bounds.bottom, src_b.bounds.bottom)
        top = min(src_a.bounds.top, src_b.bounds.top)
        if right <= left or top <= bottom:
            msg = "rasters do not overlap"
            raise ValueError(msg)

        def shared_window(src: rasterio.DatasetReader) -> Window:
            return Window(
                round((left - src.transform.c) / res_x),
                round((src.transform.f - top) / res_y),
                round((right - left) / res_x),
                round((top - bottom) / res_y),
            )

        def read_shared(src: rasterio.DatasetReader, band: Band) -> np.ndarray:
            index = _band_index(src, band)
            return src.read(index, window=shared_window(src)).astype("float64")

        array_a = read_shared(src_a, band_a)
        array_b = read_shared(src_b, band_b)
        alignment = {
            "x_offset_px": round(offset_x),
            "y_offset_px": round(offset_y),
            "shape": list(array_a.shape),
        }

        extras: list[np.ndarray] = []
        for path, band in companions:
            with rasterio.open(path) as src:
                _grid_offsets(src_a, src)
                # `read` clips a window to the dataset rather than refusing it,
                # so a companion that falls short of the shared extent would
                # come back quietly shorter than the arrays it describes.
                window = shared_window(src)
                if (
                    window.col_off < 0
                    or window.row_off < 0
                    or window.col_off + window.width > src.width
                    or window.row_off + window.height > src.height
                ):
                    msg = (
                        f"{path.name} does not cover the extent shared by "
                        f"{path_a.name} and {path_b.name}"
                    )
                    raise ValueError(msg)
                extras.append(read_shared(src, band))

    return array_a, array_b, extras, alignment


def read_common(sources: Sequence[tuple[Path, Band]]) -> list[np.ndarray]:
    """Read one band of each of several rasters over the extent all of them cover.

    The several-raster form of `read_aligned`, for comparisons that need more
    than two products on one window, such as the overlap of two bursts in two
    processors.

    Parameters
    ----------
    sources : sequence of (pathlib.Path, str or int)
        Each raster and the band to read from it, by its description or by
        its 1-based index, as in `read_aligned`.

    Returns
    -------
    list of numpy.ndarray
        The bands, in the order given, on the common window.

    Raises
    ------
    ValueError
        If the rasters differ in CRS or resolution, sit on incompatible grids,
        or have no extent in common, or if a raster has no band with the
        requested description or index.
    """
    with ExitStack() as stack:
        datasets = [stack.enter_context(rasterio.open(path)) for path, _ in sources]
        first = datasets[0]
        for other in datasets[1:]:
            _grid_offsets(first, other)
        res_x, res_y = first.res
        left = max(src.bounds.left for src in datasets)
        right = min(src.bounds.right for src in datasets)
        bottom = max(src.bounds.bottom for src in datasets)
        top = min(src.bounds.top for src in datasets)
        if right <= left or top <= bottom:
            msg = "rasters have no extent in common"
            raise ValueError(msg)
        arrays = []
        for src, (_, band) in zip(datasets, sources, strict=True):
            window = Window(
                round((left - src.transform.c) / res_x),
                round((src.transform.f - top) / res_y),
                round((right - left) / res_x),
                round((top - bottom) / res_y),
            )
            arrays.append(src.read(_band_index(src, band), window=window).astype("float64"))
    return arrays


def block_mean(values: np.ndarray, valid: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Average ``values`` over ``k`` x ``k`` blocks of valid pixels.

    The averaging is arithmetic in whatever units it is handed, so a caller
    comparing backscatter must pass linear power rather than decibels.

    Returns
    -------
    tuple of (numpy.ndarray, numpy.ndarray)
        The block means, ``NaN`` where a block holds no valid pixel, and the
        number of valid pixels each block averaged.
    """
    rows = (values.shape[0] // k) * k
    cols = (values.shape[1] // k) * k
    blocks = np.where(valid, values, 0.0)[:rows, :cols].reshape(rows // k, k, cols // k, k)
    counts = valid[:rows, :cols].reshape(rows // k, k, cols // k, k)
    total = blocks.sum(axis=(1, 3))
    count = counts.sum(axis=(1, 3))
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0), count
