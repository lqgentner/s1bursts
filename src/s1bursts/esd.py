"""Enhanced Spectral Diversity (ESD) for stitched interferograms.

ESD follows Prats-Iraola et al. (2012) and, for Sentinel-1, Yague-Martinez et
al. (2016); both are cited in full by ``stitch_interferograms``.

Geometric coregistration, from orbits and a DEM, leaves a small azimuth
misregistration between the two acquisitions of a pair. In TOPS mode the
azimuth spectrum of a burst sweeps through a Doppler centroid ``f_DC`` that
runs from about -2 kHz to +2 kHz along the burst, so a misregistration ``dt``
adds the phase ``2 pi f_DC dt`` to each burst's interferogram. Where two bursts
overlap, they see the same ground at Doppler centroids 4 to 5 kHz apart, and the
phase steps across the seam.

The phase of the overlap, ``angle(I1 conj(I2)) = 2 pi (f1 - f2) dt``, measures
``dt``. The overlaps are cut into blocks of 2.5 km, and each pixel's
``I1 conj(I2)`` is reduced to its unit phasor, so that every pixel counts once
and a few bright ones cannot steer a block. A block counts when its pixels
agree on one phase difference: its phase consistency, the length of the mean
of its unit phasors, is at least 0.4. For ``n`` independent pixels of pure
noise that happens with a probability of ``exp(-0.16 n)``, whatever the
coherence window, so the gate needs no calibration. Noise blocks pass a
pixel-coherence threshold, because the coherence estimator is biased upward at
low coherence, but not this one. A block's phase is that of its unit phasors
weighted by coherence, and the shift of a pair is the weighted median of its
blocks' shifts, which stays put while coherent outliers, such as ground
motion, carry less than half the weight. Each burst is then corrected by
``exp(-2j pi f_DC dt)``.

One shift per pair holds along an orbit: on 15 Alpine orbits of 130-540 km,
no along-track model predicted left-out bursts better than a constant.

Each per-burst interferogram records ``f_DC`` as a cubic in its own map
coordinates, fitted when it is made from the annotation of the primary SLC,
so stitching needs no SLC. The deramped spectrum's Doppler centroid is
``k_t * eta``, the Doppler rate of the TOPS sweep times the azimuth time from
the burst's middle. ``eta`` and the slant-range time are fitted as quadratics
in map coordinates to the annotation's geolocation grid,
``k_t = k_a k_s / (k_a - k_s)`` follows from the azimuth FM rate ``k_a`` at
that range and the steering Doppler rate ``k_s``, and the product is fitted as
a cubic over the product's extent.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any
import zipfile

from lxml import etree
import numpy as np
import pandas as pd
from pyproj import Transformer

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from numpy.typing import NDArray
    from pyproj import CRS
    from upath import UPath

__all__ = [
    "BLOCK_SIZE_M",
    "LARGE_SHIFT_S",
    "MIN_BLOCKS",
    "MIN_BLOCK_PIXELS",
    "MIN_COHERENCE",
    "MIN_DOPPLER_DIFFERENCE_HZ",
    "MIN_PHASE_CONSISTENCY",
    "DopplerCentroid",
    "doppler_centroid",
]

BLOCK_SIZE_M = 2500.0
"""Side of the square blocks the overlaps are cut into, in metres."""

MIN_COHERENCE = 0.3
"""Pixels of a block need at least this coherence in both bursts."""

MIN_PHASE_CONSISTENCY = 0.4
"""A block counts when the mean of its pixels' unit phasors is at least this long."""

MIN_BLOCKS = 3
"""Fewer accepted blocks leave the pair uncorrected."""

MIN_BLOCK_PIXELS = 300
"""Coherent pixels a block needs on a grid of 20 m or finer; coarser grids need fewer."""

MIN_DOPPLER_DIFFERENCE_HZ = 500.0
"""A block needs this Doppler difference between its bursts for its phase to measure a shift."""

# A coarser grid needs the area of MIN_BLOCK_PIXELS at 20 m, else a 2 km overlap never
# fills a block; 30 independent pixels of pure noise still reach MIN_PHASE_CONSISTENCY
# with a probability of only exp(-30 * 0.4**2), 0.8 %. Geocoding onto a grid finer than
# the SLC correlates neighbouring pixels, which raises that a little.
_MIN_BLOCK_AREA_M2 = MIN_BLOCK_PIXELS * 20.0**2
_MIN_BLOCK_PIXELS_FLOOR = 30

# Shifts left by precise orbits stayed within 16 us on the Alps; a block's phase
# wraps from about 100 us (1 / 2 df at 4-5 kHz), so larger ones are not trusted.
LARGE_SHIFT_S = 50e-6
"""An azimuth shift beyond this many seconds points to wrong orbits, and is warned about."""

_DEGREE = 3
_QUADRATIC_TERMS = 6
_SCALE_M = 10_000.0
# Samples per side of the grid the cubic is fitted to.
_FIT_SAMPLES = 40
_PARSER = etree.XMLParser(resolve_entities=False, no_network=True)
_SPEED_OF_LIGHT = 299_792_458.0


def _design(u: NDArray[np.float64], v: NDArray[np.float64], degree: int) -> NDArray[np.float64]:
    """Terms ``u**i * v**j`` with ``i + j <= degree``, in a fixed order."""
    return np.stack(
        [u**i * v**j for i in range(degree + 1) for j in range(degree + 1 - i)], axis=-1
    )


@dataclass(frozen=True)
class DopplerCentroid:
    """Doppler centroid of a burst's deramped azimuth spectrum over its map grid.

    ``f_DC(x, y) = sum(c * u**i * v**j)`` in hertz, with ``u = (x - x0) / scale``
    and ``v = (y - y0) / scale`` in the product's map coordinates and the terms
    ordered by ``i``, then ``j``, for ``i + j <= 3``.

    Attributes
    ----------
    x0, y0
        Origin of the normalized coordinates, in the product's CRS.
    scale
        Length that normalizes the coordinates, in metres.
    coefficients
        The ten coefficients of the cubic, in hertz.
    """

    x0: float
    y0: float
    scale: float
    coefficients: tuple[float, ...]

    def __call__(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate the Doppler centroid at map coordinates, in hertz.

        Parameters
        ----------
        x, y
            Map coordinates in the product's CRS, of any matching shape.

        Returns
        -------
        numpy.ndarray
            The Doppler centroid at each point, in hertz.
        """
        u = (np.asarray(x, dtype=np.float64) - self.x0) / self.scale
        v = (np.asarray(y, dtype=np.float64) - self.y0) / self.scale
        # Horner's scheme over a coefficient matrix, without a column per term.
        matrix = np.zeros((_DEGREE + 1, _DEGREE + 1))
        terms = [(i, j) for i in range(_DEGREE + 1) for j in range(_DEGREE + 1 - i)]
        for (i, j), c in zip(terms, self.coefficients, strict=True):
            matrix[i, j] = c
        return np.asarray(np.polynomial.polynomial.polyval2d(u, v, matrix), dtype=np.float64)

    def to_tag(self) -> str:
        """Render as the ``DOPPLER_CENTROID`` tag of a per-burst interferogram.

        Returns
        -------
        str
            A JSON object with the unit, origin, scale, degree and coefficients.
        """
        return json.dumps(
            {
                "unit": "Hz",
                "origin": [self.x0, self.y0],
                "scale_m": self.scale,
                "degree": _DEGREE,
                "coefficients": list(self.coefficients),
            }
        )

    @classmethod
    def from_tag(cls, text: str) -> DopplerCentroid:
        """Parse a ``DOPPLER_CENTROID`` tag.

        Parameters
        ----------
        text
            The tag's value, as ``to_tag`` writes it.

        Returns
        -------
        DopplerCentroid
            The model the tag records.

        Raises
        ------
        ValueError
            If the tag is not such a model.
        """
        try:
            data: Any = json.loads(text)
            x0, y0 = (float(c) for c in data["origin"])
            coefficients = tuple(float(c) for c in data["coefficients"])
            scale = float(data["scale_m"])
            degree = int(data["degree"])
        except (ValueError, TypeError, KeyError) as err:
            msg = f"not a Doppler centroid model: {text!r}"
            raise ValueError(msg) from err
        # JSON reads NaN and Infinity, which would turn every corrected pixel into NaN.
        if not np.all(np.isfinite([x0, y0, scale, *coefficients])) or scale <= 0:
            msg = f"not a finite Doppler centroid model: {text!r}"
            raise ValueError(msg)
        if degree != _DEGREE or len(coefficients) != len(
            _design(np.zeros(1), np.zeros(1), degree)[0]
        ):
            msg = f"a Doppler centroid model of degree {degree} is not supported: {text!r}"
            raise ValueError(msg)
        return cls(x0=x0, y0=y0, scale=scale, coefficients=coefficients)


def doppler_centroid(
    slc: Path | UPath,
    crs: CRS,
    bounds: tuple[float, float, float, float],
) -> DopplerCentroid:
    """Fit the Doppler centroid of a burst over a product's extent.

    The model is the Doppler centroid of the burst's deramped azimuth spectrum,
    from the SLC's annotation.

    Parameters
    ----------
    slc
        SLC burst zip, local or S3, as ``BurstCatalog.download`` writes. For a
        pair product, the primary.
    crs
        CRS of the product the model is for.
    bounds
        West, south, east and north of the product, in ``crs``.

    Returns
    -------
    DopplerCentroid
        The model over the product's map coordinates.

    Raises
    ------
    ValueError
        If the file is not a zip with a single readable annotation, or the
        annotation does not hold one burst or lacks a value the model needs.
    """
    root = _read_annotation(slc)
    west, south, east, north = bounds
    x0, y0 = (west + east) / 2, (south + north) / 2

    wavelength = _SPEED_OF_LIGHT / float(
        _text(root, "generalAnnotation/productInformation/radarFrequency")
    )
    steering = np.radians(
        float(_text(root, "generalAnnotation/productInformation/azimuthSteeringRate"))
    )
    velocities = [
        np.linalg.norm([float(_text(o, f"velocity/{axis}")) for axis in "xyz"])
        for o in root.findall("generalAnnotation/orbitList/orbit")
    ]
    if not velocities:
        msg = "annotation lacks the orbit state vectors"
        raise ValueError(msg)
    k_s = 2 * float(np.mean(velocities)) / wavelength * steering

    bursts = root.findall("swathTiming/burstList/burst")
    if len(bursts) != 1:
        msg = f"annotation holds {len(bursts)} bursts, not one"
        raise ValueError(msg)
    lines = int(_text(root, "swathTiming/linesPerBurst"))
    interval = float(_text(root, "imageAnnotation/imageInformation/azimuthTimeInterval"))
    middle = pd.Timestamp(_text(bursts[0], "azimuthTime")) + pd.Timedelta(
        seconds=lines * interval / 2
    )

    def seconds(element: etree._Element, path: str) -> float:
        return (pd.Timestamp(_text(element, path)) - middle).total_seconds()

    rates = root.findall("generalAnnotation/azimuthFmRateList/azimuthFmRate")
    if not rates:
        msg = "annotation lacks the azimuth FM rate"
        raise ValueError(msg)
    nearest = min(rates, key=lambda r: abs(seconds(r, "azimuthTime")))
    range_origin = float(_text(nearest, "t0"))
    polynomial = nearest.findtext("azimuthFmRatePolynomial")
    fm_rate = (
        [float(c) for c in polynomial.split()]
        if polynomial is not None
        else [float(_text(nearest, c)) for c in ("c0", "c1", "c2")]
    )

    points = root.findall("geolocationGrid/geolocationGridPointList/geolocationGridPoint")
    if len(points) < _QUADRATIC_TERMS:
        msg = f"annotation holds {len(points)} geolocation grid points, too few for the model"
        raise ValueError(msg)
    lat = np.array([float(_text(p, "latitude")) for p in points])
    lon = np.array([float(_text(p, "longitude")) for p in points])
    eta = np.array([seconds(p, "azimuthTime") for p in points])
    tau = np.array([float(_text(p, "slantRangeTime")) for p in points])
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
    terms = _design((np.asarray(x) - x0) / _SCALE_M, (np.asarray(y) - y0) / _SCALE_M, 2)
    eta_fit = np.linalg.lstsq(terms, eta, rcond=None)[0]
    tau_fit = np.linalg.lstsq(terms, tau, rcond=None)[0]

    grid_x, grid_y = np.meshgrid(
        np.linspace(west, east, _FIT_SAMPLES), np.linspace(south, north, _FIT_SAMPLES)
    )
    u, v = (grid_x.ravel() - x0) / _SCALE_M, (grid_y.ravel() - y0) / _SCALE_M
    quadratic = _design(u, v, 2)
    k_a = np.polynomial.polynomial.polyval(quadratic @ tau_fit - range_origin, fm_rate)
    f_dc = k_a * k_s / (k_a - k_s) * (quadratic @ eta_fit)
    coefficients = np.linalg.lstsq(_design(u, v, _DEGREE), f_dc, rcond=None)[0]
    return DopplerCentroid(
        x0=x0, y0=y0, scale=_SCALE_M, coefficients=tuple(float(c) for c in coefficients)
    )


def _min_block_pixels(grid_spacing: float) -> int:
    """Return the coherent pixels a block needs on a grid of this spacing, in metres."""
    pixels = round(_MIN_BLOCK_AREA_M2 / grid_spacing**2)
    return min(MIN_BLOCK_PIXELS, max(_MIN_BLOCK_PIXELS_FLOOR, pixels))


def _read_annotation(path: Path | UPath) -> etree._Element:
    """Parse the single annotation XML of an SLC burst zip."""
    try:
        with path.open("rb") as f, zipfile.ZipFile(f) as zf:
            names = [
                n
                for n in zf.namelist()
                if PurePosixPath(n).parent.name == "annotation"
                and PurePosixPath(n).name.startswith("s1")
            ]
            if len(names) != 1:
                msg = f"{path}: {len(names)} annotations, not one"
                raise ValueError(msg)
            return etree.fromstring(zf.read(names[0]), _PARSER)
    except (zipfile.BadZipFile, etree.XMLSyntaxError) as err:
        msg = f"{path}: unreadable annotation: {err}"
        raise ValueError(msg) from err


def _text(element: etree._Element, path: str) -> str:
    text = element.findtext(path)
    if text is None:
        msg = f"annotation lacks {path}"
        raise ValueError(msg)
    return text


@dataclass(frozen=True)
class _EsdBlock:
    """One block of a burst overlap, as the shift estimate sees it.

    Attributes
    ----------
    seam
        Indices of the two bursts, first and second.
    phase_sum
        Sum over the block's pixels of the unit phasor of ``I1 conj(I2)``,
        weighted by the smaller coherence of the two bursts.
    consistency
        Length of the mean of the unweighted unit phasors: 1 when every pixel
        agrees, about ``sqrt(pi / 4n)`` for ``n`` pixels of noise.
    doppler_difference
        Mean of ``f1 - f2`` over the pixels, in hertz.
    weight
        Sum of the squared smaller coherence of the two bursts over the
        pixels, times the squared Doppler difference.
    """

    seam: tuple[int, int]
    phase_sum: complex
    consistency: float
    doppler_difference: float
    weight: float

    @property
    def shift(self) -> float:
        """Azimuth misregistration the block measures, in seconds."""
        return float(np.angle(self.phase_sum)) / (2 * np.pi * self.doppler_difference)


@dataclass(frozen=True)
class _EsdEstimate:
    """The azimuth shift of a pair and how well its overlaps support it.

    Attributes
    ----------
    shift
        Azimuth misregistration in seconds, None when fewer than
        ``MIN_BLOCKS`` blocks were accepted.
    blocks
        Blocks with enough coherent pixels and Doppler difference.
    accepted
        Those whose phase consistency reaches ``MIN_PHASE_CONSISTENCY``.
    seams
        Burst overlaps with at least one accepted block.
    seam_steps
        Phase step left at each of those seams after the correction, in
        radians, from its accepted blocks. Empty when ``shift`` is None.
    """

    shift: float | None
    blocks: int
    accepted: int
    seams: int
    seam_steps: tuple[float, ...]


def _estimate_shift(blocks: Sequence[_EsdBlock]) -> _EsdEstimate:
    """Estimate a pair's azimuth shift from its overlap blocks.

    Parameters
    ----------
    blocks
        The blocks of every overlap of the pair's bursts.

    Returns
    -------
    _EsdEstimate
        The weighted median of the accepted blocks' shifts, and the seam steps
        it leaves.
    """
    accepted = [b for b in blocks if b.consistency >= MIN_PHASE_CONSISTENCY]
    seams = sorted({b.seam for b in accepted})
    if len(accepted) < MIN_BLOCKS:
        return _EsdEstimate(None, len(blocks), len(accepted), len(seams), ())
    shift = _weighted_median(
        np.array([b.shift for b in accepted]), np.array([b.weight for b in accepted])
    )
    steps = []
    for seam in seams:
        total = sum(
            b.phase_sum * np.exp(-2j * np.pi * b.doppler_difference * shift)
            for b in accepted
            if b.seam == seam
        )
        steps.append(abs(float(np.angle(total))))
    return _EsdEstimate(shift, len(blocks), len(accepted), len(seams), tuple(steps))


def _weighted_median(values: NDArray[np.float64], weights: NDArray[np.float64]) -> float:
    """Return the value that splits the weight in half, the lower one on a tie."""
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, cumulative[-1] / 2)])
