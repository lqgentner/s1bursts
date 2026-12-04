"""Perpendicular baseline of a burst pair, from the orbits in its annotations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING
import zipfile

from lxml import etree
import numpy as np
from numpy.polynomial import Polynomial
import pandas as pd

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray
    from upath import UPath

__all__ = ["perpendicular_baseline"]

_WGS84_A = 6_378_137.0
_WGS84_E2 = 6.694379990141317e-3
_ORBIT_DEGREE = 8
_NEWTON_STEPS = 20
_NEWTON_TOLERANCE_S = 1e-9
_PARSER = etree.XMLParser(resolve_entities=False, no_network=True)


@dataclass(frozen=True)
class _Annotation:
    orbit: tuple[Polynomial, ...]
    orbit_span: tuple[float, float]
    burst_span: tuple[float, float]
    grid_time: NDArray[np.float64]
    grid_xyz: NDArray[np.float64]


def perpendicular_baseline(primary: Path | UPath, secondary: Path | UPath) -> float:
    """Perpendicular baseline between two acquisitions of one burst, in metres.

    The baseline is taken at each geolocation grid point inside the primary
    burst, from the satellite positions at zero Doppler, and the median is
    returned. It is positive when the secondary satellite lies above the
    primary's line of sight, on the side away from the ground.

    Parameters
    ----------
    primary, secondary
        SLC burst zip files, local or S3, as ``BurstCatalog.download`` writes.

    Returns
    -------
    float
        Median perpendicular baseline over the burst, in metres.

    Raises
    ------
    ValueError
        If an annotation holds no geolocation grid point inside its burst, or
        a target is seen outside the annotated orbit.
    """
    ref = _read(primary)
    sec = _read(secondary)
    values = []
    for t_grid, target in zip(ref.grid_time, ref.grid_xyz, strict=True):
        t1 = _zero_doppler(ref, target, t_grid)
        # Both epochs are burst starts, so the target lies near t_grid in each.
        t2 = _zero_doppler(sec, target, t_grid)
        p1 = _position(ref.orbit, t1)
        p2 = _position(sec.orbit, t2)
        los = target - p1
        los /= np.linalg.norm(los)
        base = p2 - p1
        perp = base - (base @ los) * los
        # "Up": the radial direction without its part along the line of sight.
        up = p1 / np.linalg.norm(p1)
        up -= (up @ los) * los
        values.append(float(np.sign(perp @ up) * np.linalg.norm(perp)))
    return float(np.median(values))


def _read(path: Path | UPath) -> _Annotation:
    with path.open("rb") as f, zipfile.ZipFile(f) as zf:
        [name] = [
            n
            for n in zf.namelist()
            if PurePosixPath(n).parent.name == "annotation"
            and PurePosixPath(n).name.startswith("s1")
        ]
        root = etree.fromstring(zf.read(name), _PARSER)

    epoch = pd.Timestamp(_text(root, "adsHeader/startTime"))

    def seconds(element: etree._Element, path: str) -> float:
        return (pd.Timestamp(_text(element, path)) - epoch).total_seconds()

    orbits = root.findall("generalAnnotation/orbitList/orbit")
    t = np.array([seconds(o, "time") for o in orbits])
    xyz = np.array([[float(_text(o, f"position/{axis}")) for axis in "xyz"] for o in orbits])
    fits = tuple(Polynomial.fit(t, xyz[:, i], _ORBIT_DEGREE) for i in range(3))

    lines = int(_text(root, "swathTiming/linesPerBurst"))
    dt = float(_text(root, "imageAnnotation/imageInformation/azimuthTimeInterval"))
    start = seconds(root, "swathTiming/burstList/burst/azimuthTime")
    burst_span = (start, start + lines * dt)

    points = root.findall("geolocationGrid/geolocationGridPointList/geolocationGridPoint")
    grid_time = np.array([seconds(p, "azimuthTime") for p in points])
    llh = np.array(
        [[float(_text(p, k)) for k in ("latitude", "longitude", "height")] for p in points]
    )
    inside = (grid_time >= burst_span[0]) & (grid_time <= burst_span[1])
    if not inside.any():
        msg = f"{path}: no geolocation grid point inside the burst"
        raise ValueError(msg)
    return _Annotation(
        orbit=fits,
        orbit_span=(float(t.min()), float(t.max())),
        burst_span=burst_span,
        grid_time=grid_time[inside],
        grid_xyz=_ecef(llh[inside]),
    )


def _text(element: etree._Element, path: str) -> str:
    text = element.findtext(path)
    if text is None:
        msg = f"annotation lacks {path}"
        raise ValueError(msg)
    return text


def _ecef(llh: NDArray[np.float64]) -> NDArray[np.float64]:
    lat, lon = np.radians(llh[:, 0]), np.radians(llh[:, 1])
    h = llh[:, 2]
    n = _WGS84_A / np.sqrt(1 - _WGS84_E2 * np.sin(lat) ** 2)
    return np.column_stack(
        [
            (n + h) * np.cos(lat) * np.cos(lon),
            (n + h) * np.cos(lat) * np.sin(lon),
            (n * (1 - _WGS84_E2) + h) * np.sin(lat),
        ]
    )


def _position(orbit: tuple[Polynomial, ...], t: float) -> NDArray[np.float64]:
    return np.array([p(t) for p in orbit])


def _zero_doppler(ann: _Annotation, target: NDArray[np.float64], t0: float) -> float:
    """Time at which the satellite is closest to the target, by Newton's method."""
    vel = tuple(p.deriv() for p in ann.orbit)
    acc = tuple(p.deriv(2) for p in ann.orbit)
    t = t0
    for _ in range(_NEWTON_STEPS):
        d = _position(ann.orbit, t) - target
        v = _position(vel, t)
        step = float((d @ v) / (v @ v + d @ _position(acc, t)))
        t -= step
        if abs(step) < _NEWTON_TOLERANCE_S:
            break
    lo, hi = ann.orbit_span
    if not lo <= t <= hi:
        msg = f"zero-Doppler time {t:.1f} s lies outside the annotated orbit"
        raise ValueError(msg)
    return t
