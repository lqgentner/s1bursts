"""A synthetic single-burst SLC whose Doppler centroid is known in closed form."""

from __future__ import annotations

from typing import TYPE_CHECKING
import zipfile

import numpy as np
import pandas as pd
from pyproj import CRS, Transformer

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

UTM32 = CRS("EPSG:32632")
# The burst's middle lies at the centre of these bounds.
BOUNDS = (400_000.0, 5_100_000.0, 440_000.0, 5_120_000.0)
_X0 = (BOUNDS[0] + BOUNDS[2]) / 2
_Y0 = (BOUNDS[1] + BOUNDS[3]) / 2

_START = pd.Timestamp("2026-08-03T05:30:00")
_LINES, _INTERVAL = 1500, 0.002
_CYCLE = 2.758
_MIDDLE = _START + pd.Timedelta(seconds=_LINES * _INTERVAL / 2)
# Azimuth time runs south along y at 7 km/s, slant-range time east along x.
_GROUND_SPEED = 7000.0
_RANGE_ORIGIN, _RANGE_RATE = 5.5e-3, 1e-9
_FREQUENCY, _STEERING_DEG, _SPEED = 5.405e9, 1.59, 7600.0
_FM_RATE = (-2300.0, 1.5e5, 0.0)


def eta(x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the azimuth time from the burst's middle, in seconds."""
    del x
    return -(y - _Y0) / _GROUND_SPEED


def tau(x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the slant-range time, in seconds."""
    del y
    return _RANGE_ORIGIN + (x - _X0) * _RANGE_RATE


def expected_doppler(x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the Doppler centroid the annotation implies, in hertz."""
    k_s = 2 * _SPEED / (299_792_458.0 / _FREQUENCY) * np.radians(_STEERING_DEG)
    k_a = np.polynomial.polynomial.polyval(tau(x, y) - _RANGE_ORIGIN, _FM_RATE)
    return k_a * k_s / (k_a - k_s) * eta(x, y)


def annotation(*, bursts: int = 1) -> str:
    """Annotation XML of a burst, with a geolocation grid over and beyond ``BOUNDS``."""

    def iso(t: pd.Timestamp) -> str:
        return f"{t:%Y-%m-%dT%H:%M:%S.%f}"

    xs = np.linspace(BOUNDS[0] - 20e3, BOUNDS[2] + 20e3, 7)
    ys = np.linspace(BOUNDS[1] - 60e3, BOUNDS[3] + 60e3, 9)
    grid_x, grid_y = (a.ravel() for a in np.meshgrid(xs, ys))
    lon, lat = Transformer.from_crs(UTM32, "EPSG:4326", always_xy=True).transform(grid_x, grid_y)
    points = "".join(
        "<geolocationGridPoint>"
        f"<azimuthTime>{iso(_MIDDLE + pd.Timedelta(seconds=float(e)))}</azimuthTime>"
        f"<slantRangeTime>{float(t)!r}</slantRangeTime>"
        f"<latitude>{float(la)!r}</latitude><longitude>{float(lo)!r}</longitude>"
        "<height>0</height>"
        "</geolocationGridPoint>"
        for e, t, la, lo in zip(eta(grid_x, grid_y), tau(grid_x, grid_y), lat, lon, strict=True)
    )
    burst_list = "".join(
        f"<burst><azimuthTime>{iso(_START + pd.Timedelta(seconds=_CYCLE * i))}</azimuthTime>"
        "</burst>"
        for i in range(bursts)
    )
    orbits = "".join(
        f"<orbit><time>{iso(_START + pd.Timedelta(seconds=s))}</time>"
        f"<velocity><x>{_SPEED * 0.6}</x><y>{_SPEED * 0.8}</y><z>0</z></velocity></orbit>"
        for s in (-10, 0, 10)
    )
    rates = "".join(
        f"<azimuthFmRate><azimuthTime>{iso(_MIDDLE + pd.Timedelta(seconds=s))}</azimuthTime>"
        f"<t0>{_RANGE_ORIGIN if s == 0 else 0.0}</t0>"
        f"<azimuthFmRatePolynomial>{' '.join(map(str, _FM_RATE if s == 0 else (0, 0, 0)))}"
        "</azimuthFmRatePolynomial></azimuthFmRate>"
        for s in (-5, 0, 5)
    )
    return f"""<product>
  <generalAnnotation>
    <productInformation>
      <radarFrequency>{_FREQUENCY}</radarFrequency>
      <azimuthSteeringRate>{_STEERING_DEG}</azimuthSteeringRate>
    </productInformation>
    <orbitList>{orbits}</orbitList>
    <azimuthFmRateList>{rates}</azimuthFmRateList>
  </generalAnnotation>
  <imageAnnotation><imageInformation>
    <azimuthTimeInterval>{_INTERVAL}</azimuthTimeInterval>
  </imageInformation></imageAnnotation>
  <swathTiming>
    <linesPerBurst>{_LINES}</linesPerBurst>
    <burstList>{burst_list}</burstList>
  </swathTiming>
  <geolocationGrid><geolocationGridPointList>{points}</geolocationGridPointList></geolocationGrid>
</product>"""


def write_slc(path: Path, text: str | None = None) -> Path:
    """Write an SLC zip holding ``text``, by default ``annotation()``."""
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("X.SAFE/manifest.safe", "")
        zf.writestr("X.SAFE/annotation/s1a-iw2-slc-vv-1.xml", text or annotation())
        zf.writestr("X.SAFE/annotation/calibration/calibration-s1a-iw2-slc-vv-1.xml", "")
    return path
