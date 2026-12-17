"""Tests for the perpendicular baseline from the annotation orbits."""

from __future__ import annotations

from typing import TYPE_CHECKING
import zipfile

import numpy as np
import pandas as pd
import pytest

from s1bursts.baseline import perpendicular_baseline

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

_A = 6_378_137.0
_SPEED = 7_000.0
_START = pd.Timestamp("2026-08-08T05:43:04")
# The target is seen at zero Doppler 1.5 s into the 3 s burst.
_LON = float(np.degrees(np.arcsin(1.5 * _SPEED / _A)))
_TARGET = np.array([_A * np.cos(np.radians(_LON)), _A * np.sin(np.radians(_LON)), 0.0])
# A straight orbit 700 km above and 300 km beside the target's meridian plane.
_ORIGIN = np.array([_A + 700e3, 0.0, 300e3])
_VELOCITY = np.array([0.0, _SPEED, 0.0])


def _annotation(offset: NDArray[np.float64]) -> str:
    def iso(seconds: float) -> str:
        return f"{_START + pd.Timedelta(seconds=seconds):%Y-%m-%dT%H:%M:%S.%f}"

    orbits = "".join(
        f"<orbit><time>{iso(t)}</time><position>"
        + "".join(
            f"<{a}>{v}</{a}>" for a, v in zip("xyz", _ORIGIN + offset + t * _VELOCITY, strict=True)
        )
        + "</position></orbit>"
        for t in np.arange(-80.0, 81.0, 10.0)
    )
    return f"""<product>
  <adsHeader><startTime>{iso(0)}</startTime></adsHeader>
  <generalAnnotation><orbitList>{orbits}</orbitList></generalAnnotation>
  <imageAnnotation><imageInformation>
    <azimuthTimeInterval>0.002</azimuthTimeInterval>
  </imageInformation></imageAnnotation>
  <swathTiming>
    <linesPerBurst>1500</linesPerBurst>
    <burstList><burst><azimuthTime>{iso(0)}</azimuthTime></burst></burstList>
  </swathTiming>
  <geolocationGrid><geolocationGridPointList>
    <geolocationGridPoint>
      <azimuthTime>{iso(1.5)}</azimuthTime>
      <latitude>0</latitude><longitude>{_LON}</longitude><height>0</height>
    </geolocationGridPoint>
    <geolocationGridPoint>
      <azimuthTime>{iso(60)}</azimuthTime>
      <latitude>9</latitude><longitude>9</longitude><height>0</height>
    </geolocationGridPoint>
  </geolocationGridPointList></geolocationGrid>
</product>"""


def _slc(path: Path, offset: NDArray[np.float64]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("X.SAFE/manifest.safe", "")
        zf.writestr("X.SAFE/annotation/s1d-iw1-slc-vv-1.xml", _annotation(offset))
        zf.writestr("X.SAFE/annotation/calibration/calibration-s1d-iw1-slc-vv-1.xml", "")
    return path


def test_perpendicular_baseline(tmp_path: Path) -> None:
    los = _TARGET - (_ORIGIN + 1.5 * _VELOCITY)
    los /= np.linalg.norm(los)
    up = np.array([1.0, 0.0, 0.0])
    up -= (up @ los) * los
    up /= np.linalg.norm(up)
    along = _VELOCITY / _SPEED
    # 100 m perpendicular, 50 m along the line of sight, 20 m along track.
    primary = _slc(tmp_path / "p.zip", np.zeros(3))
    secondary = _slc(tmp_path / "s.zip", 100 * up + 50 * los + 20 * along)

    assert perpendicular_baseline(primary, secondary) == pytest.approx(100.0, abs=0.05)
    assert perpendicular_baseline(secondary, primary) == pytest.approx(-100.0, abs=0.05)


def test_burst_without_grid_points_is_refused(tmp_path: Path) -> None:
    text = _annotation(np.zeros(3)).replace(f"<longitude>{_LON}", "<longitude>0")
    text = text.replace(
        f"{_START + pd.Timedelta(seconds=1.5):%Y-%m-%dT%H:%M:%S.%f}", "2026-08-09T00:00:00"
    )
    path = tmp_path / "p.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("X.SAFE/annotation/s1d-iw1-slc-vv-1.xml", text)

    with pytest.raises(ValueError, match="no geolocation grid point inside the burst"):
        perpendicular_baseline(path, path)
