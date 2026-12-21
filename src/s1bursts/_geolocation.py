"""Repair of a misplaced last geolocation grid row in Sentinel-1 SLC annotations.

Products of IPF 003.10 often give the last row of the geolocation grid a
latitude and longitude about 20 km along track from where its azimuth time,
slant range time and height place it. SNAP interpolates the scene extent from
the grid, so the last burst of such a slice loses its last kilometres. IPF
003.20, in operation since 2020-01-29, fixed the annotation; ESA has no plan to
reprocess older products (https://sar-mpc.eu/processor/ipf/ lists the IPF
versions and their dates). ``design/geolocation-grid.md`` describes the
defect, how it was measured, and why the row is recomputed from the orbit
rather than dropped or extrapolated.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import logging
from pathlib import PurePosixPath
import re
import shutil
from typing import TYPE_CHECKING, Final
import zipfile
import zlib

from lxml import etree
import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

__all__ = ["MAX_DEVIATION_M", "GridRepair", "repair_burst_zip", "repair_last_grid_row"]

logger = logging.getLogger(__name__)

# Correct last rows lie within metres of the orbit solution and misplaced ones
# 18 to 22 km from it. Interior rows of IPF 002.91 and 003.10 deviate by up to
# 3 km, so the threshold stays well above that.
MAX_DEVIATION_M: Final = 8_000.0

_GRID_POINT = "geolocationGrid/geolocationGridPointList/geolocationGridPoint"
_ORBIT = "generalAnnotation/orbitList/orbit"
_SPEED_OF_LIGHT = 299_792_458.0
_WGS84_A = 6_378_137.0
_WGS84_E2 = 6.694379990141317e-3
# A local fit over the nearest state vectors reproduces the grids of IPF 003.20
# and later to within 2 cm.
_ORBIT_NEIGHBOURS = 8
_ORBIT_DEGREE = 5
_NEWTON_STEPS = 20
_NEWTON_TOLERANCE_RAD = 1e-12
_PARSER = etree.XMLParser(resolve_entities=False, no_network=True)
_IPF_VERSION = re.compile(rb'name="Sentinel-1 IPF"\s+version="([^"]*)"')


@dataclass(frozen=True)
class GridRepair:
    """A last geolocation grid row recomputed from the orbit.

    Parameters
    ----------
    line
        Image line of the row.
    deviation_m
        Largest distance, in metres, between an annotated point of the row and
        its recomputed position.
    """

    line: int
    deviation_m: float


def repair_last_grid_row(root: etree._Element) -> GridRepair | None:
    """Recompute the last geolocation grid row of an annotation if it is misplaced.

    Each point of the row is placed at zero Doppler, at the slant range of its
    slant range time and at its annotated height, on the orbit of the same
    annotation. The row is rewritten when a point lies more than
    ``MAX_DEVIATION_M`` from that position.

    Parameters
    ----------
    root
        Root element of a swath annotation, changed in place.

    Returns
    -------
    GridRepair or None
        The repair, or None if the row needs none or cannot be checked because
        the annotation lacks a grid or an orbit covering it.
    """
    points = root.findall(_GRID_POINT)
    orbits = root.findall(_ORBIT)
    if not points or len(orbits) < _ORBIT_NEIGHBOURS:
        return None
    lines = [int(_text(p, "line")) for p in points]
    last_line = max(lines)
    row = [p for p, line in zip(points, lines, strict=True) if line == last_line]

    orbit_time = _datetimes([_text(o, "time") for o in orbits])
    epoch = orbit_time.min()
    t_orbit = _seconds(orbit_time - epoch)
    t_row = _seconds(_datetimes([_text(p, "azimuthTime") for p in row]) - epoch)
    if t_row.min() < t_orbit.min() or t_row.max() > t_orbit.max():
        return None
    positions = np.array([[float(_text(o, f"position/{a}")) for a in "xyz"] for o in orbits])
    satellite, velocity = _interpolate_orbit(t_orbit, positions, t_row)

    llh = np.array(
        [[float(_text(p, k)) for k in ("latitude", "longitude", "height")] for p in row]
    )
    slant_range = np.array([float(_text(p, "slantRangeTime")) for p in row]) * (
        _SPEED_OF_LIGHT / 2
    )
    solved = _zero_doppler_position(satellite, velocity, slant_range, llh)
    if solved is None:
        logger.warning(
            "the last geolocation grid row (line %d) did not converge to an orbit position; "
            "it is left as annotated",
            last_line,
        )
        return None
    lat, lon = solved
    height = llh[:, 2]
    deviation = np.linalg.norm(
        _ecef(lat, lon, height) - _ecef(llh[:, 0], llh[:, 1], height), axis=1
    )
    worst = float(deviation.max())
    if worst <= MAX_DEVIATION_M:
        return None
    for point, point_lat, point_lon in zip(row, lat, lon, strict=True):
        _set_text(point, "latitude", f"{point_lat:.15e}")
        _set_text(point, "longitude", f"{point_lon:.15e}")
    return GridRepair(line=last_line, deviation_m=worst)


def repair_burst_zip(src: Path, dst: Path) -> bool:
    """Write a copy of an SLC burst zip with misplaced last grid rows recomputed.

    Every swath annotation of the zip is checked with ``repair_last_grid_row``.
    Only if one is repaired is ``dst`` written, uncompressed, with the content
    of all other members unchanged. A file that is not a zip, or whose
    annotation cannot be read, is left as it is for SNAP to accept or reject,
    with a warning in the second case.

    Parameters
    ----------
    src
        SLC burst zip, as ``BurstCatalog.download`` writes it.
    dst
        Path of the repaired copy. Its parent is created if needed.

    Returns
    -------
    bool
        Whether ``dst`` was written.
    """
    if not zipfile.is_zipfile(src):
        return False
    try:
        with zipfile.ZipFile(src) as zin:
            patched: dict[str, bytes] = {}
            repairs: list[tuple[str, GridRepair]] = []
            for info in zin.infolist():
                name = PurePosixPath(info.filename)
                if name.parent.name != "annotation" or not name.name.startswith("s1"):
                    continue
                root = etree.fromstring(zin.read(info), _PARSER)
                repair = repair_last_grid_row(root)
                if repair is not None:
                    patched[info.filename] = etree.tostring(
                        root, xml_declaration=True, encoding="UTF-8"
                    )
                    repairs.append((name.name, repair))
            if not patched:
                return False
            _write_patched(zin, dst, patched)
            ipf = _ipf_version(zin)
    # A damaged or malformed SLC fails in SNAP as well, which reports it for
    # this burst alone; failing here would stop the whole batch. zipfile raises
    # NotImplementedError for an unsupported compression method and
    # RuntimeError for a member flagged as encrypted.
    except (
        zipfile.BadZipFile,
        zlib.error,
        EOFError,
        etree.XMLSyntaxError,
        ValueError,
        NotImplementedError,
        RuntimeError,
    ) as err:
        dst.unlink(missing_ok=True)
        logger.warning(
            "%s: cannot check its geolocation grid (%s); it is processed as stored", src.name, err
        )
        return False
    for name, repair in repairs:
        logger.info(
            "%s: recomputed the last geolocation grid row (line %d) of %s from the orbit, "
            "which places it %.1f km from its annotated position (IPF %s)",
            src.name,
            repair.line,
            name,
            repair.deviation_m / 1000,
            ipf,
        )
    return True


def _write_patched(zin: zipfile.ZipFile, dst: Path, patched: dict[str, bytes]) -> None:
    """Copy every member of ``zin`` to ``dst``, replacing those in ``patched``."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            # A copy, because writing updates the offsets the reader still needs.
            target = copy.copy(info)
            # The copy is temporary: storing takes about a second where
            # deflating the measurement again takes ten.
            target.compress_type = zipfile.ZIP_STORED
            if info.filename in patched:
                zout.writestr(target, patched[info.filename])
                continue
            with zin.open(info) as fin, zout.open(target, "w") as fout:
                shutil.copyfileobj(fin, fout, 1 << 20)


def _ipf_version(zf: zipfile.ZipFile) -> str:
    """Return the IPF version from the zip's manifest, or ``unknown``."""
    for name in zf.namelist():
        if PurePosixPath(name).name == "manifest.safe":
            match = _IPF_VERSION.search(zf.read(name))
            if match:
                return match.group(1).decode()
    return "unknown"


def _text(element: etree._Element, path: str) -> str:
    text = element.findtext(path)
    if text is None:
        msg = f"annotation lacks {path}"
        raise ValueError(msg)
    return text


def _set_text(element: etree._Element, path: str, text: str) -> None:
    child = element.find(path)
    if child is None:
        msg = f"annotation lacks {path}"
        raise ValueError(msg)
    child.text = text


def _datetimes(texts: list[str]) -> NDArray[np.datetime64]:
    return np.array(texts, dtype="datetime64[ns]")


def _seconds(delta: NDArray[np.timedelta64]) -> NDArray[np.float64]:
    return delta.astype("timedelta64[ns]").astype(np.float64) / 1e9


def _interpolate_orbit(
    t_orbit: NDArray[np.float64], positions: NDArray[np.float64], t: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return satellite positions and velocities at times ``t``."""
    satellite = np.empty((t.size, 3))
    velocity = np.empty((t.size, 3))
    for i, when in enumerate(t):
        nearest = np.argsort(np.abs(t_orbit - when))[:_ORBIT_NEIGHBOURS]
        # Centred on ``when``, so the constant term is the position and the
        # linear one the velocity.
        coefficients = np.polynomial.polynomial.polyfit(
            t_orbit[nearest] - when, positions[nearest], _ORBIT_DEGREE
        )
        satellite[i] = coefficients[0]
        velocity[i] = coefficients[1]
    return satellite, velocity


def _ecef(
    lat: NDArray[np.float64], lon: NDArray[np.float64], height: NDArray[np.float64]
) -> NDArray[np.float64]:
    phi, lam = np.radians(lat), np.radians(lon)
    n = _WGS84_A / np.sqrt(1 - _WGS84_E2 * np.sin(phi) ** 2)
    return np.column_stack(
        [
            (n + height) * np.cos(phi) * np.cos(lam),
            (n + height) * np.cos(phi) * np.sin(lam),
            (n * (1 - _WGS84_E2) + height) * np.sin(phi),
        ]
    )


def _zero_doppler_position(
    satellite: NDArray[np.float64],
    velocity: NDArray[np.float64],
    slant_range: NDArray[np.float64],
    start: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Solve for the latitude and longitude at zero Doppler, slant range and height.

    Newton's method in latitude and longitude, from the annotated points
    ``start`` (latitude, longitude, height in each row). Returns None if it does
    not converge.
    """
    phi, lam, height = np.radians(start[:, 0]), np.radians(start[:, 1]), start[:, 2]
    along = velocity / np.linalg.norm(velocity, axis=1, keepdims=True)
    for _ in range(_NEWTON_STEPS):
        sin_phi, cos_phi = np.sin(phi), np.cos(phi)
        sin_lam, cos_lam = np.sin(lam), np.cos(lam)
        w = np.sqrt(1 - _WGS84_E2 * sin_phi**2)
        n = _WGS84_A / w
        m = _WGS84_A * (1 - _WGS84_E2) / w**3
        target = np.column_stack(
            [
                (n + height) * cos_phi * cos_lam,
                (n + height) * cos_phi * sin_lam,
                (n * (1 - _WGS84_E2) + height) * sin_phi,
            ]
        )
        d_phi = np.column_stack(
            [
                -(m + height) * sin_phi * cos_lam,
                -(m + height) * sin_phi * sin_lam,
                (m + height) * cos_phi,
            ]
        )
        d_lam = np.column_stack(
            [
                -(n + height) * cos_phi * sin_lam,
                (n + height) * cos_phi * cos_lam,
                np.zeros_like(phi),
            ]
        )
        look = target - satellite
        distance = np.linalg.norm(look, axis=1)
        unit = look / distance[:, None]
        residual = np.column_stack([distance - slant_range, np.sum(look * along, axis=1)])
        jacobian = np.stack(
            [
                np.column_stack([np.sum(unit * d_phi, axis=1), np.sum(unit * d_lam, axis=1)]),
                np.column_stack([np.sum(along * d_phi, axis=1), np.sum(along * d_lam, axis=1)]),
            ],
            axis=1,
        )
        try:
            step = np.linalg.solve(jacobian, -residual[..., None])[..., 0]
        except np.linalg.LinAlgError:
            return None
        phi = phi + step[:, 0]
        lam = lam + step[:, 1]
        if np.abs(step).max() < _NEWTON_TOLERANCE_RAD:
            lon = (np.degrees(lam) + 180) % 360 - 180
            return np.degrees(phi), lon
    return None
