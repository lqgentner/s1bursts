"""Tests for the repair of a misplaced last geolocation grid row.

The fixtures are real annotations, trimmed to their header, orbit and last two
grid rows: burst 168 359501 IW2 VV of 2019-07-05 (IPF 003.10, last row
misplaced), the same burst of 2020-06-29 (IPF 003.30, correct), and an IW1 VV
slice of 2019-08-04 across the antimeridian (IPF 003.10, last row misplaced).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING
import zipfile

from lxml import etree
import numpy as np
import pytest

from s1bursts import _geolocation
from s1bursts._geolocation import MAX_DEVIATION_M, repair_burst_zip, repair_last_grid_row

if TYPE_CHECKING:
    from numpy.typing import NDArray

_FIXTURES = Path(__file__).parent / "fixtures" / "geolocation"
_MISPLACED = _FIXTURES / "ipf310_misplaced_last_row.xml"
_CORRECT = _FIXTURES / "ipf330_correct_last_row.xml"
_ANTIMERIDIAN = _FIXTURES / "ipf310_antimeridian.xml"
_SAFE = "S1B_SLC_20190705T052627_359501_IW2_VV_130969.SAFE"
_ANNOTATION = f"{_SAFE}/annotation/s1b-iw2-slc-vv-359501-20190705T052627-130969.xml"


def _root(path: Path) -> etree._Element:
    return etree.fromstring(path.read_bytes())


def _row(root: etree._Element, line: int) -> list[etree._Element]:
    return [p for p in root.iter("geolocationGridPoint") if int(p.findtext("line") or "") == line]


def _xyz(points: list[etree._Element]) -> NDArray[np.float64]:
    llh = np.array(
        [[float(p.findtext(k) or "") for k in ("latitude", "longitude", "height")] for p in points]
    )
    return _geolocation._ecef(llh[:, 0], llh[:, 1], llh[:, 2])


def _shift_along_track(root: etree._Element, line: int, metres: float) -> None:
    """Move every point of a row ``metres`` north, as the defect moves it along track."""
    for point in _row(root, line):
        lat = point.find("latitude")
        assert lat is not None
        lat.text = repr(float(lat.text or "") + metres / 111_000)


def test_a_misplaced_last_row_is_recomputed_from_the_orbit() -> None:
    root = _root(_MISPLACED)
    misplaced = _xyz(_row(root, 1517))

    repair = repair_last_grid_row(root)

    assert repair is not None
    assert repair.line == 1517
    assert 19_000 < repair.deviation_m < 20_000
    repaired = _xyz(_row(root, 1517))
    # The 2020 annotation of the same burst places the same row within 2 km;
    # the orbits and the heights the two years annotate differ.
    reference = _xyz(_row(_root(_CORRECT), 1517))
    assert np.linalg.norm(repaired - reference, axis=1).max() < 2_000
    assert np.linalg.norm(misplaced - reference, axis=1).min() > 18_000


def test_a_repaired_row_needs_no_second_repair() -> None:
    root = _root(_MISPLACED)
    repair_last_grid_row(root)

    assert repair_last_grid_row(root) is None


def test_only_the_last_row_changes() -> None:
    root = _root(_MISPLACED)
    before = [etree.tostring(p) for p in _row(root, 0)]

    repair_last_grid_row(root)

    assert [etree.tostring(p) for p in _row(root, 0)] == before


def test_a_correct_annotation_is_left_unchanged() -> None:
    root = _root(_CORRECT)
    before = etree.tostring(root)

    assert repair_last_grid_row(root) is None
    assert etree.tostring(root) == before


@pytest.mark.parametrize("metres", [2_000.0, MAX_DEVIATION_M - 500])
def test_a_row_within_the_threshold_is_kept(metres: float) -> None:
    """Interior rows of IPF 003.10 lie up to 3 km off; such rows are not the defect."""
    root = _root(_CORRECT)
    _shift_along_track(root, 1517, metres)
    before = etree.tostring(root)

    assert repair_last_grid_row(root) is None
    assert etree.tostring(root) == before


def test_a_row_beyond_the_threshold_returns_to_its_orbit_position() -> None:
    root = _root(_CORRECT)
    annotated = _xyz(_row(root, 1517))
    _shift_along_track(root, 1517, MAX_DEVIATION_M + 500)

    repair = repair_last_grid_row(root)

    assert repair is not None
    # IPF 003.30 computes the grid from the orbit as the repair does.
    assert np.linalg.norm(_xyz(_row(root, 1517)) - annotated, axis=1).max() < 0.05


def test_a_row_across_the_antimeridian_keeps_longitudes_in_range() -> None:
    root = _root(_ANTIMERIDIAN)

    repair = repair_last_grid_row(root)

    assert repair is not None
    assert 19_000 < repair.deviation_m < 21_000
    lon = np.array([float(p.findtext("longitude") or "") for p in _row(root, repair.line)])
    assert lon.min() >= -180
    assert lon.max() < 180
    # The row crosses the antimeridian between neighbouring points ~8 km apart.
    assert (lon > 0).any()
    assert (lon < 0).any()
    step = np.abs((np.diff(lon) + 180) % 360 - 180)
    assert step.max() < 0.2


@pytest.mark.parametrize(
    "remove",
    [
        "geolocationGrid",
        "generalAnnotation/orbitList",
    ],
)
def test_an_annotation_without_grid_or_orbit_is_not_checked(remove: str) -> None:
    root = _root(_MISPLACED)
    element = root.find(remove)
    assert element is not None
    parent = element.getparent()
    assert parent is not None
    parent.remove(element)

    assert repair_last_grid_row(root) is None


def test_a_row_outside_the_orbit_is_not_checked() -> None:
    """The orbit is extrapolated nowhere, so a row past its last state vector is kept."""
    root = _root(_MISPLACED)
    orbit_list = root.find("generalAnnotation/orbitList")
    assert orbit_list is not None
    for orbit in orbit_list.findall("orbit")[-8:]:
        orbit_list.remove(orbit)
    before = etree.tostring(root)

    assert repair_last_grid_row(root) is None
    assert etree.tostring(root) == before


def test_a_row_that_does_not_converge_is_kept_with_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(_geolocation, "_NEWTON_STEPS", 1)
    root = _root(_MISPLACED)
    before = etree.tostring(root)

    with caplog.at_level(logging.WARNING, logger="s1bursts._geolocation"):
        assert repair_last_grid_row(root) is None

    assert etree.tostring(root) == before
    assert "did not converge" in caplog.text


def _write_burst(path: Path, annotation: Path, ipf: str = "003.10") -> dict[str, bytes]:
    members = {
        f"{_SAFE}/manifest.safe": (
            f'<xfdu><safe:software name="Sentinel-1 IPF" version="{ipf}"/></xfdu>'.encode()
        ),
        _ANNOTATION: annotation.read_bytes(),
        # Shares the swath annotation's name, but holds no grid to check.
        f"{_SAFE}/annotation/calibration/calibration-s1b-iw2-slc-vv.xml": b"<calibration/>",
        f"{_SAFE}/measurement/s1b-iw2-slc-vv.tiff": bytes(range(256)) * 64,
    }
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return members


class TestRepairBurstZip:
    def test_a_misplaced_row_is_repaired_in_a_copy(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        src = tmp_path / "burst.zip"
        members = _write_burst(src, _MISPLACED)
        original = src.read_bytes()
        dst = tmp_path / "repaired" / "burst.zip"

        with caplog.at_level(logging.INFO, logger="s1bursts._geolocation"):
            assert repair_burst_zip(src, dst)

        assert src.read_bytes() == original
        with zipfile.ZipFile(dst) as zf:
            assert zf.namelist() == list(members)
            for name, data in members.items():
                if name != _ANNOTATION:
                    assert zf.read(name) == data
            root = etree.fromstring(zf.read(_ANNOTATION))
        assert repair_last_grid_row(root) is None
        assert "line 1517" in caplog.text
        assert "IPF 003.10" in caplog.text

    def test_a_correct_burst_is_not_copied(self, tmp_path: Path) -> None:
        src = tmp_path / "burst.zip"
        _write_burst(src, _CORRECT, ipf="003.30")
        dst = tmp_path / "repaired" / "burst.zip"

        assert not repair_burst_zip(src, dst)
        assert not dst.parent.exists()

    def test_a_burst_without_manifest_logs_an_unknown_ipf(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        src = tmp_path / "burst.zip"
        with zipfile.ZipFile(src, "w") as zf:
            zf.writestr(_ANNOTATION, _MISPLACED.read_bytes())

        with caplog.at_level(logging.INFO, logger="s1bursts._geolocation"):
            assert repair_burst_zip(src, tmp_path / "repaired" / "burst.zip")

        assert "IPF unknown" in caplog.text

    def test_a_file_that_is_not_a_zip_is_left_to_snap(self, tmp_path: Path) -> None:
        src = tmp_path / "burst.zip"
        src.write_bytes(b"burst")

        assert not repair_burst_zip(src, tmp_path / "repaired" / "burst.zip")

    @pytest.mark.parametrize(
        "annotation",
        [
            pytest.param(b"<product><geolocationGrid>", id="truncated XML"),
            pytest.param(
                _MISPLACED.read_bytes().replace(b"<line>1517</line>", b"<line>end</line>"),
                id="malformed field",
            ),
        ],
    )
    def test_an_unreadable_annotation_is_left_to_snap_with_a_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, annotation: bytes
    ) -> None:
        """SNAP reports a damaged burst for that burst alone; raising would stop a batch."""
        src = tmp_path / "burst.zip"
        with zipfile.ZipFile(src, "w") as zf:
            zf.writestr(_ANNOTATION, annotation)
        dst = tmp_path / "repaired" / "burst.zip"

        with caplog.at_level(logging.WARNING, logger="s1bursts._geolocation"):
            assert not repair_burst_zip(src, dst)

        assert not dst.exists()
        assert "cannot check its geolocation grid" in caplog.text

    def test_a_damaged_member_is_left_to_snap_with_a_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        src = tmp_path / "burst.zip"
        measurement = f"{_SAFE}/measurement/s1b-iw2-slc-vv.tiff"
        with zipfile.ZipFile(src, "w") as zf:
            zf.writestr(_ANNOTATION, _MISPLACED.read_bytes())
            zf.writestr(measurement, b"measurement samples")
        # Corrupt the stored measurement so its CRC no longer matches.
        src.write_bytes(src.read_bytes().replace(b"measurement samples", b"measurement SAMPLES"))
        dst = tmp_path / "repaired" / "burst.zip"

        with caplog.at_level(logging.WARNING, logger="s1bursts._geolocation"):
            assert not repair_burst_zip(src, dst)

        assert not dst.exists()
        assert "cannot check its geolocation grid" in caplog.text

    @pytest.mark.parametrize(
        ("offset", "value"),
        [
            pytest.param(10, 9, id="unsupported compression method"),
            pytest.param(8, 1, id="encrypted flag"),
        ],
    )
    def test_a_member_zipfile_cannot_open_is_left_to_snap_with_a_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, offset: int, value: int
    ) -> None:
        """Regression: zipfile's NotImplementedError and RuntimeError stopped the batch."""
        src = tmp_path / "burst.zip"
        measurement = f"{_SAFE}/measurement/s1b-iw2-slc-vv.tiff"
        with zipfile.ZipFile(src, "w") as zf:
            zf.writestr(_ANNOTATION, _MISPLACED.read_bytes())
            zf.writestr(measurement, b"measurement samples")
        # Rewrite the measurement's central directory entry, whose file name
        # starts 46 bytes after the entry and occurs last in the zip.
        data = bytearray(src.read_bytes())
        entry = data.rindex(measurement.encode()) - 46
        assert data[entry : entry + 4] == b"PK\x01\x02"
        data[entry + offset : entry + offset + 2] = value.to_bytes(2, "little")
        src.write_bytes(bytes(data))
        dst = tmp_path / "repaired" / "burst.zip"

        with caplog.at_level(logging.WARNING, logger="s1bursts._geolocation"):
            assert not repair_burst_zip(src, dst)

        assert not dst.exists()
        assert "cannot check its geolocation grid" in caplog.text


def test_a_grid_point_missing_a_field_is_refused() -> None:
    root = _root(_MISPLACED)
    point = _row(root, 1517)[0]
    field = point.find("slantRangeTime")
    assert field is not None
    point.remove(field)

    with pytest.raises(ValueError, match="annotation lacks slantRangeTime"):
        repair_last_grid_row(root)


def test_a_singular_solve_is_kept_with_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def singular(*_: object) -> None:
        msg = "Singular matrix"
        raise np.linalg.LinAlgError(msg)

    monkeypatch.setattr(_geolocation.np.linalg, "solve", singular)
    root = _root(_MISPLACED)

    with caplog.at_level(logging.WARNING, logger="s1bursts._geolocation"):
        assert repair_last_grid_row(root) is None

    assert "did not converge" in caplog.text
