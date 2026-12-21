"""Offline unit tests for s1bursts.snap_client helpers."""

from __future__ import annotations

from dataclasses import replace
import errno
import io
import logging
import os
from pathlib import Path
from textwrap import dedent
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import MagicMock, patch
import zipfile

from freezebase.errors import RasterWriteError
import numpy as np
from pandas import Timestamp
from pyproj import CRS
import pytest
import rasterio
import rasterio.errors
import rasterio.transform
import shapely
from upath import UPath

from s1bursts import product_tags
from s1bursts.burst import Burst, BurstPair
from s1bursts.config import SNAPSettings
from s1bursts.errors import (
    BurstMapUnavailableError,
    ConfigurationError,
    NoUTMZoneError,
    ProductSettingsMismatchError,
    SnapProcessingError,
)
from s1bursts.esd import DopplerCentroid
from s1bursts.filemanager import FileManager
from s1bursts.product import CoherenceProduct, GTCProduct, InterferogramProduct, RTCProduct
from s1bursts.product_tags import RasterMetadata
from s1bursts.snap_client import (
    SNAPClient,
    SNAPConfig,
    _decode,
    _describe_exit,
    _extract_gpt_error,
    _quiet_staging_reads,
    _resolve_gpt_path,
    _warn_if_annotated_orbit,
    external_dem_needs_half_pixel_shift,
    snap_dem_module_version,
    snap_version,
    snap_worker_userdir,
)
from s1bursts.snap_graph import (
    NODATA_SENTINEL,
    CoherenceConfig,
    GTCConfig,
    InterferogramConfig,
    RTCConfig,
)
from s1bursts.summary import ErrorResult, OkResult
from tests.esd_annotation import annotation, expected_doppler, write_slc

if TYPE_CHECKING:
    from collections.abc import Callable


def _snap_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    **overrides: Any,
) -> SNAPSettings:
    """Build a ``SNAPSettings`` isolated from the ambient environment/.env file."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SNAP_BIN", raising=False)
    return SNAPSettings(**overrides)


def _make_executable(path: Path) -> Path:
    path.touch()
    path.chmod(0o755)
    return path


# Representative gpt stderr for an Apply-Orbit-File failure: an ``Error:`` block
# followed by a Java stack trace.
_GPT_ORBIT_ERROR = dedent("""\
    Executing processing graph
    WARNING: eu.esa.sar.orbits.gpf.ApplyOrbitFileOp: No valid orbit file found
     done.

    Error: [NodeId: Apply-Orbit-File] No valid orbit file found for 29-JUN-2015 05:51:38.420000
    Orbit files may be downloaded from Copernicus Dataspaces
    and placed in /Users/lgentn/.snap/auxdata/Orbits/Sentinel-1/POEORB/S1A/2015/06
    org.esa.snap.core.gpf.graph.GraphException: [NodeId: Apply-Orbit-File] No valid orbit file
        at org.esa.snap.core.gpf.graph.NodeContext.initTargetProduct(NodeContext.java:73)
        at org.esa.snap.core.gpf.graph.GraphContext.initNodeContext(GraphContext.java:213)
""")


def test_extract_gpt_error_returns_error_block_without_stack_trace() -> None:
    detail = _extract_gpt_error(None, _GPT_ORBIT_ERROR)

    assert detail.startswith("Error: [NodeId: Apply-Orbit-File] No valid orbit file found")
    # The human-readable continuation lines are kept ...
    assert "Orbit files may be downloaded from Copernicus Dataspaces" in detail
    # ... but the Java stack trace is dropped.
    assert "org.esa.snap" not in detail
    assert "at org.esa.snap" not in detail


def test_extract_gpt_error_prefers_stderr_over_stdout() -> None:
    detail = _extract_gpt_error("Error: from stdout", "Error: from stderr")

    assert detail == "Error: from stderr"


def test_extract_gpt_error_falls_back_to_output_tail() -> None:
    # No "Error:" marker — fall back to the tail of the captured output.
    output = "line 1\nline 2\nsome fatal message\n"
    detail = _extract_gpt_error(None, output)

    assert detail == "line 1\nline 2\nsome fatal message"


def test_extract_gpt_error_handles_empty_output() -> None:
    assert _extract_gpt_error(None, None) == ""
    assert _extract_gpt_error("", "") == ""


def test_extract_gpt_error_truncates_to_max_chars() -> None:
    long_line = "x" * 5000
    detail = _extract_gpt_error(None, f"Error: {long_line}", max_chars=100)

    assert len(detail) == 100


class TestSnapVersion:
    """Version detection, read from the installation's VERSION.txt."""

    @staticmethod
    def _install(tmp_path: Path, version: str | None) -> Path:
        """Build a SNAP-shaped install, with or without its VERSION.txt."""
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        if version is not None:
            (tmp_path / "VERSION.txt").write_text(version)
        return _make_executable(bin_dir / "gpt")

    def test_reads_version_file(self, tmp_path: Path) -> None:
        gpt = self._install(tmp_path, "14.0.0\n")

        assert snap_version(gpt) == (14, 0, 0)

    def test_returns_none_without_a_version_file(self, tmp_path: Path) -> None:
        assert snap_version(self._install(tmp_path, None)) is None

    @pytest.mark.parametrize(
        ("version", "warns"),
        [("14.0.0", False), ("13.0.0", False), ("12.0.0", True), ("15.0.0", True)],
    )
    def test_config_warns_only_for_an_untested_version(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        version: str,
        warns: bool,
    ) -> None:
        """An install outside SUPPORTED_SNAP_VERSIONS should say so in the log."""
        monkeypatch.delenv("SNAP_BIN", raising=False)
        install = tmp_path / version
        bin_dir = install / "bin"
        bin_dir.mkdir(parents=True)
        _make_executable(bin_dir / "gpt")
        (install / "VERSION.txt").write_text(version)

        with caplog.at_level(logging.WARNING, logger="s1bursts.snap_client"):
            SNAPConfig(bin=bin_dir, auxdata_path=tmp_path / "auxdata")

        untested = [r for r in caplog.records if "has not been tested" in r.message]
        assert bool(untested) is warns

    def test_returns_none_for_an_unparsable_version_file(self, tmp_path: Path) -> None:
        assert snap_version(self._install(tmp_path, "not a version")) is None


def _write_module_jar(cluster: Path, manifest: str | None) -> None:
    """Write the ``snap-dem`` jar, with the given manifest text or without a manifest."""
    jar = cluster / "modules" / "org-esa-snap-snap-dem.jar"
    jar.parent.mkdir(parents=True)
    with zipfile.ZipFile(jar, "w") as archive:
        archive.writestr("org/esa/snap/dem/Placeholder.class", b"")
        if manifest is not None:
            archive.writestr("META-INF/MANIFEST.MF", manifest)


def _manifest(version: str) -> str:
    return (
        "Manifest-Version: 1.0\n"
        "OpenIDE-Module-Implementation-Version: 99.9.9\n"
        f"OpenIDE-Module-Specification-Version: {version}\n"
        "OpenIDE-Module-Build-Version: 202610051459\n"
    )


class _SnapInstall:
    """A SNAP-shaped install whose ``snap-dem`` jar is under test."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = root
        self.bin_dir = root / "install" / "bin"
        self.bin_dir.mkdir(parents=True)
        self.gpt = _make_executable(self.bin_dir / "gpt")
        # Keeps the default userdir off the developer's real ~/.snap.
        self.home = root / "home"
        monkeypatch.setenv("HOME", str(self.home))
        monkeypatch.setenv("USERPROFILE", str(self.home))

    def install_module(self, version: str) -> None:
        _write_module_jar(self.root / "install" / "snap", _manifest(version))

    def install_module_with_manifest(self, manifest: str | None) -> None:
        _write_module_jar(self.root / "install" / "snap", manifest)

    def update_module_in_userdir(self, version: str, userdir: Path | None = None) -> None:
        _write_module_jar(userdir or self.home / ".snap" / "system", _manifest(version))


@pytest.fixture
def snap_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _SnapInstall:
    return _SnapInstall(tmp_path, monkeypatch)


def _write_ephemeris_jar(modules: Path, version: str) -> None:
    """Write the microwave toolbox's ``sar-io-ephemeris`` jar declaring ``version``."""
    modules.mkdir(parents=True)
    with zipfile.ZipFile(modules / "eu-esa-microwavetbx-sar-io-ephemeris.jar", "w") as archive:
        archive.writestr("META-INF/MANIFEST.MF", _manifest(version))


class TestAnnotatedOrbitWarning:
    """SNAP 14.0.0 to 14.0.2 get interferogram phase wrong, which users are told."""

    def test_an_affected_toolbox_is_warned_about(
        self, snap_install: _SnapInstall, caplog: pytest.LogCaptureFixture
    ) -> None:
        _write_ephemeris_jar(snap_install.root / "install" / "microwavetbx" / "modules", "14.0.2")

        _warn_if_annotated_orbit(snap_install.gpt, (14, 0, 0))

        assert "phase is wrong" in caplog.text
        assert "microwave toolbox 14.0.2" in caplog.text

    def test_an_unknown_toolbox_version_is_warned_about(
        self, snap_install: _SnapInstall, caplog: pytest.LogCaptureFixture
    ) -> None:
        _warn_if_annotated_orbit(snap_install.gpt, (14, 0, 0))

        assert "of unknown version" in caplog.text

    def test_the_fix_in_the_userdir_silences_it(
        self, snap_install: _SnapInstall, caplog: pytest.LogCaptureFixture
    ) -> None:
        _write_ephemeris_jar(snap_install.root / "install" / "microwavetbx" / "modules", "14.0.2")
        _write_ephemeris_jar(snap_install.home / ".snap" / "system" / "modules", "14.0.3")

        _warn_if_annotated_orbit(snap_install.gpt, (14, 0, 0))

        assert caplog.text == ""

    @pytest.mark.parametrize("version", [(13, 0, 0), (15, 0, 0), None])
    def test_other_snap_versions_are_not_warned_about(
        self,
        snap_install: _SnapInstall,
        caplog: pytest.LogCaptureFixture,
        version: tuple[int, ...] | None,
    ) -> None:
        _warn_if_annotated_orbit(snap_install.gpt, version)

        assert caplog.text == ""


class TestSnapDemModuleVersion:
    """The ``snap-dem`` version, read from the module jar's manifest."""

    def test_reads_the_installations_jar(self, snap_install: _SnapInstall) -> None:
        snap_install.install_module("14.0.2")

        assert snap_dem_module_version(snap_install.gpt) == (14, 0, 2)

    def test_reads_the_specification_version_not_the_implementation_version(
        self,
        snap_install: _SnapInstall,
    ) -> None:
        snap_install.install_module("14.0.1")

        assert snap_dem_module_version(snap_install.gpt) == (14, 0, 1)

    def test_userdir_update_wins_over_an_older_installation(
        self,
        snap_install: _SnapInstall,
    ) -> None:
        snap_install.install_module("14.0.0")
        snap_install.update_module_in_userdir("14.0.2")

        assert snap_dem_module_version(snap_install.gpt) == (14, 0, 2)

    def test_older_userdir_jar_does_not_hide_the_installation(
        self,
        snap_install: _SnapInstall,
    ) -> None:
        snap_install.install_module("14.0.2")
        snap_install.update_module_in_userdir("14.0.0")

        assert snap_dem_module_version(snap_install.gpt) == (14, 0, 2)

    def test_userdir_comes_from_snap_conf(
        self,
        snap_install: _SnapInstall,
        tmp_path: Path,
    ) -> None:
        custom = tmp_path / "custom-userdir"
        etc = tmp_path / "install" / "etc"
        etc.mkdir()
        (etc / "snap.conf").write_text(f'# comment\ndefault_userdir="{custom}"\n')
        snap_install.update_module_in_userdir("14.0.2", userdir=custom)

        assert snap_dem_module_version(snap_install.gpt) == (14, 0, 2)

    def test_snap_conf_userdir_expands_the_home_variable(
        self,
        snap_install: _SnapInstall,
        tmp_path: Path,
    ) -> None:
        etc = tmp_path / "install" / "etc"
        etc.mkdir()
        (etc / "snap.conf").write_text('default_userdir="${HOME}/.snap/system"\n')
        snap_install.update_module_in_userdir("14.0.2")

        assert snap_dem_module_version(snap_install.gpt) == (14, 0, 2)

    def test_unexpandable_snap_conf_userdir_falls_back_to_the_default(
        self,
        snap_install: _SnapInstall,
        tmp_path: Path,
    ) -> None:
        etc = tmp_path / "install" / "etc"
        etc.mkdir()
        (etc / "snap.conf").write_text('default_userdir="${NO_SUCH_VARIABLE_FOR_SNAP}/system"\n')
        snap_install.update_module_in_userdir("14.0.2")

        assert snap_dem_module_version(snap_install.gpt) == (14, 0, 2)

    def test_tolerates_a_missing_home_directory(
        self,
        snap_install: _SnapInstall,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        snap_install.install_module("14.0.2")

        def _no_home() -> Path:
            msg = "Could not determine home directory."
            raise RuntimeError(msg)

        monkeypatch.setattr(Path, "home", _no_home)

        assert snap_dem_module_version(snap_install.gpt) == (14, 0, 2)

    def test_does_not_cache_across_a_module_update(self, snap_install: _SnapInstall) -> None:
        snap_install.install_module("14.0.0")
        assert snap_dem_module_version(snap_install.gpt) == (14, 0, 0)

        snap_install.update_module_in_userdir("14.0.2")

        assert snap_dem_module_version(snap_install.gpt) == (14, 0, 2)

    def test_returns_none_without_a_jar(self, snap_install: _SnapInstall) -> None:
        assert snap_dem_module_version(snap_install.gpt) is None

    @pytest.mark.parametrize(
        "manifest",
        [
            None,
            "Manifest-Version: 1.0\n",
            _manifest("not a version"),
            "OpenIDE-Module-Specification-Version:\n",
        ],
        ids=["no-manifest", "no-version", "unparsable-version", "empty-version"],
    )
    def test_returns_none_for_an_unusable_manifest(
        self,
        snap_install: _SnapInstall,
        manifest: str | None,
    ) -> None:
        snap_install.install_module_with_manifest(manifest)

        assert snap_dem_module_version(snap_install.gpt) is None

    def test_returns_none_for_a_file_that_is_not_a_jar(self, snap_install: _SnapInstall) -> None:
        jar = snap_install.root / "install" / "snap" / "modules" / "org-esa-snap-snap-dem.jar"
        jar.parent.mkdir(parents=True)
        jar.write_text("not a zip file")

        assert snap_dem_module_version(snap_install.gpt) is None


class TestExternalDemNeedsHalfPixelShift:
    """Only a ``snap-dem`` older than 14.0.2, or an unknown one, needs the shift."""

    @pytest.mark.parametrize(
        ("version", "needs_shift"),
        [
            ("13.0.0", True),
            ("13.0.2", True),
            ("13.0.3", True),
            ("14.0.0", True),
            ("14.0.1", True),
            ("14.0.2", False),
            ("14.1.0", False),
            ("15.0.0", False),
        ],
    )
    def test_decides_by_the_module_version(
        self,
        snap_install: _SnapInstall,
        version: str,
        needs_shift: bool,
    ) -> None:
        snap_install.install_module(version)

        assert external_dem_needs_half_pixel_shift(snap_install.bin_dir) is needs_shift

    def test_assumes_the_bug_when_the_version_is_unknown(
        self,
        snap_install: _SnapInstall,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="s1bursts.snap_client"):
            assert external_dem_needs_half_pixel_shift(snap_install.bin_dir) is True

        assert any("snap-dem" in record.message for record in caplog.records)

    def test_assumes_the_bug_when_no_installation_is_found(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("SNAP_BIN", raising=False)
        monkeypatch.setenv("PATH", str(tmp_path))

        assert external_dem_needs_half_pixel_shift() is True

    def test_an_invalid_setting_is_not_taken_for_a_missing_installation(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("SNAP_MAX_WORKERS", "0")

        with pytest.raises(ConfigurationError, match="SNAP_MAX_WORKERS"):
            external_dem_needs_half_pixel_shift()

    def test_raises_for_an_explicit_directory_without_gpt(self, tmp_path: Path) -> None:
        """A typo in `bin_dir` must not silently pick the shifted behaviour."""
        empty = tmp_path / "no-gpt-here"
        empty.mkdir()

        with pytest.raises(ConfigurationError, match="No `gpt` executable"):
            external_dem_needs_half_pixel_shift(empty)

    def test_installation_defaults_to_snap_bin(
        self,
        snap_install: _SnapInstall,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        snap_install.install_module("14.0.2")
        monkeypatch.setenv("SNAP_BIN", str(snap_install.bin_dir))
        monkeypatch.chdir(snap_install.root)

        assert external_dem_needs_half_pixel_shift() is False


class TestResolveGptPath:
    """Precedence: explicit `bin` argument > SNAP_BIN > PATH."""

    def test_explicit_bin_wins_over_snap_bin(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        explicit_bin = tmp_path / "explicit-bin"
        explicit_bin.mkdir()
        explicit_gpt = _make_executable(explicit_bin / "gpt")
        settings_bin = tmp_path / "settings-bin"
        settings_bin.mkdir()
        _make_executable(settings_bin / "gpt")
        settings = _snap_settings(tmp_path, monkeypatch, bin=settings_bin)

        assert _resolve_gpt_path(explicit_bin, settings) == explicit_gpt

    def test_snap_bin_resolves_gpt(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        gpt = _make_executable(bin_dir / "gpt")
        settings = _snap_settings(tmp_path, monkeypatch, bin=bin_dir)

        assert _resolve_gpt_path(None, settings) == gpt

    def test_snap_bin_resolves_windows_style_executable(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        gpt = _make_executable(bin_dir / "gpt.exe")
        settings = _snap_settings(tmp_path, monkeypatch, bin=bin_dir)

        assert _resolve_gpt_path(None, settings) == gpt

    def test_snap_bin_without_gpt_raises(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        settings = _snap_settings(tmp_path, monkeypatch, bin=bin_dir)

        with pytest.raises(ConfigurationError, match="No `gpt` executable found"):
            _resolve_gpt_path(None, settings)

    def test_snap_bin_nonexistent_directory_raises(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        settings = _snap_settings(tmp_path, monkeypatch, bin=tmp_path / "missing-dir")

        with pytest.raises(ConfigurationError, match="No `gpt` executable found"):
            _resolve_gpt_path(None, settings)

    def test_falls_back_to_path_when_unconfigured(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        settings = _snap_settings(tmp_path, monkeypatch)
        which_path = _make_executable(tmp_path / "path-gpt")
        monkeypatch.setattr("s1bursts.snap_client.shutil.which", lambda _name: str(which_path))

        assert _resolve_gpt_path(None, settings) == which_path

    def test_raises_when_nothing_resolves(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        settings = _snap_settings(tmp_path, monkeypatch)
        monkeypatch.setattr("s1bursts.snap_client.shutil.which", lambda _name: None)

        with pytest.raises(ConfigurationError, match="Could not resolve the SNAP `gpt`"):
            _resolve_gpt_path(None, settings)

    def test_explicit_bin_gpt_must_be_executable(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        explicit_bin = tmp_path / "explicit-bin"
        explicit_bin.mkdir()
        gpt = explicit_bin / "gpt"
        gpt.touch()
        gpt.chmod(0o644)
        settings = _snap_settings(tmp_path, monkeypatch)

        with pytest.raises(ConfigurationError, match="not executable"):
            _resolve_gpt_path(explicit_bin, settings)


class TestSnapWorkerUserdir:
    def test_symlinks_shared_tiles_and_publishes_new_files(self, tmp_path: Path) -> None:
        shared = tmp_path / "shared"
        (shared / "dem").mkdir(parents=True)
        (shared / "dem" / "tile_1.tif").write_text("existing tile")
        worker_root = tmp_path / "job"
        worker_root.mkdir()

        with snap_worker_userdir(shared, worker_root) as userdir:
            staged = userdir / "auxdata" / "dem" / "tile_1.tif"
            assert staged.is_symlink()
            assert staged.read_text() == "existing tile"
            # Simulate SNAP downloading a new tile during the job
            (userdir / "auxdata" / "dem" / "tile_2.tif").write_text("new tile")
            kept_userdir = userdir

        # New tile published back to the shared cache; symlinked one untouched
        assert (shared / "dem" / "tile_2.tif").read_text() == "new tile"
        assert (shared / "dem" / "tile_1.tif").read_text() == "existing tile"
        # Worker dir cleaned up
        assert not kept_userdir.exists()

    def test_existing_shared_tile_is_not_overwritten(self, tmp_path: Path) -> None:
        shared = tmp_path / "shared"
        (shared / "Orbits").mkdir(parents=True)
        (shared / "Orbits" / "orbit_a.zip").write_text("original")
        worker_root = tmp_path / "job"
        worker_root.mkdir()

        with snap_worker_userdir(shared, worker_root) as userdir:
            orbit = userdir / "auxdata" / "Orbits" / "orbit_a.zip"
            # Replace the symlink with a real (diverging) file
            orbit.unlink()
            orbit.write_text("modified")

        assert (shared / "Orbits" / "orbit_a.zip").read_text() == "original"


BURST_ID = 30346


def _make_burst(date: str) -> Burst:
    # Propagate the relative orbit number and pass direction (as a burst from a
    # CDSE search would) so product creation needs no opt-in burst-map download.
    return Burst(
        burst_id=BURST_ID,
        sub_swath="IW1",
        polarization="VV",
        date=Timestamp(date),
        _rel_orbit_number=44,
        _pass_direction="Ascending",
    )


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SNAPClient:
    """SNAPClient with a stub gpt executable and a mocked FileManager."""
    monkeypatch.delenv("SNAP_BIN", raising=False)
    monkeypatch.chdir(tmp_path)
    gpt = tmp_path / "gpt"
    gpt.touch()
    gpt.chmod(0o755)
    manager = MagicMock()
    manager.get_product_path.return_value = tmp_path / "product.tif"
    manager.product_exists.return_value = False
    manager.get_slc_path.return_value = tmp_path / "slc.zip"
    config = SNAPConfig(
        bin=tmp_path,
        auxdata_path=tmp_path / "auxdata",
    )
    return SNAPClient(manager, config)


class TestCreateBackscatter:
    CRS_UTM32 = CRS("EPSG:32632")

    def test_successful_processing(self, client: SNAPClient) -> None:
        burst = _make_burst("2022-01-01")

        with (
            patch.object(client, "_run_gpt") as mock_gpt,
            patch.object(client, "_finalize_product") as mock_finalize,
        ):
            result = client.create_backscatter(
                burst,
                crs=self.CRS_UTM32,
                config=RTCConfig(),
            )

        assert isinstance(result, OkResult)
        assert result.result.product_type == "RTC"
        assert not result.skipped
        params = mock_gpt.call_args.kwargs["process_params"]
        assert params["swath"] == "IW1"
        assert params["polarization"] == "VV"
        assert params["crs"] == "EPSG:32632"
        metadata = mock_finalize.call_args.kwargs["metadata"]
        assert metadata.band_names == ["gamma0", "scattering_area"]
        assert metadata.tags["PRODUCT_TYPE"] == "RTC"

    def test_gtc_when_terrain_flattening_disabled(self, client: SNAPClient) -> None:
        burst = _make_burst("2022-01-01")

        with (
            patch.object(client, "_run_gpt"),
            patch.object(client, "_finalize_product"),
        ):
            result = client.create_backscatter(
                burst,
                crs=self.CRS_UTM32,
                config=GTCConfig(),
            )

        assert isinstance(result, OkResult)
        assert result.result.product_type == "GTC"

    def test_rejects_a_config_that_is_not_rtc_or_gtc(self, client: SNAPClient) -> None:
        with pytest.raises(TypeError, match="must be an RTCConfig or a GTCConfig"):
            # The wrong type is what is under test.
            # pyrefly: ignore [no-matching-overload]
            client.create_backscatter(
                _make_burst("2022-01-01"),
                crs=self.CRS_UTM32,
                config=CoherenceConfig(),
            )

    def test_skips_existing_product(self, client: SNAPClient) -> None:
        cast("MagicMock", client.manager).product_exists.return_value = True
        product = RTCProduct.from_burst(_make_burst("2022-01-01"), self.CRS_UTM32)
        _write_tagged(client, product, RTCConfig())

        with patch.object(client, "_run_gpt") as mock_gpt:
            result = client.create_backscatter(
                _make_burst("2022-01-01"),
                crs=self.CRS_UTM32,
                config=RTCConfig(),
            )

        assert isinstance(result, OkResult)
        assert result.skipped
        mock_gpt.assert_not_called()

    def test_gpt_failure_returns_error_result(self, client: SNAPClient) -> None:
        burst = _make_burst("2022-01-01")

        with patch.object(
            client,
            "_run_gpt",
            side_effect=SnapProcessingError("GPT processing failed"),
        ):
            result = client.create_backscatter(
                burst,
                crs=self.CRS_UTM32,
                config=RTCConfig(),
            )

        assert isinstance(result, ErrorResult)
        assert isinstance(result.error, SnapProcessingError)
        assert result.source is burst

    def test_write_failure_returns_error_result(self, client: SNAPClient) -> None:
        burst = _make_burst("2022-01-01")

        with (
            patch.object(client, "_run_gpt"),
            patch.object(
                client,
                "_finalize_product",
                side_effect=RasterWriteError("write failed"),
            ),
        ):
            result = client.create_backscatter(
                burst,
                crs=self.CRS_UTM32,
                config=RTCConfig(),
            )

        assert isinstance(result, ErrorResult)
        assert isinstance(result.error, SnapProcessingError)
        assert isinstance(result.error.__cause__, RasterWriteError)

    def test_unrelated_runtime_error_propagates(self, client: SNAPClient) -> None:
        """Only a failed product write becomes a per-burst error."""
        with (
            patch.object(client, "_run_gpt"),
            patch.object(client, "_finalize_product", side_effect=RuntimeError("bug")),
            pytest.raises(RuntimeError, match="bug"),
        ):
            client.create_backscatter(
                _make_burst("2022-01-01"),
                crs=self.CRS_UTM32,
                config=RTCConfig(),
            )


class TestFinalizeProduct:
    @staticmethod
    def _write_staging(path: Path, data: np.ndarray) -> None:
        """Write a SNAP-style staging GeoTIFF: no NODATA tag, one band per plane."""
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=data.shape[2],
            height=data.shape[1],
            count=data.shape[0],
            dtype="float32",
            crs="EPSG:32632",
            transform=rasterio.transform.from_origin(400000, 5200000, 10, 10),
        ) as ds:
            ds.write(data)

    def test_stamps_nodata_band_names_and_tags(self, client: SNAPClient, tmp_path: Path) -> None:
        """SNAP-style staging GeoTIFF (no NODATA tag) gains nodata, descriptions and tags."""
        staging = tmp_path / "staging.tif"
        product = tmp_path / "final.tif"
        data = np.array([[1.0, 2.0], [np.nan, 4.0]], dtype=np.float32)
        self._write_staging(staging, data[np.newaxis])

        client._finalize_product(
            staging,
            product,
            metadata=RasterMetadata(
                tags={"PRODUCT_TYPE": "RTC", "BACKSCATTER_CONVENTION": "Power"},
                band_names=["gamma0"],
                units=["linear power"],
                band_tags=[{"LAYER_NAME": "gamma0"}],
            ),
        )

        with rasterio.open(product) as ds:
            assert ds.nodata is not None
            assert np.isnan(ds.nodata)
            assert ds.descriptions == ("gamma0",)
            assert ds.tags()["PRODUCT_TYPE"] == "RTC"
            assert ds.tags()["BACKSCATTER_CONVENTION"] == "Power"
            assert ds.tags(1) == {"LAYER_NAME": "gamma0"}
            assert ds.units == ("linear power",)
            assert np.array_equal(ds.read(1), data, equal_nan=True)

    def test_records_the_doppler_centroid_of_the_primary(
        self, client: SNAPClient, tmp_path: Path
    ) -> None:
        """Fitted over the grid SNAP wrote, so stitching can apply ESD without the SLC."""
        staging = tmp_path / "staging.tif"
        product = tmp_path / "final.tif"
        self._write_staging(staging, np.ones((1, 200, 400), dtype=np.float32))
        primary = write_slc(tmp_path / "primary.zip")

        client._finalize_product(
            staging,
            product,
            metadata=RasterMetadata(
                tags={"DOPPLER_CENTROID": "N/A"}, band_names=["coherence"], units=[""]
            ),
            doppler_from=primary,
        )

        with rasterio.open(product) as ds:
            model = DopplerCentroid.from_tag(ds.tags()["DOPPLER_CENTROID"])
        # Inside the 4 x 2 km staging grid.
        x, y = np.array([400_500.0, 403_500.0]), np.array([5_198_500.0, 5_199_500.0])
        np.testing.assert_allclose(model(x, y), expected_doppler(x, y), atol=1.0)

    def test_an_annotation_without_the_doppler_fails_the_item(
        self, client: SNAPClient, tmp_path: Path
    ) -> None:
        staging = tmp_path / "staging.tif"
        self._write_staging(staging, np.ones((1, 2, 2), dtype=np.float32))
        primary = write_slc(tmp_path / "primary.zip", annotation(bursts=2))

        with pytest.raises(SnapProcessingError, match="cannot fit the Doppler centroid"):
            client._finalize_product(
                staging,
                tmp_path / "final.tif",
                metadata=RasterMetadata(tags={}, band_names=["coherence"], units=[""]),
                doppler_from=primary,
            )

    def test_band_count_mismatch_raises_before_writing(
        self,
        client: SNAPClient,
        tmp_path: Path,
    ) -> None:
        """Metadata that doesn't fit the graph's bands is a bug, not a per-burst failure."""
        staging = tmp_path / "staging.tif"
        product = tmp_path / "final.tif"
        self._write_staging(staging, np.ones((1, 2, 2), dtype=np.float32))

        with pytest.raises(ValueError, match="band"):
            client._finalize_product(
                staging,
                product,
                metadata=RasterMetadata(
                    tags={},
                    band_names=["gamma0", "scattering_area"],
                    units=["linear power", "m2"],
                ),
            )

        assert not product.exists()

    def test_masks_pixels_that_are_zero_in_every_band(
        self,
        client: SNAPClient,
        tmp_path: Path,
    ) -> None:
        """Terrain-Correction's zero fill becomes no-data; a single zero band does not."""
        staging = tmp_path / "staging.tif"
        product = tmp_path / "final.tif"
        # Column 0 is the zero fill; column 1 is zero in one band only.
        data = np.array(
            [[[0.0, 0.0], [0.0, 3.0]], [[0.0, 4.0], [0.0, 5.0]]],
            dtype=np.float32,
        )
        self._write_staging(staging, data)

        client._finalize_product(
            staging,
            product,
            metadata=RasterMetadata(tags={}, band_names=["ifg_real", "ifg_imag"], units=["", ""]),
            normalize_nodata=True,
        )

        with rasterio.open(product) as ds:
            assert np.isnan(ds.read(1)[:, 0]).all()
            assert np.isnan(ds.read(2)[:, 0]).all()
            assert ds.read(1)[0, 1] == 0.0
            assert ds.read(2)[0, 1] == 4.0

    def test_keeps_both_markers_when_normalization_is_off(
        self,
        client: SNAPClient,
        tmp_path: Path,
    ) -> None:
        """Without the band maths, neither marker is unambiguous, so neither is touched."""
        staging = tmp_path / "staging.tif"
        product = tmp_path / "final.tif"
        data = np.array([[[0.0, NODATA_SENTINEL], [1.0, 2.0]]], dtype=np.float32)
        self._write_staging(staging, data)

        client._finalize_product(
            staging,
            product,
            metadata=RasterMetadata(tags={}, band_names=["gamma0"], units=["linear power"]),
        )

        with rasterio.open(product) as ds:
            assert np.array_equal(ds.read(1), data[0])

    def test_converts_the_sentinel_to_nodata(self, client: SNAPClient, tmp_path: Path) -> None:
        """The finite marker the graph needs never reaches the product."""
        staging = tmp_path / "staging.tif"
        product = tmp_path / "final.tif"
        data = np.array([[[1.0, NODATA_SENTINEL], [2.0, 3.0]]], dtype=np.float32)
        self._write_staging(staging, data)

        client._finalize_product(
            staging,
            product,
            metadata=RasterMetadata(tags={}, band_names=["gamma0"], units=["linear power"]),
            normalize_nodata=True,
        )

        with rasterio.open(product) as ds:
            band = ds.read(1)
        assert np.isnan(band[0, 1])
        assert np.array_equal(band[[0, 1, 1], [0, 0, 1]], [1.0, 2.0, 3.0])


class TestRejectsNonUtmCrs:
    """A CRS product file names cannot hold fails the call, not just one burst."""

    def test_backscatter(self, client: SNAPClient) -> None:
        with (
            patch.object(client, "_run_gpt") as mock_gpt,
            pytest.raises(ValueError, match="must be a WGS 84 / UTM zone"),
        ):
            client.create_backscatter(
                _make_burst("2022-01-01"),
                crs="EPSG:25832",
                config=RTCConfig(),
            )

        mock_gpt.assert_not_called()

    def test_coherence(self, client: SNAPClient) -> None:
        pair = BurstPair(_make_burst("2022-01-01"), _make_burst("2022-01-13"))

        with pytest.raises(ValueError, match="must be a WGS 84 / UTM zone"):
            client.create_coherence(pair, crs="EPSG:3035", config=CoherenceConfig())

    def test_interferogram(self, client: SNAPClient) -> None:
        pair = BurstPair(_make_burst("2022-01-01"), _make_burst("2022-01-13"))

        with pytest.raises(ValueError, match="must be a WGS 84 / UTM zone"):
            client.create_interferogram(pair, crs=4326, config=InterferogramConfig())


def test_pair_methods_reject_each_others_config(client: SNAPClient) -> None:
    """Refused before GPT runs: a graph built from the other config makes another product."""
    pair = BurstPair(_make_burst("2022-01-01"), _make_burst("2022-01-13"))

    with (
        patch.object(client, "_run_gpt") as run_gpt,
        pytest.raises(TypeError, match="must be a CoherenceConfig"),
    ):
        # pyrefly: ignore [bad-argument-type]  # the wrong type is what is under test
        client.create_coherence(pair, crs=32632, config=InterferogramConfig())
    run_gpt.assert_not_called()
    with (
        patch.object(client, "_run_gpt") as run_gpt,
        pytest.raises(TypeError, match="must be an InterferogramConfig"),
    ):
        # pyrefly: ignore [bad-argument-type]  # the wrong type is what is under test
        client.create_interferogram(pair, crs=32632, config=CoherenceConfig())
    run_gpt.assert_not_called()


class TestAutoCrs:
    """``crs="auto"`` geocodes each burst or pair in the UTM zone of its footprint."""

    @staticmethod
    def _burst_at(longitude: float, date: str = "2022-01-01") -> Burst:
        return replace(
            _make_burst(date),
            _geometry=shapely.box(longitude, 46.0, longitude + 1.0, 47.0),
        )

    def test_backscatter_takes_the_zone_of_the_burst(self, client: SNAPClient) -> None:
        with (
            patch.object(client, "_run_gpt") as mock_gpt,
            patch.object(client, "_finalize_product"),
        ):
            result = client.create_backscatter(
                self._burst_at(16.0), crs="auto", config=RTCConfig()
            )

        assert isinstance(result, OkResult)
        assert result.result.crs == CRS.from_epsg(32633)
        assert mock_gpt.call_args.kwargs["process_params"]["crs"] == "EPSG:32633"

    def test_a_pair_takes_the_zone_of_its_footprint(self, client: SNAPClient) -> None:
        pair = BurstPair(self._burst_at(4.0), self._burst_at(4.0, "2022-01-13"))

        with patch.object(client, "_run_gpt"), patch.object(client, "_finalize_product"):
            coherence = client.create_coherence(pair, crs="auto", config=CoherenceConfig())
            interferogram = client.create_interferogram(
                pair, crs="auto", config=InterferogramConfig()
            )

        assert isinstance(coherence, OkResult)
        assert isinstance(interferogram, OkResult)
        assert coherence.result.crs == interferogram.result.crs == CRS.from_epsg(32631)

    def test_the_annotated_orbit_is_checked_once_per_client(self, client: SNAPClient) -> None:
        pair = BurstPair(_make_burst("2022-01-01"), _make_burst("2022-01-13"))

        with (
            patch.object(client, "_run_gpt"),
            patch.object(client, "_finalize_product"),
            patch("s1bursts.snap_client._warn_if_annotated_orbit") as warn,
        ):
            client.create_coherence(pair, crs=32632, config=CoherenceConfig())
            for _ in range(2):
                client.create_interferogram(pair, crs=32632, config=InterferogramConfig())

        warn.assert_called_once_with(
            client.config.resolved_gpt_path, client.config.resolved_snap_version
        )

    def test_a_footprint_outside_the_utm_zones_fails_that_item(self, client: SNAPClient) -> None:
        polar = replace(_make_burst("2022-01-01"), _geometry=shapely.box(10.0, 84.5, 11.0, 85.5))
        pair = BurstPair(polar, replace(polar, date=Timestamp("2022-01-13")))

        with patch.object(client, "_run_gpt") as mock_gpt:
            results = [
                client.create_backscatter(polar, crs="auto", config=GTCConfig()),
                client.create_backscatter(polar, crs="auto", config=RTCConfig()),
                client.create_coherence(pair, crs="auto", config=CoherenceConfig()),
                client.create_interferogram(pair, crs="auto", config=InterferogramConfig()),
            ]

        # Previously raised, stopping a batch over every other burst.
        for result in results:
            assert isinstance(result, ErrorResult)
            assert isinstance(result.error, NoUTMZoneError)
        mock_gpt.assert_not_called()

    def test_a_missing_burst_map_raises(self, client: SNAPClient) -> None:
        with (
            patch(
                "s1bursts.burst.create_s1_geometry_lut",
                side_effect=BurstMapUnavailableError("not downloaded"),
            ),
            pytest.raises(BurstMapUnavailableError),
        ):
            client.create_backscatter(_make_burst("2022-01-01"), crs="auto", config=GTCConfig())


def _write_tagged(
    client: SNAPClient,
    product: RTCProduct | GTCProduct | CoherenceProduct | InterferogramProduct,
    config: RTCConfig | GTCConfig | CoherenceConfig | InterferogramConfig,
    *,
    snap_version: tuple[int, ...] | None = None,
    tagged: bool = True,
) -> Path:
    """Write the file ``config`` makes for ``product`` where the client looks for it."""
    path = cast("Path", client.manager.get_product_path(product))
    made_with = snap_version or client.config.resolved_snap_version
    metadata = product_tags.burst_metadata(product, config, snap_version=made_with)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=1,
        height=1,
        count=1,
        dtype="float32",
        crs=product.crs,
        transform=rasterio.transform.from_origin(400000.0, 5200000.0, 10.0, 10.0),
    ) as dst:
        dst.write(np.ones((1, 1, 1), dtype="float32"))
        if tagged:
            dst.update_tags(0, **metadata.tags)
    return path


class TestSkipChecksTheSettings:
    """An existing product is returned unchanged only if it records the requested settings."""

    CRS_UTM32 = CRS("EPSG:32632")

    @pytest.fixture(autouse=True)
    def existing(self, client: SNAPClient) -> None:
        cast("MagicMock", client.manager).product_exists.return_value = True

    def _pair(self) -> BurstPair:
        return BurstPair(_make_burst("2022-01-01"), _make_burst("2022-01-13"))

    def test_other_settings_raise_rather_than_fail_the_item(self, client: SNAPClient) -> None:
        product = RTCProduct.from_burst(_make_burst("2022-01-01"), self.CRS_UTM32)
        _write_tagged(client, product, RTCConfig(grid_spacing=20.0))

        with (
            patch.object(client, "_run_gpt") as mock_gpt,
            pytest.raises(ProductSettingsMismatchError, match="GRID_SPACING"),
        ):
            client.create_backscatter(
                _make_burst("2022-01-01"), crs=self.CRS_UTM32, config=RTCConfig()
            )

        mock_gpt.assert_not_called()

    def test_a_coherence_window_change_raises(self, client: SNAPClient) -> None:
        pair = self._pair()
        product = CoherenceProduct.from_burst_pair(pair, self.CRS_UTM32)
        _write_tagged(client, product, CoherenceConfig(window=(10, 2)))

        with pytest.raises(ProductSettingsMismatchError, match="COHERENCE_WINDOW"):
            client.create_coherence(pair, crs=self.CRS_UTM32, config=CoherenceConfig())

    def test_a_matching_coherence_is_skipped(self, client: SNAPClient) -> None:
        pair = self._pair()
        product = CoherenceProduct.from_burst_pair(pair, self.CRS_UTM32)
        _write_tagged(client, product, CoherenceConfig())

        result = client.create_coherence(pair, crs=self.CRS_UTM32, config=CoherenceConfig())

        assert isinstance(result, OkResult)
        assert result.skipped

    # Previously skipped as "untagged" without checking its settings.
    def test_an_untagged_product_raises(self, client: SNAPClient) -> None:
        product = GTCProduct.from_burst(_make_burst("2022-01-01"), self.CRS_UTM32)
        _write_tagged(client, product, GTCConfig(), tagged=False)

        with (
            patch.object(client, "_run_gpt") as mock_gpt,
            pytest.raises(ProductSettingsMismatchError, match="recorded none"),
        ):
            client.create_backscatter(
                _make_burst("2022-01-01"), crs=self.CRS_UTM32, config=GTCConfig()
            )

        mock_gpt.assert_not_called()

    # Previously skipped, with the version recorded in the result and logged.
    def test_another_snap_version_raises(self, client: SNAPClient) -> None:
        client.config.resolved_snap_version = (14, 0, 0)
        product = RTCProduct.from_burst(_make_burst("2022-01-01"), self.CRS_UTM32)
        _write_tagged(client, product, RTCConfig(), snap_version=(13, 0, 0))

        with (
            patch.object(client, "_run_gpt") as mock_gpt,
            pytest.raises(ProductSettingsMismatchError, match="SNAP 13 and 14 outputs differ"),
        ):
            client.create_backscatter(
                _make_burst("2022-01-01"), crs=self.CRS_UTM32, config=RTCConfig()
            )

        mock_gpt.assert_not_called()

    def test_a_known_version_skips_a_coherence_made_under_an_unknown_one(
        self, client: SNAPClient
    ) -> None:
        pair = self._pair()
        product = CoherenceProduct.from_burst_pair(pair, self.CRS_UTM32)
        # The stub installation has no VERSION.txt, so the file records N/A.
        assert client.config.resolved_snap_version is None
        _write_tagged(client, product, CoherenceConfig())
        client.config.resolved_snap_version = (14, 0, 0)

        result = client.create_coherence(pair, crs=self.CRS_UTM32, config=CoherenceConfig())

        assert isinstance(result, OkResult)
        assert result.skipped

    def test_overwrite_neither_reads_nor_skips_the_existing_product(
        self, client: SNAPClient
    ) -> None:
        path = cast("Path", cast("MagicMock", client.manager).get_product_path.return_value)
        path.write_bytes(b"not a raster")

        with (
            patch.object(client, "_run_gpt") as mock_gpt,
            patch.object(client, "_finalize_product"),
        ):
            result = client.create_backscatter(
                _make_burst("2022-01-01"),
                crs=self.CRS_UTM32,
                config=GTCConfig(),
                overwrite=True,
            )

        assert isinstance(result, OkResult)
        assert not result.skipped
        mock_gpt.assert_called_once()

    def test_an_unreadable_product_raises(self, client: SNAPClient) -> None:
        path = cast("Path", cast("MagicMock", client.manager).get_product_path.return_value)
        path.write_bytes(b"not a raster")

        # Previously skipped by its name alone.
        with (
            patch.object(client, "_run_gpt") as mock_gpt,
            pytest.raises(rasterio.errors.RasterioIOError) as excinfo,
        ):
            client.create_backscatter(
                _make_burst("2022-01-01"), crs=self.CRS_UTM32, config=GTCConfig()
            )

        assert "overwrite=True" in excinfo.value.__notes__[0]
        mock_gpt.assert_not_called()


class TestCreateCoherence:
    CRS_UTM32 = CRS("EPSG:32632")

    def _make_pair(self) -> BurstPair:
        return BurstPair(_make_burst("2022-01-01"), _make_burst("2022-01-13"))

    def test_creates_coherence_product(self, client: SNAPClient) -> None:
        with (
            patch.object(client, "_run_gpt") as mock_gpt,
            patch.object(client, "_finalize_product") as mock_finalize,
        ):
            result = client.create_coherence(
                self._make_pair(),
                crs=self.CRS_UTM32,
                config=CoherenceConfig(),
            )

        assert isinstance(result, OkResult)
        assert result.result.product_type == "COH"
        # Single-shot graph: one gpt invocation
        assert mock_gpt.call_count == 1
        params = mock_gpt.call_args.kwargs["process_params"]
        assert params["date1"] == "01Jan2022"
        assert params["date2"] == "13Jan2022"
        metadata = mock_finalize.call_args.kwargs["metadata"]
        assert metadata.band_names == ["coherence"]
        assert metadata.tags["COHERENCE_WINDOW_RANGE"] == "25"

    def test_gpt_failure_returns_error_result(self, client: SNAPClient) -> None:
        pair = self._make_pair()

        with patch.object(
            client,
            "_run_gpt",
            side_effect=SnapProcessingError("boom"),
        ):
            result = client.create_coherence(pair, crs=self.CRS_UTM32, config=CoherenceConfig())

        assert isinstance(result, ErrorResult)
        assert result.source is pair


class TestCreateInterferogram:
    CRS_UTM32 = CRS("EPSG:32632")

    def _make_pair(self) -> BurstPair:
        return BurstPair(_make_burst("2022-01-01"), _make_burst("2022-01-13"))

    def test_creates_interferogram_product(self, client: SNAPClient) -> None:
        with (
            patch.object(client, "_run_gpt") as mock_gpt,
            patch.object(client, "_finalize_product") as mock_finalize,
        ):
            result = client.create_interferogram(
                self._make_pair(),
                crs=self.CRS_UTM32,
                config=InterferogramConfig(),
            )

        assert isinstance(result, OkResult)
        assert mock_gpt.call_count == 1
        metadata = mock_finalize.call_args.kwargs["metadata"]
        assert metadata.band_names == ["ifg_real", "ifg_imag", "coherence"]

    def test_write_failure_returns_error_result(self, client: SNAPClient) -> None:
        pair = self._make_pair()

        with (
            patch.object(client, "_run_gpt"),
            patch.object(
                client,
                "_finalize_product",
                side_effect=RasterWriteError("write failed"),
            ),
        ):
            result = client.create_interferogram(
                pair,
                crs=self.CRS_UTM32,
                config=InterferogramConfig(),
            )

        assert isinstance(result, ErrorResult)
        assert isinstance(result.error, SnapProcessingError)
        assert isinstance(result.error.__cause__, RasterWriteError)
        assert result.source is pair


@pytest.mark.parametrize(
    ("method", "config"),
    [("create_coherence", CoherenceConfig()), ("create_interferogram", InterferogramConfig())],
)
def test_missing_burst_map_for_the_secondary_propagates(
    client: SNAPClient,
    tmp_path: Path,
    method: str,
    config: CoherenceConfig | InterferogramConfig,
) -> None:
    """A missing burst map affects every pair, so it stops the run."""
    # Previously the FileNotFoundError raised while staging the secondary SLC
    # was recorded as a failure of this pair, and the run went on.
    secondary = Burst(
        burst_id=BURST_ID,
        sub_swath="IW1",
        polarization="VV",
        date=Timestamp("2022-01-13"),
    )
    pair = BurstPair(_make_burst("2022-01-01"), secondary)
    cast("MagicMock", client.manager).get_slc_path.side_effect = FileManager(
        tmp_path,
    ).get_slc_path

    with (
        patch(
            "s1bursts.burst.create_s1_orbit_number_lut",
            side_effect=BurstMapUnavailableError("not downloaded"),
        ),
        patch.object(client, "_run_gpt") as mock_gpt,
        pytest.raises(BurstMapUnavailableError, match="not downloaded"),
    ):
        getattr(client, method)(pair, crs=CRS("EPSG:32632"), config=config)

    mock_gpt.assert_not_called()


def _create(client: SNAPClient, method: str) -> ErrorResult | OkResult[Any]:
    """Run ``method`` of ``client`` for a burst or a pair, as it takes."""
    crs = CRS("EPSG:32632")
    if method == "create_backscatter":
        return client.create_backscatter(_make_burst("2022-01-01"), crs, config=RTCConfig())
    pair = BurstPair(_make_burst("2022-01-01"), _make_burst("2022-01-13"))
    if method == "create_coherence":
        return client.create_coherence(pair, crs, config=CoherenceConfig())
    return client.create_interferogram(pair, crs, config=InterferogramConfig())


_CREATE_METHODS = ["create_backscatter", "create_coherence", "create_interferogram"]


@pytest.mark.parametrize("method", _CREATE_METHODS)
@pytest.mark.parametrize(
    ("stage", "error"),
    [
        pytest.param("_stage_slc", FileNotFoundError(2, "No such file"), id="staging"),
        pytest.param(
            "_finalize_product",
            rasterio.errors.RasterioIOError("Read or write failed"),
            id="finalizing",
        ),
        pytest.param("_finalize_product", OSError(5, "Input/output error"), id="os-error"),
    ],
)
def test_a_data_error_is_recorded_as_a_processing_error(
    client: SNAPClient,
    method: str,
    stage: str,
    error: Exception,
) -> None:
    """Previously a rasterio or OSError while writing the product aborted the whole batch."""
    with patch.object(client, "_run_gpt"), patch.object(client, stage, side_effect=error):
        result = _create(client, method)

    assert isinstance(result, ErrorResult)
    assert isinstance(result.error, SnapProcessingError)
    assert str(result.error) == f"{type(error).__name__}: {error}"
    assert result.error.__cause__ is error


@pytest.mark.parametrize("method", _CREATE_METHODS)
@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EDQUOT, errno.EROFS])
def test_a_full_or_read_only_disk_stops_the_run(
    client: SNAPClient,
    method: str,
    code: int,
) -> None:
    """Every remaining item would fail alike, so it is not recorded per item."""
    disk_error = OSError(code, os.strerror(code))

    with (
        patch.object(client, "_stage_slc", side_effect=disk_error),
        pytest.raises(OSError, match=os.strerror(code)) as excinfo,
    ):
        _create(client, method)

    assert excinfo.value is disk_error


def test_a_full_disk_reported_by_gdal_stops_the_run(client: SNAPClient) -> None:
    """GDAL reports a full disk in its message only, without an errno."""
    gdal_error = rasterio.errors.RasterioIOError(
        "TIFFWriteEncodedTile: No space left on device",
    )

    with (
        patch.object(client, "_run_gpt"),
        patch.object(client, "_finalize_product", side_effect=gdal_error),
        pytest.raises(rasterio.errors.RasterioIOError) as excinfo,
    ):
        _create(client, "create_backscatter")

    assert excinfo.value is gdal_error


def test_a_full_disk_behind_a_write_error_stops_the_run(client: SNAPClient) -> None:
    """Freezebase keeps the OSError as the cause of the RasterWriteError it raises."""
    write_error = RasterWriteError("Failed to rewrite GeoTIFF")
    write_error.__cause__ = OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    with (
        patch.object(client, "_run_gpt"),
        patch.object(client, "_finalize_product", side_effect=write_error),
        pytest.raises(RasterWriteError),
    ):
        _create(client, "create_backscatter")


@pytest.mark.parametrize(
    ("returncode", "expected"),
    [
        pytest.param(0, "exit 0", id="success"),
        pytest.param(1, "exit 1", id="error"),
        pytest.param(-999, "exit -999", id="unknown-signal"),
    ],
)
def test_describe_exit_without_a_known_signal(returncode: int, expected: str) -> None:
    assert _describe_exit(returncode) == expected


@pytest.mark.parametrize(
    ("output", "expected"),
    [(b"40%\n", "40%\n"), ("40%\n", "40%\n"), (None, None)],
)
def test_decode_accepts_what_timeout_expired_holds(
    output: bytes | str | None,
    expected: str | None,
) -> None:
    """TimeoutExpired holds bytes even in text mode, and str on Windows."""
    assert _decode(output) == expected


def test_a_full_disk_in_the_gpt_output_stops_the_run(client: SNAPClient) -> None:
    """GPT reports a full disk in its output only, which the message may not include."""
    gpt_error = SnapProcessingError(
        "GPT processing failed with exit 1: Error: Cannot write target product",
        returncode=1,
        output_tail="java.io.IOException: No space left on device",
    )

    with (
        patch.object(client, "_run_gpt", side_effect=gpt_error),
        pytest.raises(SnapProcessingError) as excinfo,
    ):
        _create(client, "create_backscatter")

    assert excinfo.value is gpt_error


def test_a_failure_is_logged_once_without_a_traceback(
    client: SNAPClient,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Previously logged with a traceback by both _run_gpt and create_*."""
    error = SnapProcessingError("GPT processing failed with exit 1: boom")

    with (
        caplog.at_level(logging.INFO),
        patch.object(client, "_run_gpt", side_effect=error),
    ):
        result = _create(client, "create_backscatter")

    assert isinstance(result, ErrorResult)
    failures = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(failures) == 1
    assert failures[0].exc_info is None
    assert "boom" in failures[0].getMessage()


class TestResourceBudget:
    """SNAPConfig must reject a budget that cannot describe a runnable job."""

    @pytest.fixture
    def snap_bin(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        monkeypatch.delenv("SNAP_BIN", raising=False)
        for name in ("SNAP_MAX_WORKERS", "SNAP_MAX_RAM_GB", "SNAP_CACHE_RATIO"):
            monkeypatch.delenv(name, raising=False)
        gpt = tmp_path / "gpt"
        gpt.touch()
        gpt.chmod(0o755)
        return tmp_path

    def _config(self, snap_bin: Path, **kwargs: Any) -> SNAPConfig:
        return SNAPConfig(bin=snap_bin, auxdata_path=snap_bin / "auxdata", **kwargs)

    @pytest.mark.parametrize(
        ("field", "value", "message"),
        [
            ("max_workers", 0, "max_workers` must be at least 1"),
            ("max_workers", -2, "max_workers` must be at least 1"),
            ("threads_per_job", 0, "threads_per_job` must be at least 1"),
            ("max_ram_gb", 0.0, "max_ram_gb` must be positive"),
            ("max_ram_gb", -4.0, "max_ram_gb` must be positive"),
            ("cache_ratio", -0.5, "cache_ratio` must be greater than 0"),
            ("cache_ratio", 1.5, "cache_ratio` must be greater than 0"),
        ],
    )
    def test_rejects_out_of_range_values(
        self,
        snap_bin: Path,
        field: str,
        value: object,
        message: str,
    ) -> None:
        with pytest.raises(ValueError, match=message) as excinfo:
            self._config(snap_bin, **{field: value})

        # An invalid argument is not an environment problem.
        assert not isinstance(excinfo.value, ConfigurationError)

    def test_rejects_an_invalid_argument_before_looking_for_gpt(self, tmp_path: Path) -> None:
        """An invalid argument is reported as such even where SNAP is not installed."""
        with pytest.raises(ValueError, match="max_workers` must be at least 1"):
            SNAPConfig(bin=tmp_path, auxdata_path=tmp_path / "auxdata", max_workers=0)

    def test_rejects_a_budget_too_small_for_one_worker(self, snap_bin: Path) -> None:
        """3 GB of overhead plus a 512 MB heap does not fit in 3 GB."""
        with pytest.raises(ValueError, match="below the 512 MB SNAP needs"):
            self._config(snap_bin, max_ram_gb=3, max_workers=1)

    def test_rejects_a_budget_over_subscribed_by_workers(self, snap_bin: Path) -> None:
        """8 GB is ample for one worker but leaves 16 of them 324 MB of heap each."""
        with pytest.raises(ValueError, match="16 worker"):
            self._config(snap_bin, max_ram_gb=8, max_workers=16)

    @pytest.mark.parametrize(
        ("argument", "variable", "value", "env_value"),
        [
            ("max_ram_gb", "SNAP_MAX_WORKERS", 4.0, "4"),
            ("max_workers", "SNAP_MAX_RAM_GB", 4, "4"),
        ],
    )
    def test_blames_the_call_when_it_passes_either_value(
        self,
        snap_bin: Path,
        monkeypatch: pytest.MonkeyPatch,
        argument: str,
        variable: str,
        value: float,
        env_value: str,
    ) -> None:
        monkeypatch.setenv(variable, env_value)

        with pytest.raises(ValueError, match="Raise `max_ram_gb`") as excinfo:
            self._config(snap_bin, **{argument: value})

        assert not isinstance(excinfo.value, ConfigurationError)

    def test_blames_the_environment_when_it_supplies_both_values(
        self,
        snap_bin: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("SNAP_MAX_RAM_GB", "4")
        monkeypatch.setenv("SNAP_MAX_WORKERS", "4")

        with pytest.raises(ConfigurationError, match="Raise `SNAP_MAX_RAM_GB` to at least"):
            self._config(snap_bin)

    def test_rejects_an_invalid_environment_value_as_configuration(
        self,
        snap_bin: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("SNAP_CACHE_RATIO", "1.5")

        with pytest.raises(ConfigurationError, match="SNAP_CACHE_RATIO"):
            self._config(snap_bin)

    def test_error_names_a_budget_that_would_work(self, snap_bin: Path) -> None:
        with pytest.raises(ValueError, match="Raise `max_ram_gb`") as excinfo:
            self._config(snap_bin, max_ram_gb=4, max_workers=4)

        suggested = float(str(excinfo.value).split("at least ")[1].split()[0])
        widened = self._config(snap_bin, max_ram_gb=suggested, max_workers=4)

        assert widened.resolved_xmx_mb >= 512

    def test_never_allocates_more_heap_than_the_declared_budget(self, snap_bin: Path) -> None:
        """The per-worker floor must not push total heap past `max_ram_gb`."""
        config = self._config(snap_bin, max_ram_gb=16, max_workers=4)

        total_heap_mb = config.resolved_xmx_mb * config.resolved_max_workers

        assert total_heap_mb <= 16 * 1024

    def test_cache_never_exceeds_the_heap_it_lives_in(self, snap_bin: Path) -> None:
        config = self._config(snap_bin, max_ram_gb=16, max_workers=2, cache_ratio=1.0)

        assert config.resolved_cache_mb <= config.resolved_xmx_mb

    def test_accepts_a_boundary_budget(self, snap_bin: Path) -> None:
        """Exactly the overhead plus one minimum heap must be allowed through."""
        config = self._config(snap_bin, max_ram_gb=(3000 + 512) / 1024, max_workers=1)

        assert config.resolved_xmx_mb == 512

    def test_fractional_ram_budgets_are_accepted(self, snap_bin: Path) -> None:
        config = self._config(snap_bin, max_ram_gb=6.5, max_workers=1)

        assert config.resolved_xmx_mb == int(6.5 * 1024) - 3000


class TestRunGpt:
    """GPT invocation and failure handling, driven by a stub `gpt` executable.

    The stub is a real script, so argument assembly, the subprocess call, exit
    handling and output checks all run for real.
    """

    @pytest.fixture
    def gpt_client(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> Callable[[str], SNAPClient]:
        """Return a factory building a client around a stub `gpt` with given behaviour."""
        monkeypatch.delenv("SNAP_BIN", raising=False)

        def _client(script: str) -> SNAPClient:
            gpt = tmp_path / "gpt"
            gpt.write_text(f"#!/bin/sh\n{script}\n")
            gpt.chmod(0o755)
            manager = MagicMock()
            manager.get_slc_path.return_value = tmp_path / "slc.zip"
            config = SNAPConfig(
                bin=tmp_path,
                auxdata_path=tmp_path / "auxdata",
                max_ram_gb=8,
                threads_per_job=3,
            )
            return SNAPClient(manager, config)

        return _client

    def _invoke(self, client: SNAPClient, tmp_path: Path, target_name: str = "out.tif") -> Path:
        return client._run_gpt(
            graph=tmp_path / "graph.xml",
            source_files={"primary": tmp_path / "a.zip", "secondary": tmp_path / "b.zip"},
            target_file=tmp_path / target_name,
            snap_userdir=tmp_path / "userdir",
            process_params={"crs": "EPSG:32632"},
        )

    def test_passes_sources_parameters_and_resources_to_gpt(
        self,
        gpt_client: Callable[[str], SNAPClient],
        tmp_path: Path,
    ) -> None:
        client = gpt_client('printf "%s\\n" "$@" > "$(dirname "$0")/argv.txt"; touch "$6"')

        self._invoke(client, tmp_path)

        argv = (tmp_path / "argv.txt").read_text().splitlines()
        assert f"-Sprimary={tmp_path / 'a.zip'}" in argv
        assert f"-Ssecondary={tmp_path / 'b.zip'}" in argv
        assert "-Pcrs=EPSG:32632" in argv
        assert "-q" in argv
        assert argv[argv.index("-q") + 1] == "3"
        assert f"-J-Xmx{client.config.resolved_xmx_mb}M" in argv
        assert f"-c{client.config.resolved_cache_mb}M" not in argv  # -c takes a separate operand
        assert argv[argv.index("-c") + 1] == f"{client.config.resolved_cache_mb}M"

    def test_requests_geotiff_output_for_a_tif_target(
        self,
        gpt_client: Callable[[str], SNAPClient],
        tmp_path: Path,
    ) -> None:
        """The explicit format suppresses GPT's XML sidecar."""
        client = gpt_client('printf "%s\\n" "$@" > "$(dirname "$0")/argv.txt"; touch "$6"')

        self._invoke(client, tmp_path)

        argv = (tmp_path / "argv.txt").read_text().splitlines()
        assert argv[argv.index("-f") + 1] == "GeoTIFF"

    def test_creates_an_isolated_java_tmpdir_under_the_userdir(
        self,
        gpt_client: Callable[[str], SNAPClient],
        tmp_path: Path,
    ) -> None:
        """The jblas native libraries unpack there, so they must not land in shared /tmp."""
        client = gpt_client('printf "%s\\n" "$@" > "$(dirname "$0")/argv.txt"; touch "$6"')

        self._invoke(client, tmp_path)

        argv = (tmp_path / "argv.txt").read_text().splitlines()
        assert f"-J-Djava.io.tmpdir={tmp_path / 'userdir' / 'tmp'}" in argv
        assert (tmp_path / "userdir" / "tmp").is_dir()

    def test_returns_the_target_on_success(
        self,
        gpt_client: Callable[[str], SNAPClient],
        tmp_path: Path,
    ) -> None:
        client = gpt_client('touch "$6"')

        result = self._invoke(client, tmp_path)

        assert result == tmp_path / "out.tif"
        assert result.exists()

    def test_surfaces_snaps_own_error_text_not_just_the_exit_code(
        self,
        gpt_client: Callable[[str], SNAPClient],
        tmp_path: Path,
    ) -> None:
        client = gpt_client(
            'echo "Error: No valid orbit file found" >&2\n'
            'echo "	at org.esa.snap.Foo" >&2\n'
            "exit 1",
        )

        with pytest.raises(SnapProcessingError, match="No valid orbit file found"):
            self._invoke(client, tmp_path)

    def test_reports_the_exit_code(
        self,
        gpt_client: Callable[[str], SNAPClient],
        tmp_path: Path,
    ) -> None:
        client = gpt_client('echo "Error: boom" >&2; exit 7')

        with pytest.raises(SnapProcessingError, match=r"exit 7"):
            self._invoke(client, tmp_path)

    def test_removes_a_partial_output_after_a_failure(
        self,
        gpt_client: Callable[[str], SNAPClient],
        tmp_path: Path,
    ) -> None:
        """A half-written product must not be left where a later run would trust it."""
        client = gpt_client('touch "$6"; echo "Error: died halfway" >&2; exit 1')

        with pytest.raises(SnapProcessingError):
            self._invoke(client, tmp_path)

        assert not (tmp_path / "out.tif").exists()

    def test_a_timeout_reports_the_output_tail(
        self,
        gpt_client: Callable[[str], SNAPClient],
        tmp_path: Path,
    ) -> None:
        """Previously the message showed the command line and none of GPT's output."""
        client = gpt_client('echo "Executing processing graph"; echo "40%"; exec sleep 10')
        client.config.timeout = 0.5

        with pytest.raises(SnapProcessingError) as excinfo:
            self._invoke(client, tmp_path)

        error = excinfo.value
        assert str(error) == (
            "GPT processing failed: timed out after 0.5 s (SNAPConfig.timeout). "
            "Last output:\nExecuting processing graph\n40%"
        )
        assert error.output_tail == "Executing processing graph\n40%"
        assert error.returncode is None

    @pytest.mark.parametrize(
        ("signal_number", "expected"),
        [
            pytest.param(
                9,
                "with exit -9 (SIGKILL; usually out of memory: lower SNAPConfig.max_workers "
                "or max_ram_gb): ",
                id="sigkill",
            ),
            pytest.param(15, "with exit -15 (SIGTERM): ", id="sigterm"),
        ],
    )
    def test_names_the_signal_that_ended_gpt(
        self,
        gpt_client: Callable[[str], SNAPClient],
        tmp_path: Path,
        signal_number: int,
        expected: str,
    ) -> None:
        """Previously only `exit -9`, without saying what that usually means."""
        client = gpt_client(f'echo "Writing target product"; kill -{signal_number} $$')

        with pytest.raises(SnapProcessingError) as excinfo:
            self._invoke(client, tmp_path)

        assert expected in str(excinfo.value)
        assert excinfo.value.returncode == -signal_number
        assert excinfo.value.output_tail == "Writing target product"

    def test_keeps_the_exit_code_and_the_output_tail(
        self,
        gpt_client: Callable[[str], SNAPClient],
        tmp_path: Path,
    ) -> None:
        lines = "; ".join(f'echo "line {i}"' for i in range(30))
        client = gpt_client(f'{lines}; echo "Error: boom" >&2; exit 3')

        with pytest.raises(SnapProcessingError) as excinfo:
            self._invoke(client, tmp_path)

        tail = excinfo.value.output_tail
        assert excinfo.value.returncode == 3
        assert tail is not None
        assert tail.splitlines() == [*(f"line {i}" for i in range(11, 30)), "Error: boom"]

    def test_does_not_log_the_failure_itself(
        self,
        gpt_client: Callable[[str], SNAPClient],
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """The caller logs it once; previously it was logged here too, with a traceback."""
        client = gpt_client('echo "Error: boom" >&2; exit 1')
        caplog.clear()

        with caplog.at_level(logging.INFO), pytest.raises(SnapProcessingError):
            self._invoke(client, tmp_path)

        assert not [r for r in caplog.records if r.levelno >= logging.INFO]

    def test_reports_a_silent_run_that_produced_nothing(
        self,
        gpt_client: Callable[[str], SNAPClient],
        tmp_path: Path,
    ) -> None:
        """GPT can exit zero without writing the target; that is still a failure."""
        client = gpt_client("exit 0")

        with pytest.raises(SnapProcessingError, match="output not found") as excinfo:
            self._invoke(client, tmp_path)

        assert excinfo.value.returncode == 0
        assert excinfo.value.output_tail is None

    def test_reports_a_gpt_that_cannot_be_started(
        self,
        gpt_client: Callable[[str], SNAPClient],
        tmp_path: Path,
    ) -> None:
        client = gpt_client("exit 0")
        start_error = OSError(errno.ENOEXEC, "Exec format error")

        with (
            patch("s1bursts.snap_client.subprocess.run", side_effect=start_error),
            pytest.raises(SnapProcessingError, match="Exec format error") as excinfo,
        ):
            self._invoke(client, tmp_path)

        assert excinfo.value.returncode is None
        assert excinfo.value.__cause__ is start_error

    def test_falls_back_to_the_output_tail_without_an_error_marker(
        self,
        gpt_client: Callable[[str], SNAPClient],
        tmp_path: Path,
    ) -> None:
        client = gpt_client('echo "something went wrong in the graph" >&2; exit 2')

        with pytest.raises(SnapProcessingError, match="something went wrong in the graph"):
            self._invoke(client, tmp_path)

    # Printed by SNAP 14.0.0's gpt for an SLC zip that lost its last bytes.
    _UNREADABLE_SLC = (
        "WARNING: org.esa.snap.engine_utilities.util.ZipUtils: unable to read zip file "
        "{path}: zip END header not found\n"
        "Error: [NodeId: ReadOp@secondary] No product reader found for file '{path}'.\n"
        "org.esa.snap.core.gpf.graph.GraphException: [NodeId: ReadOp@secondary] "
        "No product reader found for file '{path}'.\n"
        "\tat org.esa.snap.core.gpf.graph.NodeContext.initTargetProduct(NodeContext.java:73)\n"
    )

    def _failing_with(self, gpt_client: Callable[[str], SNAPClient], output: str) -> SNAPClient:
        return gpt_client(f"cat >&2 <<'EOF'\n{output}EOF\nexit 1")

    @pytest.mark.parametrize("directory", ["slc", "o'brien"])
    def test_an_unreadable_input_slc_is_reported_as_possibly_truncated(
        self,
        gpt_client: Callable[[str], SNAPClient],
        tmp_path: Path,
        directory: str,
    ) -> None:
        """Skip-if-exists would otherwise keep handing the same broken SLC to SNAP."""
        primary, secondary = tmp_path / directory / "a.zip", tmp_path / directory / "b.zip"
        client = self._failing_with(gpt_client, self._UNREADABLE_SLC.format(path=secondary))

        with pytest.raises(SnapProcessingError) as excinfo:
            client._run_gpt(
                graph=tmp_path / "graph.xml",
                source_files={"primary": primary, "secondary": secondary},
                target_file=tmp_path / "out.tif",
                snap_userdir=tmp_path / "userdir",
            )

        message = str(excinfo.value)
        assert f"No product reader found for file '{secondary}'" in message
        assert message.endswith(
            f"\nThe input SLC '{secondary}' may be truncated or corrupt: "
            "delete it and download it again."
        )
        assert str(primary) not in message

    @pytest.mark.parametrize(
        "output",
        [
            pytest.param("Error: No valid orbit file found\n", id="other-failure"),
            pytest.param(
                _UNREADABLE_SLC.format(path="/elsewhere/dem.zip"),
                id="unreadable-file-that-is-no-input",
            ),
        ],
    )
    def test_other_failures_carry_no_hint(
        self,
        gpt_client: Callable[[str], SNAPClient],
        tmp_path: Path,
        output: str,
    ) -> None:
        client = self._failing_with(gpt_client, output)

        with pytest.raises(SnapProcessingError) as excinfo:
            self._invoke(client, tmp_path)

        assert "truncated" not in str(excinfo.value)


class TestStageSlc:
    def test_local_slc_is_used_in_place(self, client: SNAPClient, tmp_path: Path) -> None:
        """A local path needs no copy, so the original is handed straight to GPT."""
        local = tmp_path / "slc.zip"
        local.write_bytes(b"burst")
        cast("MagicMock", client.manager).get_slc_path.return_value = local

        assert client._stage_slc(_make_burst("2022-08-25"), tmp_path / "work") == local

    def test_remote_slc_is_copied_next_to_the_job(
        self,
        client: SNAPClient,
        tmp_path: Path,
    ) -> None:
        """SNAP takes filesystem paths only, so an object-store SLC must be fetched."""
        remote = UPath("memory://slcs/S1_SLC_remote.zip")
        remote.parent.mkdir(parents=True, exist_ok=True)
        remote.write_bytes(b"remote burst")
        cast("MagicMock", client.manager).get_slc_path.return_value = remote
        work = tmp_path / "work"
        work.mkdir()

        staged = client._stage_slc(_make_burst("2022-08-25"), work)

        assert staged == work / "S1_SLC_remote.zip"
        assert staged.read_bytes() == b"remote burst"

    @staticmethod
    def _misplaced_burst() -> bytes:
        """Return a burst zip whose last geolocation grid row is misplaced."""
        fixture = Path(__file__).parent / "fixtures" / "geolocation"
        buffer = io.BytesIO()
        # A fixed timestamp keeps the bytes equal across calls; writestr with a
        # bare name stamps the current time, which changes every two seconds.
        entry = zipfile.ZipInfo(
            "S1_SLC.SAFE/annotation/s1b-iw2-slc-vv.xml", date_time=(2019, 7, 5, 0, 0, 0)
        )
        with zipfile.ZipFile(buffer, "w") as zf:
            zf.writestr(entry, (fixture / "ipf310_misplaced_last_row.xml").read_bytes())
        return buffer.getvalue()

    def test_a_local_slc_with_a_misplaced_grid_row_is_staged_repaired(
        self, client: SNAPClient, tmp_path: Path
    ) -> None:
        local = tmp_path / "S1_SLC_local.zip"
        local.write_bytes(self._misplaced_burst())
        cast("MagicMock", client.manager).get_slc_path.return_value = local
        work = tmp_path / "work"
        work.mkdir()

        staged = client._stage_slc(_make_burst("2019-07-05"), work)

        assert staged == work / "repaired" / "S1_SLC_local.zip"
        assert local.read_bytes() == self._misplaced_burst()

    def test_a_remote_slc_with_a_misplaced_grid_row_is_staged_repaired(
        self, client: SNAPClient, tmp_path: Path
    ) -> None:
        remote = UPath("memory://slcs/S1_SLC_misplaced.zip")
        remote.parent.mkdir(parents=True, exist_ok=True)
        remote.write_bytes(self._misplaced_burst())
        cast("MagicMock", client.manager).get_slc_path.return_value = remote
        work = tmp_path / "work"
        work.mkdir()

        staged = client._stage_slc(_make_burst("2019-07-05"), work)

        assert staged == work / "repaired" / "S1_SLC_misplaced.zip"
        # Only the repaired copy is kept, not the download beside it.
        assert not (work / "S1_SLC_misplaced.zip").exists()
        assert remote.read_bytes() == self._misplaced_burst()


class TestTimeout:
    @pytest.fixture
    def snap_bin(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        monkeypatch.delenv("SNAP_BIN", raising=False)
        monkeypatch.delenv("SNAP_TIMEOUT", raising=False)
        _make_executable(tmp_path / "gpt")
        return tmp_path

    def test_defaults_to_an_hour(self, snap_bin: Path) -> None:
        assert SNAPConfig(bin=snap_bin).timeout == 3600

    def test_reads_snap_timeout(self, snap_bin: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SNAP_TIMEOUT", "7200")

        assert SNAPConfig(bin=snap_bin).timeout == 7200

    def test_none_in_the_environment_disables_it(
        self,
        snap_bin: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("SNAP_TIMEOUT", "none")

        assert SNAPConfig(bin=snap_bin).timeout is None

    def test_an_argument_overrides_the_environment(
        self,
        snap_bin: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("SNAP_TIMEOUT", "7200")

        assert SNAPConfig(bin=snap_bin, timeout=None).timeout is None
        assert SNAPConfig(bin=snap_bin, timeout=60).timeout == 60

    @pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), 1e400])
    def test_rejects_an_argument_that_is_not_positive_and_finite(
        self,
        snap_bin: Path,
        timeout: float,
    ) -> None:
        """An infinite timeout would read as a limit that never fires; None says so."""
        with pytest.raises(ValueError, match=r"positive, finite .*; pass None for no limit"):
            SNAPConfig(bin=snap_bin, timeout=timeout)

    @pytest.mark.parametrize("value", ["inf", "1e400", "nan", "-inf"])
    def test_rejects_a_non_finite_environment_value(
        self,
        snap_bin: Path,
        monkeypatch: pytest.MonkeyPatch,
        value: str,
    ) -> None:
        monkeypatch.setenv("SNAP_TIMEOUT", value)

        with pytest.raises(ConfigurationError, match=r"SNAP_TIMEOUT: .*SNAP_TIMEOUT=none"):
            SNAPConfig(bin=snap_bin)

    @pytest.mark.parametrize("value", ["0", "-5", "an hour"])
    def test_rejects_an_invalid_environment_value(
        self,
        snap_bin: Path,
        monkeypatch: pytest.MonkeyPatch,
        value: str,
    ) -> None:
        monkeypatch.setenv("SNAP_TIMEOUT", value)

        with pytest.raises(ConfigurationError, match="SNAP_TIMEOUT"):
            SNAPConfig(bin=snap_bin)


def test_overlapping_staging_reads_restore_the_rasterio_level() -> None:
    """Workers leave a quiet section in any order, and the level ends where it began."""
    rasterio_logger = logging.getLogger("rasterio")
    before = rasterio_logger.level
    first, second = _quiet_staging_reads(), _quiet_staging_reads()

    first.__enter__()
    second.__enter__()
    first.__exit__(None, None, None)
    assert rasterio_logger.level == logging.ERROR
    second.__exit__(None, None, None)

    assert rasterio_logger.level == before
