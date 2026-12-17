"""Validate SNAP coherence and interferometric phase against ASF HyP3 burst InSAR.

See ``fixtures/REFERENCE.md`` for the comparison design and ``AGENTS.md`` for
how to run it.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from s1bursts.config import get_settings
from s1bursts.errors import ConfigurationError
from s1bursts.snap_client import _resolve_gpt_path
from tests.insar_validation import (
    BLOCK,
    GRID_SPACING,
    PATTERNED_SCENES,
    PHASE_SCENES,
    SATURATED_SCENES,
    SCENES,
    SEAMS,
    Scene,
    _erode,
    agreement,
    alignment_scan,
    phase_agreement,
    phase_valid_mask,
    seam_step,
    wrapped_difference,
)
from tests.validation_toolchain import (
    ANNOTATED_ORBIT_SKIP,
    snap_uses_annotated_orbit,
    workdir,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# Contract bounds. Deliberately looser than the measured values: they state what
# must be true of any correct build, not what this particular SNAP produced.
# They are loose in a second sense too, because the two products do not estimate
# coherence the same way -- see fixtures/REFERENCE.md for what differs.
MIN_RANK_CORRELATION = 0.60
MAX_QUANTILE_OFFSET = 0.45
MAX_ABS_MEDIAN_OFFSET = 0.30
MIN_COHERENT_MEDIAN = 0.60
# Stated in metres, not pixels, because it is a claim about the ground: half a
# resolution cell of either estimator, at a posting of 20 m.
MAX_GEOLOCATION_SHIFT_M = 30.0

# What each scene's declared role commits it to. ISCE2's estimator saturates
# near 1 over uniformly coherent ground, so which claims a burst can carry
# depends on the reference; `Scene.reference_has_pattern` records that, and
# these bounds hold the declaration to the measurement. A scene that stops
# behaving as declared fails, rather than excusing itself from its claims.
MIN_REFERENCE_SPREAD = 0.20
MIN_PEAK_CONTRAST = 0.01
HIGH_REFERENCE_MEDIAN = 0.90

BLOCK_KEY = f"block_{BLOCK}x{BLOCK}_{int(BLOCK * GRID_SPACING)}m"

# Phase bounds, as loose as the coherence ones. HyP3's phase is
# Goldstein-filtered and ours is not, so the two never agree pixel for pixel;
# what must hold is that they describe the same fringes.
MIN_PHASE_AGREEMENT = 0.45
# The constant offset is unexplained and reaches 0.87 rad on the Etna pair
# (see fixtures/REFERENCE.md). A constant does not change what the fringes say,
# but a phase computed from the annotated orbit moves it by about 1.8 rad.
MAX_PHASE_OFFSET_RAD = 1.2
# A missing or doubled flat-earth or topographic phase tilts the difference;
# 0.06 rad/km is still under 5 rad across a whole burst.
MAX_PHASE_RAMP_RAD_PER_KM = 0.06

# Seam bounds. Both processors coregister a burst geometrically, without ESD,
# so a misregistration both inherit from the orbits steps the phase at a seam
# in both. The step must be there in the reference, or the seam no longer
# shows what it was chosen for, and ours must match it.
MIN_REFERENCE_STEP_RAD = 0.15
MAX_STEP_DIFFERENCE_RAD = 0.3


def _settings_have_cdse() -> bool:
    settings = get_settings()
    return settings.cdse.username is not None and settings.cdse.password is not None


def _gpt_available() -> bool:
    try:
        _resolve_gpt_path(None, get_settings().snap)
    except ConfigurationError:
        return False
    return True


def _earthdata_credentials() -> bool:
    return bool(os.environ.get("EOSDIS_USERNAME") and os.environ.get("EOSDIS_PASSWORD"))


requires_prerequisites = pytest.mark.skipif(
    not (_settings_have_cdse() and _gpt_available() and _earthdata_credentials()),
    reason="needs CDSE credentials, Earthdata credentials, and a resolvable SNAP `gpt`",
)
# Coherence is the magnitude of the pair and does not depend on the orbit's error.
requires_precise_orbit = pytest.mark.skipif(
    snap_uses_annotated_orbit(), reason=ANNOTATED_ORBIT_SKIP
)


@dataclass(frozen=True)
class _Session:
    """What every comparison of one test session shares."""

    work: Path
    hyp3: Any
    allow_submit: bool
    cache: dict[str, dict[str, Any]]


@pytest.fixture(scope="session")
def _session(tmp_path_factory: pytest.TempPathFactory) -> _Session:
    """Log in to HyP3 once per test session."""
    for module in ("hyp3_sdk", "asf_search"):
        pytest.importorskip(module, reason="install the `validation` dependency group")
    # Imported lazily so that collecting this module does not require the
    # optional `validation` dependency group.
    from tests.fixtures.regenerate_insar_reference import login  # noqa: PLC0415

    return _Session(
        work=workdir(tmp_path_factory, "insar-validation"),
        hyp3=login(),
        allow_submit=os.environ.get("S1BURSTS_HYP3_SUBMIT") == "1",
        cache={},
    )


def _cached(session: _Session, name: str, compare: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run a comparison once per session, skipping when no reference may be ordered."""
    from tests.fixtures.regenerate_insar_reference import NoReferenceJobError  # noqa: PLC0415

    if name not in session.cache:
        try:
            session.cache[name] = compare()
        except NoReferenceJobError as error:
            pytest.skip(str(error))
    return session.cache[name]


@pytest.fixture(scope="session")
def campaign(_session: _Session) -> Callable[[Scene], dict[str, Any]]:
    """Run each scene comparison once per test session."""
    from tests.fixtures.regenerate_insar_reference import (  # noqa: PLC0415
        compare_phase_scene,
        compare_scene,
    )

    def run(scene: Scene) -> dict[str, Any]:
        # The seam scenes are compared for phase only.
        compare = compare_scene if scene in SCENES else compare_phase_scene
        return _cached(
            _session,
            scene.name,
            lambda: compare(
                scene, _session.work, _session.hyp3, allow_submit=_session.allow_submit
            ),
        )

    return run


@pytest.fixture(scope="session")
def seam_campaign(_session: _Session) -> Callable[[tuple[Scene, Scene]], dict[str, Any]]:
    """Run each seam comparison once per test session."""
    from tests.fixtures.regenerate_insar_reference import compare_seam  # noqa: PLC0415

    def run(seam: tuple[Scene, Scene]) -> dict[str, Any]:
        first, second = seam
        return _cached(
            _session,
            f"{first.name}+{second.name}",
            lambda: compare_seam(
                first, second, _session.work, _session.hyp3, allow_submit=_session.allow_submit
            ),
        )

    return run


def _scene_ids(scenes: tuple[Scene, ...]) -> list[str]:
    return [scene.name for scene in scenes]


@pytest.mark.validation
@requires_prerequisites
@pytest.mark.parametrize("scene", SCENES, ids=_scene_ids(SCENES))
class TestCoherenceContract:
    """Claims about coherence that hold on any burst, whatever the reference sees."""

    def test_the_offset_between_the_estimators_has_the_expected_sign_and_size(
        self,
        scene: Scene,
        campaign: Callable[[Scene], dict[str, Any]],
    ) -> None:
        """Check that HyP3 reads higher at each quantile, within the limit."""
        quantiles = campaign(scene)["quantiles"]

        offenders = {
            quantile: entry["diff_hyp3_minus_ours"]
            for quantile, entry in quantiles.items()
            if not 0.0 < entry["diff_hyp3_minus_ours"] < MAX_QUANTILE_OFFSET
        }
        assert not offenders, (
            f"{scene.name}: offsets outside (0, {MAX_QUANTILE_OFFSET}): {offenders}"
        )

    def test_the_median_offset_stays_bounded(
        self,
        scene: Scene,
        campaign: Callable[[Scene], dict[str, Any]],
    ) -> None:
        """Scene-wide, the two products must describe the same burst."""
        stats = campaign(scene)[BLOCK_KEY]

        assert abs(stats["median_diff_hyp3_minus_ours"]) < MAX_ABS_MEDIAN_OFFSET, (
            f"{scene.name}: median coherence {stats['median_ours']} against "
            f"HyP3's {stats['median_hyp3']}"
        )


@pytest.mark.validation
@requires_prerequisites
@pytest.mark.parametrize("scene", PATTERNED_SCENES, ids=_scene_ids(PATTERNED_SCENES))
class TestPatternContract:
    """Claims for scenes with a varying HyP3 reference."""

    def test_the_reference_varies_across_the_burst(
        self,
        scene: Scene,
        campaign: Callable[[Scene], dict[str, Any]],
    ) -> None:
        """The premise the other claims in this class rest on."""
        spread = campaign(scene)["reference_spread"]

        assert spread > MIN_REFERENCE_SPREAD, (
            f"{scene.name} is declared to have a varying reference, but HyP3's "
            f"coherence spans only {spread} between its 10th and 90th percentiles; "
            "the ranking and geolocation claims below cannot be made on it"
        )

    def test_coherence_ranks_the_scene_like_isce2(
        self,
        scene: Scene,
        campaign: Callable[[Scene], dict[str, Any]],
    ) -> None:
        """Check that both processors rank the burst the same way."""
        stats = campaign(scene)[BLOCK_KEY]

        assert stats["spearman"] > MIN_RANK_CORRELATION, (
            f"{scene.name}: rank correlation {stats['spearman']} below "
            f"{MIN_RANK_CORRELATION}; the two processors disagree about where "
            "the scene is coherent"
        )

    def test_the_two_products_sit_on_the_same_ground(
        self,
        scene: Scene,
        campaign: Callable[[Scene], dict[str, Any]],
    ) -> None:
        """Check that the products align on the ground."""
        geolocation = campaign(scene)["geolocation"]

        assert not geolocation["peak_on_boundary"], (
            f"{scene.name}: the correlation peaks at {geolocation['best_shift_px']} px, on the "
            f"edge of a +/-{geolocation['max_shift_px']} px search, so the two products are "
            "offset by more than the search is wide"
        )
        assert geolocation["peak_contrast"] > MIN_PEAK_CONTRAST, (
            f"{scene.name}: the correlation peak stands only "
            f"{geolocation['peak_contrast']} above the edge of the search, on a burst whose "
            "reference does carry a pattern to lock onto"
        )

        rows, cols = geolocation["subpixel_shift_m"]
        assert max(abs(rows), abs(cols)) < MAX_GEOLOCATION_SHIFT_M, (
            f"{scene.name}: the products are offset by "
            f"{geolocation['subpixel_shift_m']} m (row, column)"
        )


@pytest.mark.validation
@requires_prerequisites
@pytest.mark.parametrize("scene", SATURATED_SCENES, ids=_scene_ids(SATURATED_SCENES))
class TestSaturatedReferenceContract:
    """The claim a burst can carry when its reference reports coherence everywhere."""

    def test_a_scene_the_reference_calls_coherent_reads_coherent(
        self,
        scene: Scene,
        campaign: Callable[[Scene], dict[str, Any]],
    ) -> None:
        """Check that this package also finds the burst coherent."""
        results = campaign(scene)
        reference_median = results["per_pixel"]["median_hyp3"]

        assert reference_median > HIGH_REFERENCE_MEDIAN, (
            f"{scene.name} is declared to have a saturated reference, but HyP3's median "
            f"coherence is {reference_median}; this burst no longer exercises the coherent end"
        )
        assert results["per_pixel"]["median_ours"] > MIN_COHERENT_MEDIAN, (
            f"{scene.name}: median coherence {results['per_pixel']['median_ours']} "
            f"where HyP3 reports {reference_median}"
        )


@pytest.mark.validation
@requires_prerequisites
@requires_precise_orbit
@pytest.mark.parametrize("scene", PHASE_SCENES, ids=_scene_ids(PHASE_SCENES))
class TestPhaseContract:
    """Claims about the wrapped phase of the interferogram."""

    def test_the_phase_shows_the_same_fringes(
        self,
        scene: Scene,
        campaign: Callable[[Scene], dict[str, Any]],
    ) -> None:
        """Check that the difference to HyP3 is concentrated around one value."""
        phase = campaign(scene)["phase"]

        assert phase["resultant_length"] > MIN_PHASE_AGREEMENT, (
            f"{scene.name}: the phase differs from HyP3's with a mean resultant length "
            f"of only {phase['resultant_length']}"
        )

    def test_the_pair_is_conjugated_as_in_isce2(
        self,
        scene: Scene,
        campaign: Callable[[Scene], dict[str, Any]],
    ) -> None:
        """A reversed pair would agree with HyP3 only when the two phases are summed."""
        phase = campaign(scene)["phase"]

        assert phase["resultant_length"] > phase["conjugate_resultant_length"], (
            f"{scene.name}: the phase agrees better with HyP3's negated "
            f"({phase['conjugate_resultant_length']}) than with HyP3's "
            f"({phase['resultant_length']})"
        )

    def test_the_offset_and_ramp_stay_bounded(
        self,
        scene: Scene,
        campaign: Callable[[Scene], dict[str, Any]],
    ) -> None:
        """Check that no constant or planar phase separates the two."""
        phase = campaign(scene)["phase"]

        assert abs(phase["offset_rad"]) < MAX_PHASE_OFFSET_RAD, (
            f"{scene.name}: the phase is offset from HyP3's by {phase['offset_rad']} rad"
        )
        ramp = phase["ramp_rad_per_km"]
        assert max(abs(value) for value in ramp) < MAX_PHASE_RAMP_RAD_PER_KM, (
            f"{scene.name}: the difference to HyP3 tilts by {ramp} rad/km (row, column)"
        )


@pytest.mark.validation
@requires_prerequisites
@requires_precise_orbit
@pytest.mark.parametrize("seam", SEAMS, ids=["+".join(s.name for s in seam) for seam in SEAMS])
class TestSeamContract:
    """Claims about the phase step between neighbouring bursts."""

    def test_the_step_is_the_one_isce2_shows(
        self,
        seam: tuple[Scene, Scene],
        seam_campaign: Callable[[tuple[Scene, Scene]], dict[str, Any]],
    ) -> None:
        """Check that HyP3 steps at the seam too, by as much as this package."""
        result = seam_campaign(seam)
        ours, theirs = result["ours"]["step_rad"], result["hyp3"]["step_rad"]

        assert abs(theirs) > MIN_REFERENCE_STEP_RAD, (
            f"{result['bursts']}: HyP3 steps by only {theirs} rad at this seam, so it no "
            "longer shows a misregistration both processors share"
        )
        difference = float(wrapped_difference(np.array(ours), np.array(theirs)))
        assert abs(difference) < MAX_STEP_DIFFERENCE_RAD, (
            f"{result['bursts']}: the phase steps by {ours} rad at this seam, "
            f"HyP3's by {theirs} rad"
        )


class TestComparisonHelpers:
    """The comparison machinery itself, which the claims above depend on."""

    @staticmethod
    def _coherence_field(rng: np.random.Generator, noise: float = 0.02) -> np.ndarray:
        """Build a coherence-like field: patches of land cover, plus estimator noise."""
        patches = rng.uniform(0.15, 0.9, size=(12, 12))
        field = np.kron(patches, np.ones((8, 8)))
        return np.clip(field + rng.normal(0.0, noise, field.shape), 0.01, 1.0)

    def test_alignment_scan_finds_no_shift_between_aligned_fields(self) -> None:
        """Two noisy views of one scene, in place: the peak must sit at zero."""
        rng = np.random.default_rng(0)
        truth = self._coherence_field(rng, noise=0.0)
        ours = np.clip(truth + rng.normal(0.0, 0.03, truth.shape), 0.01, 1.0)
        theirs = np.clip(truth + rng.normal(0.0, 0.03, truth.shape), 0.01, 1.0)

        result = alignment_scan(ours, theirs, np.ones(truth.shape, dtype=bool))

        assert result["best_shift_px"] == [0, 0]
        assert max(abs(value) for value in result["subpixel_shift_px"]) < 0.2

    def test_alignment_scan_recovers_a_known_shift(self) -> None:
        """Check that the scan finds a one-pixel offset."""
        rng = np.random.default_rng(1)
        truth = self._coherence_field(rng, noise=0.0)
        ours = np.clip(truth + rng.normal(0.0, 0.03, truth.shape), 0.01, 1.0)
        # theirs[row] holds the ground ours has at row - 1.
        theirs = np.roll(ours, shift=1, axis=0)

        result = alignment_scan(ours, theirs, np.ones(truth.shape, dtype=bool))

        assert result["best_shift_px"] == [-1, 0]
        assert abs(result["subpixel_shift_px"][0] + 1.0) < 0.2
        assert abs(result["subpixel_shift_m"][0] + GRID_SPACING) < 0.2 * GRID_SPACING

    def test_rank_correlation_survives_a_change_of_estimator(self) -> None:
        """Check that rank survives a monotonic change in values."""
        rng = np.random.default_rng(2)
        ours = self._coherence_field(rng, noise=0.0)
        theirs = ours**3
        valid = np.ones(ours.shape, dtype=bool)

        stats = agreement(ours, theirs, valid)

        assert stats["spearman"] > 0.99
        assert stats["pearson"] < stats["spearman"]

    def test_erosion_drops_the_edge_of_the_valid_area(self) -> None:
        """Edge pixels are contaminated on both sides and must not be compared."""
        mask = np.zeros((20, 20), dtype=bool)
        mask[5:15, 5:15] = True

        eroded = _erode(mask, 2)

        assert eroded[7:13, 7:13].all()
        assert eroded.sum() == 6 * 6


class TestPhaseHelpers:
    """The phase comparison machinery."""

    @staticmethod
    def _fringes(
        rng: np.random.Generator, noise: float = 0.3, size: int = 300
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build a wrapped fringe pattern and a noisy copy of it."""
        rows, cols = np.mgrid[0:size, 0:size]
        truth = 0.15 * cols + 2.0 * np.sin(rows / 15)
        return np.angle(np.exp(1j * truth)), np.angle(
            np.exp(1j * (truth + rng.normal(0.0, noise, truth.shape)))
        )

    def test_a_constant_offset_is_recovered_across_the_wrap(self) -> None:
        """Check that an offset is measured whichever way the phase wraps."""
        rng = np.random.default_rng(3)
        ours, theirs = self._fringes(rng)
        theirs = np.angle(np.exp(1j * (theirs - 3.0)))

        stats = phase_agreement(ours, theirs, np.ones(ours.shape, dtype=bool))

        assert abs(stats["offset_rad"] - 3.0) < 0.02
        assert stats["resultant_length"] > 0.9
        assert stats["conjugate_resultant_length"] < 0.2
        assert max(abs(g) for g in stats["ramp_rad_per_km"]) < 0.05

    def test_the_other_sign_convention_is_detected(self) -> None:
        """A pair conjugated the other way agrees only when the phases are summed."""
        rng = np.random.default_rng(4)
        ours, theirs = self._fringes(rng)

        stats = phase_agreement(ours, -theirs, np.ones(ours.shape, dtype=bool))

        assert stats["conjugate_resultant_length"] > 0.9
        assert stats["resultant_length"] < 0.2

    def test_a_ramp_between_the_two_is_measured(self) -> None:
        """Check the plane through the difference in radians per kilometre."""
        rng = np.random.default_rng(5)
        ours, theirs = self._fringes(rng, noise=0.1, size=500)
        rows = np.arange(ours.shape[0])[:, np.newaxis]
        # 0.002 rad per 20 m row is 0.1 rad/km.
        ramped = np.angle(np.exp(1j * (ours + 0.002 * rows)))

        stats = phase_agreement(ramped, theirs, np.ones(ours.shape, dtype=bool))

        assert abs(stats["ramp_rad_per_km"][0] - 0.1) < 0.01
        assert abs(stats["ramp_rad_per_km"][1]) < 0.01
        assert stats["block_scatter_rad"] < 0.05

    def test_seam_step_is_the_circular_mean_difference(self) -> None:
        """Check the step between two views of one overlap."""
        rng = np.random.default_rng(6)
        first, second = self._fringes(rng)
        second = np.angle(np.exp(1j * (second - 0.45)))

        stats = seam_step(first, second, np.ones(first.shape, dtype=bool))

        assert abs(stats["step_rad"] - 0.45) < 0.02

    def test_hyp3_zero_and_low_coherence_are_not_compared(self) -> None:
        """Check the pixels the phase comparison excludes."""
        ours = np.full((30, 30), 1.0)
        theirs = np.full((30, 30), 1.0)
        coherence = np.full((30, 30), 0.8)
        theirs[15, 15] = 0.0
        coherence[10, 10] = 0.2

        valid = phase_valid_mask(ours, theirs, coherence, erosion_px=0)

        assert not valid[15, 15]
        assert not valid[10, 10]
        assert valid.sum() == 30 * 30 - 2

    def test_wrapped_difference_stays_within_pi(self) -> None:
        """Check that differences across the wrap stay small."""
        diff = wrapped_difference(np.array([3.1]), np.array([-3.1]))

        assert abs(diff[0] - (6.2 - 2 * np.pi)) < 1e-12
