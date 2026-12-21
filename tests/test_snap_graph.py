"""Tests for ``s1bursts.snap_graph`` — dynamic SNAP graph generation."""

from pathlib import Path
from typing import Any
from xml.etree.ElementTree import canonicalize

from lxml.etree import fromstring, tostring
from pydantic import ValidationError
import pytest

from s1bursts.errors import ConfigurationError
from s1bursts.snap_graph import (
    BackscatterConfig,
    CoherenceConfig,
    CoregisteredConfig,
    GeocodingConfig,
    GTCConfig,
    InterferogramConfig,
    RTCConfig,
    stack_band_suffixes,
    supports_coherence_options,
    xml_to_mermaid,
)

_SWISSALTI3D = Path(
    "/data/dem/swissalti3d-4326-ellipsoid.tif",
)

FIXTURES = Path(__file__).parent / "fixtures" / "snap_graphs"


# ---------------------------------------------------------------------------
# Canonicalization for golden-XML comparisons
# ---------------------------------------------------------------------------


def _normalize(xml_str: str) -> str:
    """Return a canonical XML string suitable for golden comparison.

    Strips whitespace, normalises attribute order, removes cosmetic
    differences that do not affect SNAP behaviour:

    * the ``class="com.bc.ceres.binding.dom.XppDomElement"`` attribute on
      ``<parameters>`` (sometimes present, sometimes absent in
      hand-authored SNAP XML);
    * empty ``<variables/>`` and ``<sourceBands/>`` elements (treated as
      equivalent to absent).
    """
    root = fromstring(xml_str)
    for params in root.iter("parameters"):
        params.attrib.pop("class", None)
    for parent in list(root.iter()):
        for child in list(parent):
            if (
                child.tag in {"variables", "sourceBands"}
                and len(child) == 0
                and not (child.text and child.text.strip())
            ):
                parent.remove(child)
    return canonicalize(tostring(root, encoding="unicode"), strip_text=True)


def _assert_xml_equal(expected_xml: str, actual_xml: str) -> None:
    expected = _normalize(expected_xml)
    actual = _normalize(actual_xml)
    if expected != actual:
        # Show the first divergence to make the diff readable in pytest output.
        for i, (a, b) in enumerate(zip(expected, actual, strict=False)):
            if a != b:
                ctx = 80
                start = max(0, i - ctx)
                msg = (
                    f"XML diverges at offset {i}.\n"
                    f"expected: ...{expected[start : i + ctx]}...\n"
                    f"actual:   ...{actual[start : i + ctx]}..."
                )
                raise AssertionError(msg)
        msg = "XML lengths differ but prefixes match."
        raise AssertionError(msg)


# ---------------------------------------------------------------------------
# Golden-XML tests (fixtures vs. dynamic builder)
# ---------------------------------------------------------------------------


GOLDEN_CASES = [
    pytest.param(
        "S1_SLCtoRTC.xml",
        RTCConfig(),
        id="rtc-default",
    ),
    pytest.param(
        "S1_SLCtoRTC-noML.xml",
        RTCConfig(multilook=None),
        id="rtc-no-multilook",
    ),
    pytest.param(
        "S1_SLCtoGTC.xml",
        GTCConfig(),
        id="gtc-default",
    ),
    pytest.param(
        "S1_SLCtoCoh.xml",
        CoherenceConfig(),
        id="coherence",
    ),
    pytest.param(
        "S1_SLCtoCoh-ML.xml",
        CoherenceConfig(multilook=(4, 1), window=(15, 3)),
        id="coherence-multilook",
    ),
    pytest.param(
        "S1_SLCtoIfg.xml",
        InterferogramConfig(),
        id="interferogram",
    ),
    pytest.param(
        "S1_SLCtoIfg-ML.xml",
        InterferogramConfig(multilook=(4, 1), window=(15, 3)),
        id="interferogram-multilook",
    ),
    pytest.param(
        "S1_SLCtoRTC-swissALTI3D.xml",
        RTCConfig(dem=_SWISSALTI3D, dem_name="swissALTI3D", external_dem_apply_egm=False),
        id="rtc-swissalti3d",
    ),
    pytest.param(
        "S1_SLCtoCoh-swissALTI3D.xml",
        CoherenceConfig(
            dem=_SWISSALTI3D,
            dem_name="swissALTI3D",
            window=(25, 5),
            external_dem_apply_egm=False,
        ),
        id="coherence-swissalti3d",
    ),
]


@pytest.mark.parametrize(("fixture", "config"), GOLDEN_CASES)
def test_dynamic_graph_matches_fixture(
    fixture: str,
    config: RTCConfig | GTCConfig | CoherenceConfig | InterferogramConfig,
) -> None:
    expected_xml = (FIXTURES / fixture).read_text()
    actual_xml = config.to_xml()
    _assert_xml_equal(expected_xml, actual_xml)


# ---------------------------------------------------------------------------
# Output bands
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Back-Geocoding band naming, which SNAP 14 changed


@pytest.mark.parametrize(
    ("snap_version", "expected"),
    [
        (None, ("mst", "slv1")),
        ((13, 0, 0), ("mst", "slv1")),
        ((14, 0, 0), ("ref", "sec1")),
        ((15, 1), ("ref", "sec1")),
    ],
)
def test_stack_band_suffixes(
    snap_version: tuple[int, ...] | None,
    expected: tuple[str, str],
) -> None:
    assert stack_band_suffixes(snap_version) == expected


@pytest.mark.parametrize(
    ("snap_version", "present", "absent"),
    [
        (None, ("_mst_", "_slv1_"), ("_ref_", "_sec1_")),
        ((13, 0, 0), ("_mst_", "_slv1_"), ("_ref_", "_sec1_")),
        ((14, 0, 0), ("_ref_", "_sec1_"), ("_mst_", "_slv1_")),
    ],
)
def test_interferogram_intensity_expressions_follow_the_snap_version(
    snap_version: tuple[int, ...] | None,
    present: tuple[str, ...],
    absent: tuple[str, ...],
) -> None:
    """GPT rejects the graph outright when these names are wrong for its version."""
    xml = InterferogramConfig().to_xml(snap_version=snap_version)

    for fragment in present:
        assert fragment in xml
    for fragment in absent:
        assert fragment not in xml


@pytest.mark.parametrize("config", [RTCConfig(), GTCConfig()], ids=["rtc", "gtc"])
def test_backscatter_graph_ignores_the_snap_version(config: RTCConfig | GTCConfig) -> None:
    """It names no stack bands and has no version-dependent options."""
    assert config.to_xml(snap_version=(14, 0, 0)) == config.to_xml()


# ---------------------------------------------------------------------------
# Coherence options SNAP 14 added


@pytest.mark.parametrize(
    ("snap_version", "expected"),
    [
        (None, False),
        ((13, 0, 0), False),
        ((14, 0, 0), True),
        ((15, 1), True),
    ],
)
def test_supports_coherence_options(
    snap_version: tuple[int, ...] | None,
    expected: bool,
) -> None:
    assert supports_coherence_options(snap_version) is expected


def test_coherence_graph_for_snap_14_matches_fixture() -> None:
    expected_xml = (FIXTURES / "S1_SLCtoCoh-snap14.xml").read_text()
    _assert_xml_equal(expected_xml, CoherenceConfig().to_xml(snap_version=(14, 0, 0)))


@pytest.mark.parametrize("snap_version", [None, (13, 0, 0)])
def test_coherence_options_are_left_out_before_snap_14(
    snap_version: tuple[int, ...] | None,
) -> None:
    """GPT rejects a parameter the operator does not know."""
    xml = CoherenceConfig().to_xml(snap_version=snap_version)

    assert "correctCoherenceBias" not in xml
    assert "removeLocalPhaseRamp" not in xml


def test_coherence_options_are_written_off_for_snap_14() -> None:
    """SNAP 14 defaults the bias correction on, so leaving them out is not off."""
    root = fromstring(CoherenceConfig().to_xml(snap_version=(14, 0, 0)))
    params = root.find('./node[@id="Coherence"]/parameters')

    assert params.find("correctCoherenceBias").text == "false"
    assert params.find("removeLocalPhaseRamp").text == "false"


def test_coherence_options_reach_the_graph_when_enabled() -> None:
    cfg = CoherenceConfig(correct_coherence_bias=True, remove_local_phase_ramp=True)
    root = fromstring(cfg.to_xml(snap_version=(14, 0, 0)))
    params = root.find('./node[@id="Coherence"]/parameters')

    assert params.find("correctCoherenceBias").text == "true"
    assert params.find("removeLocalPhaseRamp").text == "true"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"correct_coherence_bias": True}, "correct_coherence_bias=True"),
        ({"remove_local_phase_ramp": True}, "remove_local_phase_ramp=True"),
        (
            {"correct_coherence_bias": True, "remove_local_phase_ramp": True},
            "correct_coherence_bias=True, remove_local_phase_ramp=True",
        ),
    ],
)
@pytest.mark.parametrize("snap_version", [None, (13, 0, 0)])
def test_enabled_coherence_options_reject_a_snap_older_than_14(
    kwargs: dict[str, Any],
    match: str,
    snap_version: tuple[int, ...] | None,
) -> None:
    cfg = CoherenceConfig(**kwargs)
    with pytest.raises(ConfigurationError, match=match):
        cfg.to_xml(snap_version=snap_version)


def test_coherence_mermaid_takes_the_snap_version() -> None:
    """The diagram does not vary, but the graph behind it has to build."""
    cfg = CoherenceConfig(correct_coherence_bias=True)
    assert cfg.to_mermaid(snap_version=(14, 0, 0)) == CoherenceConfig().to_mermaid()


def test_backscatter_output_bands_rtc() -> None:
    assert RTCConfig().output_bands == ["gamma0", "scattering_area"]


def test_backscatter_output_bands_gtc() -> None:
    assert GTCConfig().output_bands == ["beta0"]


def test_coherence_output_bands() -> None:
    assert CoherenceConfig().output_bands == ["coherence"]


def test_interferogram_output_bands() -> None:
    assert InterferogramConfig().output_bands == ["ifg_real", "ifg_imag", "coherence"]


def test_interferogram_estimates_its_coherence_at_the_configured_window() -> None:
    root = fromstring(InterferogramConfig(window=(15, 3)).to_xml())
    interferogram = root.find("node[@id='Interferogram']/parameters")

    assert interferogram is not None
    assert interferogram.findtext("includeCoherence") == "true"
    assert interferogram.findtext("cohWinRg") == "15"
    assert interferogram.findtext("cohWinAz") == "3"
    assert interferogram.findtext("squarePixel") == "false"
    # One operator makes both: a second phase removal would double the heaviest stage.
    assert "Coherence" not in [node.findtext("operator") for node in root.findall("node")]


@pytest.mark.parametrize("snap_version", [None, (13, 0, 0), (14, 0, 0)])
def test_interferogram_graph_writes_no_option_of_the_coherence_operator(
    snap_version: tuple[int, ...] | None,
) -> None:
    """GPT rejects a parameter its operator does not know, and Interferogram has neither."""
    xml = InterferogramConfig().to_xml(snap_version=snap_version)

    assert "correctCoherenceBias" not in xml
    assert "removeLocalPhaseRamp" not in xml


@pytest.mark.parametrize("option", ["correct_coherence_bias", "remove_local_phase_ramp"])
def test_interferogram_config_refuses_the_options_of_the_coherence_operator(option: str) -> None:
    with pytest.raises(ValidationError):
        InterferogramConfig.model_validate({option: True})


def test_coherence_and_interferogram_configs_are_siblings() -> None:
    """Neither config is accepted where the other is expected."""
    assert not isinstance(InterferogramConfig(), CoherenceConfig)
    assert not isinstance(CoherenceConfig(), InterferogramConfig)
    assert isinstance(InterferogramConfig(), CoregisteredConfig)
    assert isinstance(CoherenceConfig(), CoregisteredConfig)


def test_interferogram_multilook_averages_the_complex_pair() -> None:
    root = fromstring(InterferogramConfig(multilook=(4, 1)).to_xml())
    multilook = root.find("node[@id='Multilook']")

    assert multilook is not None
    assert multilook.findtext("parameters/nRgLooks") == "4"
    assert multilook.findtext("parameters/nAzLooks") == "1"
    assert multilook.findtext("parameters/outputIntensity") == "false"
    no_data = root.find("node[@id='ReplaceZerosWithNoData']/sources/sourceProduct")
    assert no_data is not None
    assert no_data.get("refid") == "Multilook"


def test_interferogram_without_multilook_has_no_multilook_node() -> None:
    root = fromstring(InterferogramConfig().to_xml())

    assert root.find("node[@id='Multilook']") is None


def test_interferogram_without_zero_replacement_still_selects_its_bands() -> None:
    """Terrain-Correction would otherwise write every band the operator makes."""
    root = fromstring(InterferogramConfig(replace_zeros_with_nan=False).to_xml())
    bands = root.findall("node[@id='SelectBands']/parameters/targetBands/targetBand")

    assert [band.findtext("name") for band in bands] == ["ifg_real", "ifg_imag", "coherence"]
    assert all("int1" not in (band.findtext("expression") or "") for band in bands)
    assert root.find("node[@id='IntensityBands']") is None
    assert root.find("node[@id='BandMerge']") is None
    tc = root.find("node[@id='Terrain-Correction']/sources/sourceProduct")
    assert tc is not None
    assert tc.get("refid") == "SelectBands"


# ---------------------------------------------------------------------------
# DEM specification: external (Path) flips the demName field
# ---------------------------------------------------------------------------


def test_external_dem_path_emits_external_dem_name() -> None:
    dem = Path("/data/dem/swissalti3d-4326-ellipsoid.tif")
    cfg = RTCConfig(dem=dem, dem_name="swissALTI3D")
    xml = cfg.to_xml()
    root = fromstring(xml)
    dem_names = [el.text for el in root.iter("demName")]
    dem_files = [el.text for el in root.iter("externalDEMFile")]
    assert all(name == "External DEM" for name in dem_names)
    # Every place that emits demName also emits externalDEMFile pointing at
    # the user-provided path.
    assert all(file == str(dem) for file in dem_files)


# Previously accepted, and the products recorded the DEM as N/A.
@pytest.mark.parametrize("config_cls", [RTCConfig, GTCConfig, CoherenceConfig])
@pytest.mark.parametrize(
    "dem",
    [Path("/data/dem/swissalti3d.tif"), "/data/dem/swissalti3d.tif"],
    ids=["path", "string"],
)
def test_an_external_dem_requires_a_name(
    config_cls: type[RTCConfig | GTCConfig | CoherenceConfig], dem: Path | str
) -> None:
    with pytest.raises(ValidationError, match="dem_name is required for an external DEM"):
        config_cls(dem=dem)


# Previously accepted, and the products recorded the DEM as N/A.
@pytest.mark.parametrize("config_cls", [RTCConfig, GTCConfig, CoherenceConfig])
@pytest.mark.parametrize("name", ["", "   "], ids=["empty", "whitespace"])
def test_an_external_dem_rejects_a_blank_name(
    config_cls: type[RTCConfig | GTCConfig | CoherenceConfig], name: str
) -> None:
    with pytest.raises(ValidationError, match="must not be blank"):
        config_cls(dem=Path("/data/dem/swissalti3d.tif"), dem_name=name)


def test_replacing_zeros_is_a_geocoding_setting_every_config_inherits() -> None:
    # Previously declared on BackscatterConfig and CoherenceConfig each.
    assert GeocodingConfig.model_fields["replace_zeros_with_nan"].default is True
    assert "replace_zeros_with_nan" not in BackscatterConfig.__annotations__
    assert "replace_zeros_with_nan" not in CoherenceConfig.__annotations__


def test_a_builtin_dem_needs_no_name() -> None:
    assert RTCConfig(dem="SRTM 1Sec HGT").dem_name is None


def test_builtin_dem_emits_no_external_file() -> None:
    cfg = RTCConfig()
    root = fromstring(cfg.to_xml())
    for ext in root.iter("externalDEMFile"):
        assert ext.text is None or ext.text == ""


def test_external_dem_string_path_coerced_to_path() -> None:
    dem = "/data/dem/swissalti3d-4326-ellipsoid.tif"
    cfg = RTCConfig(dem=dem, dem_name="swissALTI3D")
    root = fromstring(cfg.to_xml())
    dem_names = [el.text for el in root.iter("demName")]
    dem_files = [el.text for el in root.iter("externalDEMFile")]
    assert all(name == "External DEM" for name in dem_names)
    assert all(file == dem for file in dem_files)


# ---------------------------------------------------------------------------
# Multilook off vs on: topology check
# ---------------------------------------------------------------------------


def test_multilook_none_skips_multilook_node() -> None:
    cfg = RTCConfig(multilook=None)
    xml = cfg.to_xml()
    root = fromstring(xml)
    operators = {n.find("operator").text for n in root.findall("./node")}
    assert "Multilook" not in operators


def test_multilook_tuple_inserts_multilook_node() -> None:
    cfg = RTCConfig(multilook=(7, 2))
    xml = cfg.to_xml()
    root = fromstring(xml)
    ml = root.find('./node[@id="Multilook"]')
    assert ml is not None
    assert ml.find("./parameters/nRgLooks").text == "7"
    assert ml.find("./parameters/nAzLooks").text == "2"


# ---------------------------------------------------------------------------
# Pydantic validation
# ---------------------------------------------------------------------------


# Previously exposed as CoherenceConfig.square_pixel.
def test_square_pixel_is_not_a_setting() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        CoherenceConfig.model_validate({"square_pixel": True})


@pytest.mark.parametrize("snap_version", [None, (13, 0, 0), (14, 0, 0)])
def test_square_pixel_is_pinned_off(snap_version: tuple[int, ...] | None) -> None:
    root = fromstring(CoherenceConfig().to_xml(snap_version=snap_version))

    assert [el.text for el in root.iter("squarePixel")] == ["false"]


def test_coherence_window_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        CoherenceConfig(window=(0, 5))


def test_config_is_frozen() -> None:
    cfg = RTCConfig()
    with pytest.raises(ValueError, match="frozen"):
        # pyrefly: ignore [read-only]
        cfg.multilook = None


def test_backscatter_config_is_abstract() -> None:
    # The shared base of RTCConfig and GTCConfig does not say which graph to build.
    with pytest.raises(TypeError, match="abstract"):
        # pyrefly: ignore [bad-instantiation]
        BackscatterConfig()


@pytest.mark.parametrize("field", ["dem_oversampling", "additional_overlap", "flatten_terrain"])
def test_gtc_config_rejects_terrain_flattening_settings(field: str) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        GTCConfig.model_validate({field: 1.0})


def test_rtc_and_gtc_graphs_differ_only_in_terrain_flattening() -> None:
    assert "Terrain-Flattening" in RTCConfig().to_xml()
    assert "Terrain-Flattening" not in GTCConfig().to_xml()
    assert "Terrain-Flattening" in RTCConfig().to_mermaid()
    assert "Terrain-Flattening" not in GTCConfig().to_mermaid()


def test_geocoding_config_is_abstract() -> None:
    # The shared base carries only the Terrain-Correction tail; it emits no
    # graph of its own, so it must not be instantiable.
    with pytest.raises(TypeError, match="abstract"):
        # pyrefly: ignore [bad-instantiation]
        GeocodingConfig()


# ---------------------------------------------------------------------------
# Mermaid round-trip
# ---------------------------------------------------------------------------


def test_mermaid_contains_expected_nodes_for_backscatter() -> None:
    cfg = RTCConfig()
    mermaid = cfg.to_mermaid()
    assert mermaid.startswith("flowchart LR")
    for op in [
        "Apply-Orbit-File",
        "ThermalNoiseRemoval",
        "Calibration",
        "TOPSAR-Deburst",
        "Multilook",
        "Terrain-Flattening",
        "ReplaceZerosWithNoData",
        "Terrain-Correction",
    ]:
        assert op in mermaid


def test_mermaid_contains_two_orbit_files_for_coherence() -> None:
    mermaid = CoherenceConfig().to_mermaid()
    assert "Apply-Orbit-File-1" in mermaid
    assert "Apply-Orbit-File-2" in mermaid
    assert "Back-Geocoding" in mermaid


def test_mermaid_passthrough_xml_to_mermaid_function() -> None:
    cfg = RTCConfig()
    direct = xml_to_mermaid(cfg.to_xml())
    assert direct == cfg.to_mermaid()


class TestGeocodingValidation:
    """Graph parameters that SNAP would only reject mid-run are checked up front."""

    @pytest.mark.parametrize("spacing", [0, -10])
    def test_rejects_non_positive_grid_spacing(self, spacing: float) -> None:
        with pytest.raises(ValidationError, match="grid_spacing"):
            RTCConfig(grid_spacing=spacing)

    @pytest.mark.parametrize("oversampling", [0, -1.5])
    def test_rejects_non_positive_dem_oversampling(self, oversampling: float) -> None:
        with pytest.raises(ValidationError, match="dem_oversampling"):
            RTCConfig(dem_oversampling=oversampling)

    def test_rejects_an_unknown_image_resampling_method(self) -> None:
        with pytest.raises(ValidationError, match="img_resampling"):
            # pyrefly: ignore [bad-argument-type]
            RTCConfig(img_resampling="LANCZOS")

    def test_rejects_an_unknown_dem_resampling_method(self) -> None:
        with pytest.raises(ValidationError, match="dem_resampling"):
            # pyrefly: ignore [bad-argument-type]
            RTCConfig(dem_resampling="MAGIC")

    def test_rejects_lower_case_resampling_method(self) -> None:
        """SNAP's parameter values are upper case; a lower-case name is silently ignored."""
        with pytest.raises(ValidationError, match="img_resampling"):
            # pyrefly: ignore [bad-argument-type]
            RTCConfig(img_resampling="bilinear_interpolation")

    @pytest.mark.parametrize(
        "method",
        [
            "NEAREST_NEIGHBOUR",
            "BILINEAR_INTERPOLATION",
        ],
    )
    def test_accepts_every_supported_image_resampling_method(self, method: str) -> None:
        # `method` is parametrized as a plain str.
        # pyrefly: ignore [bad-argument-type]
        config = RTCConfig(img_resampling=method)

        assert f"<imgResamplingMethod>{method}</imgResamplingMethod>" in config.to_xml()

    @pytest.mark.parametrize("config_cls", [RTCConfig, GTCConfig, CoherenceConfig])
    @pytest.mark.parametrize(
        "method",
        [
            "CUBIC_CONVOLUTION",
            "BISINC_5_POINT_INTERPOLATION",
            "BISINC_11_POINT_INTERPOLATION",
            "BISINC_21_POINT_INTERPOLATION",
            "BICUBIC_INTERPOLATION",
        ],
    )
    def test_refuses_image_resampling_that_blends_in_the_no_data_marker(
        self, config_cls: type[GeocodingConfig], method: str
    ) -> None:
        """These kernels weight the finite no-data marker into pixels next to missing data."""
        with pytest.raises(ValidationError, match=f"img_resampling {method} .*no-data"):
            # pyrefly: ignore [bad-argument-type]
            config_cls(img_resampling=method)

    @pytest.mark.parametrize(
        "config_cls", [RTCConfig, GTCConfig, CoherenceConfig, InterferogramConfig]
    )
    def test_refuses_delaunay_dem_resampling(self, config_cls: type[GeocodingConfig]) -> None:
        """Regression: SNAP failed on Delaunay or silently used bilinear instead."""
        with pytest.raises(
            ValidationError, match="dem_resampling DELAUNAY_INTERPOLATION is not supported"
        ):
            # pyrefly: ignore [bad-argument-type]
            config_cls(dem_resampling="DELAUNAY_INTERPOLATION")

    @pytest.mark.parametrize(
        "method",
        [
            "NEAREST_NEIGHBOUR",
            "BILINEAR_INTERPOLATION",
            "CUBIC_CONVOLUTION",
            "BISINC_5_POINT_INTERPOLATION",
            "BISINC_11_POINT_INTERPOLATION",
            "BISINC_21_POINT_INTERPOLATION",
            "BICUBIC_INTERPOLATION",
        ],
    )
    def test_accepts_every_supported_dem_resampling_method(self, method: str) -> None:
        # `method` is parametrized as a plain str.
        # pyrefly: ignore [bad-argument-type]
        config = RTCConfig(dem_resampling=method)

        assert f"<demResamplingMethod>{method}</demResamplingMethod>" in config.to_xml()

    def test_accepts_a_fine_grid_spacing(self) -> None:
        assert CoherenceConfig(grid_spacing=0.5).grid_spacing == 0.5
