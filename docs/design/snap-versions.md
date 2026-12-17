# SNAP versions

`SUPPORTED_SNAP_VERSIONS` in `snap_client.py` is the source of truth for which versions are tested, and `SNAPConfig` warns when it resolves one outside that set. The CI matrix and README badge state the same list, so `tests/test_supported_snap_versions.py` fails if the three drift apart.

## Graphs that depend on the version

`SNAPConfig` resolves the version beside the `gpt` path (`snap_version()` reads the installation's `VERSION.txt`) and passes it to `to_xml(snap_version=...)`. An undetermined version logs a warning and builds the pre-14 graph. The keyword is on every config for a uniform call, though `BackscatterConfig` does not vary with it. Every operator the graphs use exists in both versions.

SNAP 14 added two `Coherence` parameters, exposed as `CoherenceConfig.correct_coherence_bias` and `remove_local_phase_ramp`. GPT rejects a parameter its operator does not know, so the graph includes them only for SNAP 14 and newer (`supports_coherence_options()`), and enabling either under an older or undetermined version raises `ConfigurationError`. Both default off but are still written, because SNAP's own default for `correctCoherenceBias` is on, hence the separate golden `S1_SLCtoCoh-snap14.xml`.

The product tags follow the graph. `COHERENCE_BIAS_CORRECTED` and `LOCAL_PHASE_RAMP_REMOVED` are `false` under SNAP 13, which has neither option, and `N/A` under an undetermined version, whose graph omits them and so gets SNAP's own default. An undetermined version therefore matches any other, in the skip check and among a composite's inputs, and so do these two tags.

`squarePixel` is pinned to `false` and not exposed, like `grSquarePixel` on `Multilook`. Under SNAP 14 (microwave-toolbox commit 988f5d74), `true` makes `CoherenceOp.initialize()` replace `cohWinAz` with `round(cohWinRg × ground-range spacing / azimuth spacing)` (and, below 1, set it to 2 and recompute the range window), so the applied window would not be the requested one and the window tags would be wrong. SNAP 13 declares the parameter but never reads it.

SNAP 14 also renamed the suffixes Back-Geocoding gives a coregistered stack's bands: `mst` became `ref`, and `slv1` became `sec1`. `Coherence` names its own output, but the interferogram graph's `BandMaths` reads the stack's intensities to mask no-data, so it picks the naming by version (`stack_band_suffixes()`), or GPT would reject it with `Undefined symbol`.

## Differences in the output

SNAP 13 and 14 do not produce identical pixels, so never mix them in one time series. Products record `PROCESSING_SOFTWARE_VERSION`, and neither the skip check nor a composite accepts two known versions.

On one burst with a shared SLC and DEM cache, the median gamma-0 difference is 1.1 % (0.05 dB, unbiased) and the 99th percentile 9.5 %. Coherence is 0.004 lower on average under SNAP 14.

Terrain-Correction is the changed operator, not Terrain-Flattening or calibration. SNAP 14 adds an undocumented bistatic residual correction to its range-Doppler geolocation that cannot be turned off: a sub-pixel azimuth shift, at most 0.05 px, that grows with range. For coherence, SNAP 14's `correctCoherenceBias` option is a second cause where it is turned on.

These differences were measured under SNAP 14.0.0, whose graphs run on the orbit annotated in the SLC instead of the precise one (below), so how much of them that explains is open.

Already ruled out: the DEM readers (`AddElevation` is bit-identical), the resampling kernels, and the near-zero floor that SNAP 13's calibration applies (SNAP-4160), which never reaches the product.

SNAP 14 also zero-fills the ragged last tile column of a *tiled-GeoTIFF source product* in `AddElevation`. This package only feeds SNAP SAFE zips, and a ragged tiled external DEM was verified to give bit-identical output, so do not pad the DEM writer.

## The annotated orbit under SNAP 14.0.0 to 14.0.2

Under SNAP 14.0.0 to 14.0.2, every operator after `Apply-Orbit-File` in a graph reads the orbit annotated in the SLC instead of the precise one, because the operator applies the orbit only when it executes, after GPF has initialized every node. The fix is merged into the 14.x branch for 14.0.3, unreleased as of December 2026, and left to upstream. The phase error is not a constant: it ramps along azimuth within each burst, so over several bursts it forms a sawtooth that steps at the seams (by up to 2 rad on a Valais orbit; 1.78 rad on average over the Aletsch validation pair). The comment at `_apply_orbit_file()` in `snap_graph.py` gives the commits and measurements. `create_interferograms()` warns when the microwave toolbox's `sar-io-ephemeris` module is older than `_ANNOTATED_ORBIT_FIXED_IN` in `snap_client.py`, read from its jar like the `snap-dem` version. Products still record only `VERSION.txt`, which a module update leaves unchanged, so they cannot tell a fixed toolbox from an affected one.

## Testing several versions in CI

The scheduled integration workflow runs inside `ghcr.io/lqgentner/s1bursts-snap`, built from `containers/Dockerfile.snap` by `.github/workflows/container.yml`. Installing SNAP per run is slow, and the Actions cache expires after seven days, the same interval as the weekly schedule, so the toolchain is installed in a pinned image instead.

The workflow runs a leg per supported version: the `legs` job holds the list, one image tag each. The first leg runs the whole suite, and the rest run `-m "integration and snap"`, because a second full leg would spend an hour re-downloading the same bursts to prove the CDSE coverage the first leg already proved. `fail-fast` is off, so a break under one version still leaves the other version's result. Each leg checks the image's `VERSION.txt` against the version its tag claims, since the tag is otherwise the only record of which SNAP ran.

Tests that invoke `gpt` carry the `snap` marker, applied by `requires_snap` in `tests/test_integration.py` together with the skip, so a new SNAP test cannot end up selected by only one of the two.

To add or bump a SNAP version, run the container workflow with `snap_version`. It defaults to the Dockerfile's `ARG SNAP_VERSION`, the version treated as primary, and only that one moves the `latest` tag. Then add or bump the image tag in the `legs` job. A dispatch of the integration workflow can set one `snap_image` to exercise a freshly built image before its tag is pinned there.

That matrix answers whether the package *runs* under each version. It does not answer whether the versions agree numerically, since the SNAP assertions check band count, CRS, no-data and finiteness, not values, nor whether the output is still correct, which is what `pytest -m validation` is for. Those bounds are toolchain-agnostic (`tests/test_opera_validation.py` asserts against constants, not against the committed record), so the validation suite can be run under any supported SNAP. The committed records stay the provenance of the SNAP version in their `_toolchain`.
