# s1bursts development setup

s1bursts is a Sentinel-1 SLC burst download and InSAR processing package, built on the CDSE APIs and ESA SNAP GPT. The [user guide](user_guide/) describes the product model and the API from a user's side. The sections below give the reasoning behind it, which users do not need.

Shared geo/IO helpers (MGRS grid, rasterio/S3 raster access, HTTP download tooling) come from the sibling [freezebase](https://github.com/lqgentner/freezebase) package — the only first-party dependency, so that s1bursts can be released on PyPI with a wheel-only dependency set (without GDAL or scipy).

Treat signatures, return types, exceptions, import paths, and documented behavior as public
API. Preserve compatibility unless a change is explicitly breaking.

## Environment

The project uses uv and supports Python 3.12–3.15. Dependencies are declared in
`pyproject.toml`, and the virtual environment is located at `.venv/`. freezebase is resolved
from PyPI like any other dependency. `.python-version` pins the interpreter of `.venv/`. CI
jobs that test a specific version pass `--python`, which takes precedence over it.

```bash
uv sync
```

The `Programming Language :: Python` classifiers are the source of truth for the supported
versions (PyPI and the README badge are built from them). `tests/test_supported_python_versions.py`
fails if the CI test matrix, `requires-python`, the lowest-bound job, Pyrefly's `python-version`,
the SNAP image's `PYTHON_VERSION` or `.python-version` drift from them, so change them together.

## Required checks

```bash
uv run pytest
uv run ruff format
uv run ruff check --fix
uv run ruff format
uv run pyrefly check
```

After every code change, run tests, Ruff formatting and linting, and Pyrefly. After changing a
Markdown or Quarto file, run Vale (see [Prose](#prose)). Rerun affected checks after fixes. Add or update tests for behavior changes. Bug fixes should include a
regression test.

```bash
uv run pytest -m integration   # network/SNAP integration tests
uv run pytest -m "integration and snap"  # only the tests that invoke SNAP gpt
uv run pytest -m validation    # scientific cross-validation against OPERA RTC-S1
```

Unit tests are fully offline: network, CDSE credentials, the burst-map lookup tables, and SNAP GPT are mocked. Tests marked `integration` require CDSE credentials and/or a local SNAP install (`SNAP_BIN`) exported into the environment. They are deselected by default via `addopts`, and skip themselves when a prerequisite is missing so the suite degrades gracefully on a partially configured machine.

Set `S1BURSTS_REQUIRE_INTEGRATION=1` to turn those skips into failures. CI sets it, because every prerequisite is provided there and a run that silently skipped everything would look the same as a passing one.

Unexpected warnings fail the suite (`filterwarnings = ["error", ...]` in `pyproject.toml`). Add a narrow `ignore` with its reason and removal condition rather than widening the filter.

### Coverage

PR patch coverage and the project-wide coverage must both be at least 90%. Check before
opening a PR:

```bash
uv run pytest -q --cov=s1bursts --cov-branch --cov-report=term-missing
```

### Prose

[Vale](https://vale.sh) checks the Markdown and Quarto files against `.vale.ini`: the Google developer style, proselint and ai-tells, with the rules that conflict with these docs turned off and the reason beside each. The `prose` job in CI runs the same check and fails on any alert, warnings included. Vale is pinned in the `dev` group, so `uv sync` installs it:

```bash
uv run vale sync                      # downloads the packages into .vale/styles
uv run vale $(git ls-files '*.md' '*.qmd')
```

When the spelling check reports a correct term, add it to `.vale/styles/config/vocabularies/s1bursts/accept.txt`. An inline comment cannot turn off a package rule, so reword a false positive or turn the rule off for that file in `.vale.ini`. A frozen user-guide page shows a text change only after it is refreshed (see the contributing page of the user guide).

### Dependency lower bounds

Every dependency's lower bound is the oldest release that installs and works on Python 3.12.
When using a newer dependency API, raise its lower bound with a justification and run:

```bash
uv sync --resolution lowest-direct --python 3.12
uv run --no-sync pytest -q
```

Keep `--no-sync`. Without it, `uv run` re-resolves the environment at the latest versions.

### Scientific validation

SNAP is the reference implementation for the processing graphs, so its output cannot be checked against itself. Product goldens show whether the output changed. `pytest -m validation` shows whether it is correct, by comparing against products of the same bursts from independent processors:

| Output | Reference | Producer |
| --- | --- | --- |
| RTC (`gamma0`, `scattering_area`) | [OPERA RTC-S1](https://hyp3-docs.asf.alaska.edu/guides/opera_rtc_product_guide/) | NASA/JPL, ISCE3 |
| Coherence (`coherence`) | [HyP3 burst InSAR](https://hyp3-docs.asf.alaska.edu/guides/burst_insar_product_guide) | ASF, ISCE2 topsApp |
| Interferogram phase (`ifg_real`, `ifg_imag`) | HyP3 burst InSAR | ASF, ISCE2 topsApp |

Both are burst-level on the same ESA burst IDs and use the same Copernicus GLO-30 DEM, so the processing chain is the substantial difference.

```bash
uv sync --group validation     # adds asf-search and hyp3-sdk
uv run --env-file .env pytest -m validation
```

Needs CDSE credentials, Earthdata credentials (`EOSDIS_USERNAME` / `EOSDIS_PASSWORD`, which are also the HyP3 login), and SNAP. Each scene downloads bursts and runs GPT, so this takes a few minutes. The committed records are `tests/fixtures/opera_reference.json` and `tests/fixtures/insar_reference.json`. Regenerate them with the `regenerate_*_reference.py` scripts beside them and review the diff, since every moved number is a change in what users receive.

HyP3 processes on demand, so its half has to be ordered first — one job per scene and per seam burst, a quarter of an hour each, paid for in HyP3 credits:

```bash
uv run --env-file .env python tests/fixtures/regenerate_insar_reference.py --submit
```

Without `--submit` the script uses jobs already completed under the account and stops if there are none. `pytest -m validation` does the same and skips instead, unless `S1BURSTS_HYP3_SUBMIT=1` says it may order them itself. Products expire about two weeks after processing and then have to be ordered again — which is why `S1BURSTS_REQUIRE_VALIDATION=1` exists, turning any skipped validation test into a failure the same way `S1BURSTS_REQUIRE_INTEGRATION` does, so that a release check fails when the campaign never ran.

[`tests/fixtures/REFERENCE.md`](tests/fixtures/REFERENCE.md) describes both reference products and the conditions each comparison depends on. For OPERA, the static layers are compared against the acquisition they were derived from, and gamma-0 is averaged in power. For HyP3, its coherence is a different estimator (phase-sigma, measured on Goldstein-filtered phase, which saturates near 1 over coherent ground), and it must be ordered at 5 × 1 looks, the setting whose estimation window matches this package's. Those are why the HyP3 comparison asserts ordering, a bounded signed offset and geolocation rather than equality of values, and why each scene declares whether its reference shows a pattern: the claims are selected from that declaration when tests are collected, so every claim a scene makes is asserted rather than skipped. HyP3's wrapped phase is Goldstein-filtered, so the phase is compared through circular statistics of the difference: one convention of conjugation and no ramp. The constant offset is recorded but not bounded, because it does not change what the fringes say and it moves with the orbit (see [SNAP versions](#snap-versions)). The neighbouring Etna bursts of the tutorial pair are compared for phase alone, and so are their overlaps in both processors: HyP3 steps at each seam as this package does, because neither applies ESD, so the step is in the data.

SNAP output is bit-reproducible run to run, and does not depend on `-q` or `-Xmx`, so a product golden can be a checksum and a CI container with fewer CPUs than a dev machine cannot move it. It is specific to one SNAP version, though (see [SNAP versions](#snap-versions)). s1ard is built on SNAP, so comparing against it is circular and validates nothing.

### External DEM handling

`prepare_dem_for_snap()` compensates for two reported SNAP bugs: an external DEM is sampled [half a pixel south-east](https://forum.step.esa.int/t/external-dem-is-sampled-half-a-pixel-off/46042) of where its georeferencing places it, and the only geoid SNAP knows is EGM96, which it [applies to the Copernicus DEM](https://forum.step.esa.int/t/copernicus-dem-built-in-path-applies-egm96-while-the-data-is-egm2008/46041) even though those heights are EGM2008. When either is fixed the compensation becomes the error, and no test would notice: the unit tests assert what the shift does for each version, not that the version is still the right one, and every other graph reads the built-in DEM rather than a file.

The half-pixel bug is fixed in the `snap-dem` module from 14.0.2 on ([SNAP-4264](https://github.com/senbox-org/snap-engine/pull/640), cherry-picked to `14.x` on 2026-10-02). The 14.0.1 tag predates the fix, and `13.x` has none. That module is updated separately from SNAP, so `VERSION.txt` still says 14.0.0 after the update. `external_dem_needs_half_pixel_shift()` therefore reads the version the module's jar declares in its manifest (`OpenIDE-Module-Specification-Version`), in the installation and in SNAP's userdir (where updates land when the installation is read-only). It reads the jar rather than NetBeans' `update_tracking` record because the conda package does not include one. `prepare_dem_for_snap()` shifts only below `EXTERNAL_DEM_FIXED_IN`. An unreadable version assumes the bug, as the older releases have it. The shift is part of the cache identity.

`TestExternalDEMSampling` therefore measures both against the installed `gpt`. Its probe ([`tests/dem_probe.py`](tests/dem_probe.py), which explains the method) is synthetic and takes seconds: three small DEMs and one target grid, sampled by `AddElevation` in one graph, with nothing downloaded. It says nothing about the *built-in* Copernicus path, which would need the tiles themselves. The external-DEM geoid is checked in its place, since both call the same `EarthGravitationalModel96`.

### The no-data marker in the graphs

`ReplaceZerosWithNoData` sits between Terrain-Flattening and Terrain-Correction and maps the SLC's zero fill onto a no-data marker, because TC otherwise averages those zeros into its interpolation kernel and biases edge pixels dark ([forum report](https://forum.step.esa.int/t/sentinel-1-slc-terrain-correction-operator-uses-zero-values-in-interpolation-instead-of-treating-them-as-no-data/45336)).

The marker is the finite `NODATA_SENTINEL` (`-2**40`), not `NaN`. TC recognizes a no-data sample only through `v == tileData.noDataValue`, which is false for every `v` when the declared value is `NaN` — so SNAP 13 never reached its no-data path and let the `NaN` poison every output pixel whose kernel touched it, eroding the footprint, while SNAP 14 tests `Double.isNaN(v)` as well and did reach it. That was the whole of the 13-vs-14 mask difference (measured at 52,892 pixels on burst 30346). A finite marker is detected by both, so bilinear in both returns its upper-left kernel sample instead of blending (SNAP's `BilinearInterpolationResampling`), and nearest neighbour never blends. The cubic and sinc kernels (`CUBIC_CONVOLUTION`, `BICUBIC_INTERPOLATION`, `BISINC_*`) detect the finite marker too, but replace only `NaN` samples with the mean of the others, so they weight the marker into every pixel next to missing data. `ResamplingMethod` therefore offers only nearest neighbour and bilinear, and `GeocodingConfig` refuses the others with the reason. Allowing them would take a `NaN` marker under SNAP 14 for those graphs, whose kernels then fill the gap with the mean.

The value has to lie outside every band's range. The backscatter and coherence bands keep only positive values (`x > 0 ? x : marker`), so any negative marker does. The real and imaginary parts of the interferogram are signed, and their magnitude stays below `2**31`, which is why the marker is `-2**40`. And it has to be exactly representable in float32, because SNAP compares the float32 sample widened to double against the double it parsed from the XML — `-1e12` and `-1e30` are not, so they would silently fail the same way `NaN` does. Powers of two written out in full satisfy both.

`_normalize_nodata()` in `snap_client.py` converts the marker to `NaN` while the staging GeoTIFF is finalized, so `NaN`-as-no-data stays the product convention and the sentinel is an implementation detail of the graph. It converts the zero fill in the same pass — see below — which is why one flag, `replace_zeros_with_nan`, gates both.

Do not move the node earlier. Terrain-Flattening divides by the simulated area without testing its input against no-data, so a finite marker placed before it is scaled into a different number and stops matching the declaration. SNAP 13's Terrain-Flattening also writes zeros of its own in layover, after any earlier node has run.

### Zeros where the DEM has no coverage

Terrain-Correction skips a tile whose DEM is entirely no-data and fills it with the band's no-data value, but writes that fill into a copy of the tile buffer it never hands back (`Tile.getRawSamples` without the matching `setRawSamples`). The copy is only taken for tiles the image edge clips, so an edge tile over a DEM void ends up in the product as exact zeros while interior tiles are correctly no-data. It is not specific to external DEMs — a coastal burst whose edge tile is all ocean does the same under the built-in Copernicus path — and SNAP 13 and 14 behave identically.

`_normalize_nodata()` in `snap_client.py` therefore also converts a pixel that is zero in *every* band into no-data. This is safe because `ReplaceZerosWithNoData` has already removed the radar-geometry zeros, so the writer receives no valid pixel that is zero. For backscatter and coherence, whose valid pixels are positive in every band, requiring *every* band masks the same pixels as requiring *any*. The interferogram needs the narrower rule: its real or imaginary part is zero wherever the phase crosses a multiple of 90°, and that must not mask the pixel. That is also why the conversion runs only with `replace_zeros_with_nan` — with the node off, zeros are data. Drop the workaround once SNAP writes its fill back.

### SNAP versions

SNAP 14 added two `Coherence` parameters, exposed as `CoherenceConfig.correct_coherence_bias` and `remove_local_phase_ramp`. GPT rejects a parameter its operator does not know, so the graph includes them only for SNAP 14 and newer (`supports_coherence_options()`), and enabling either under an older or undetermined version raises `ConfigurationError`. Both default off but are still written, because SNAP's own default for `correctCoherenceBias` is on — hence the separate golden `S1_SLCtoCoh-snap14.xml`. Every operator the graphs use exists in both versions.

`SNAPConfig` therefore resolves the version beside the `gpt` path (`snap_version()` reads the installation's `VERSION.txt`) and passes it to `to_xml(snap_version=...)`. An undetermined version logs a warning and builds the pre-14 graph. The keyword is on every config for a uniform call, though `BackscatterConfig` does not vary with it. The product tags follow the graph: `COHERENCE_BIAS_CORRECTED` and `LOCAL_PHASE_RAMP_REMOVED` are `false` under SNAP 13, which has neither option, and `N/A` under an undetermined version, whose graph omits them and so gets SNAP's own default. An undetermined version therefore matches any other, in the skip check and among a composite's inputs, and so do these two tags.

`squarePixel` is pinned to `false` and not exposed, like `grSquarePixel` on `Multilook`. Under SNAP 14 (microwave-toolbox commit 988f5d74), `true` makes `CoherenceOp.initialize()` replace `cohWinAz` with `round(cohWinRg × ground-range spacing / azimuth spacing)` (and, below 1, set it to 2 and recompute the range window), so the applied window would not be the requested one and the window tags would be wrong. SNAP 13 declares the parameter but never reads it.

The interferogram's coherence band comes from the `Interferogram` operator itself (`includeCoherence`), not from a second `Coherence` node. With `correctCoherenceBias` and `removeLocalPhaseRamp` off, the two operators give bit-identical coherence: measured under SNAP 14.0.0 on burst 30346 at the default window with both phase removals on, in radar geometry before Terrain-Correction. `Interferogram` has neither option, so `InterferogramConfig` has neither field, and its products record both tags as `false` under every version. `CoherenceConfig` and `InterferogramConfig` are siblings under `CoregisteredConfig` for that reason, and each `create_*` method refuses the other's config before GPT runs. `test_gpt_creates_interferogram` compares the band with the coherence product of the same pair, so a SNAP whose operators diverge fails there. SNAP 14's `Interferogram` also has `cohWinSizeMeters`, `subtractSeamSteps` and `gslcModeAutoDetected`. The graph writes none of them, because their defaults leave the operator unchanged and SNAP 13 would reject them.

SNAP 14 also renamed the suffixes Back-Geocoding gives a coregistered stack's bands — `mst` became `ref`, `slv1` became `sec1`. The coherence graph names none of them, because `Coherence` names its own output. The interferogram graph does, in the `BandMaths` expressions that compute the two intensities, so it picks the naming by version (`stack_band_suffixes()`). The wrong one is rejected with `Undefined symbol`.

`SUPPORTED_SNAP_VERSIONS` in `snap_client.py` is the source of truth for which versions are tested, and `SNAPConfig` warns when it resolves one outside that set. The CI matrix and README badge state the same list, so `tests/test_supported_snap_versions.py` fails if the three drift apart.

Under SNAP 14.0.0 to 14.0.2, every graph runs on the orbit annotated in the SLC, not the precise orbit it requests. `Apply-Orbit-File` moved the orbit update from `initialize()` into `doExecute()` (microwave-toolbox commit 856274776), and GPF initializes every node of a graph before it executes any, so `Back-Geocoding`, `Interferogram` and Terrain-Correction have already read the annotated orbit when it is replaced. The orbit metadata a node downstream of it receives says `-` where SNAP 13's names the POEORB file. Only a standalone `Apply-Orbit-File` run is unaffected, because its writer runs after it. The interferogram shows it as a nearly constant phase offset, since the flat-earth phase is computed from the wrong orbit: 1.78 rad on the Aletsch validation pair and 0.09 rad on Mojave against SNAP 13. With both orbits applied in a separate `gpt` run, SNAP 14 gives the phase of SNAP 13 to within 0.001 rad. Upstream fixed it on `master` (6751fc23b, 2026-11-20), but not on `14.x`.

SNAP 13 and 14 do not produce identical pixels, so never mix them in one time series. The differences below were measured with the annotated orbit in the SNAP 14 graphs, and how much of them it explains has not been measured. Products record `PROCESSING_SOFTWARE_VERSION`, and neither the skip check nor a composite accepts two known versions. On one burst with a shared SLC and DEM cache the median gamma-0 difference is 1.1 % (0.05 dB, unbiased) and p99 is 9.5 %. Coherence is 0.004 lower on average. Terrain-Correction is the changed operator, not Terrain-Flattening or calibration: SNAP 14 adds an undocumented bistatic residual correction to its range-Doppler geolocation that cannot be turned off, a sub-pixel azimuth shift (at most 0.05 px) that grows with range. Coherence has a second cause, `correctCoherenceBias`. Already ruled out: the DEM readers (`AddElevation` is bit-identical), the resampling kernels, and the near-zero floor SNAP 13's calibration applies (SNAP-4160), which never reaches the product. SNAP 14 also zero-fills the ragged last tile column of a *tiled-GeoTIFF source product* in `AddElevation`. This package only feeds SNAP SAFE zips, and a ragged tiled external DEM was verified to give bit-identical output, so do not pad the DEM writer.

### SNAP in CI

The scheduled integration workflow runs inside `ghcr.io/lqgentner/s1bursts-snap`, built from [`containers/Dockerfile.snap`](containers/Dockerfile.snap) by `.github/workflows/container.yml`. Installing SNAP per run is slow, and the Actions cache expires after seven days — the same interval as the weekly schedule — so the toolchain is installed in a pinned image instead.

More than one SNAP version is supported at a time, so the workflow runs a leg per version: the `legs` job holds the list, one image tag each. The first leg runs the whole suite, and the rest run `-m "integration and snap"`, because a second full leg would spend an hour re-downloading the same bursts to prove the CDSE coverage the first leg already proved. `fail-fast` is off, so a break under one version still leaves you the other version's result. Each leg checks the image's `VERSION.txt` against the version its tag claims — the tag is otherwise the only thing asserting which SNAP actually ran.

Tests that invoke `gpt` carry the `snap` marker, applied by `requires_snap` in `tests/test_integration.py` together with the skip, so a new SNAP test cannot end up selected by only one of the two.

To add or bump a SNAP version: run the container workflow with `snap_version` (it defaults to the Dockerfile's `ARG SNAP_VERSION`, the version treated as primary — only that one moves the `latest` tag), then add or bump the image tag in the `legs` job. A dispatch of the integration workflow can set one `snap_image` to exercise a freshly built image before its tag is pinned there.

That matrix answers whether the package *runs* under each version. It does not answer whether the versions agree numerically — the SNAP assertions check band count, CRS, nodata and finiteness, not values — nor whether the output is still correct, which is what `pytest -m validation` is for. Those bounds are toolchain-agnostic (`tests/test_opera_validation.py` asserts against constants, not against the committed record), so the validation suite can be run under any supported SNAP. The committed records stay the provenance of the SNAP version in their `_toolchain`.

To reproduce a CI run locally:

```bash
docker build -f containers/Dockerfile.snap -t s1bursts-snap:local .
docker run --rm -v "$PWD:/w" -w /w --env-file .env \
    -e SNAP_BIN=/opt/esa-snap/bin \
    -e UV_PROJECT_ENVIRONMENT=/opt/venv \
    -e S1BURSTS_REQUIRE_INTEGRATION=1 \
    s1bursts-snap:local \
    sh -c 'uv sync && uv run pytest -v -m integration'
```

`SNAP_BIN` is overridden because `.env` points at a host install, and `UV_PROJECT_ENVIRONMENT` keeps the container from overwriting the host `.venv` on the bind mount.

### Parity with CDSE's burst products

The burst extractor reproduces the products of CDSE's burst service (the raster is byte-identical on burst 30346). The GCP rows and the footprint coordinates differ on purpose, so do not "fix" them. GCP rows follow the reference script's corrected behavior, since CDSE's are one whole burst too far (-9006 where s1bursts has -4503), and `tests/safe_conformance.py` reports it as `KNOWN DEVIATION:`. Footprint coordinates are copied as the annotation's raw text, which is what CDSE delivers, whereas the reference script's XPath `number()` loses a digit. The wide footprint, blanked manifest checksums and retained out-of-burst grid points are CDSE's behavior too. Before changing what `burst_extractor.py` outputs, run `uv run --env-file .env pytest -m integration -k ReferenceConformance` and diff against CDSE instead of reasoning from the SAFE spec.

### Terminology and band names

The area Terrain-Flattening divides beta-0 by is the **local scattering area** (the CEOS-ARD SAR PFS wording, which Small et al. call contributing area, OPERA the area normalization factor and SNAP `simulatedImage`), kept only where those are external identifiers. Each band has one snake_case name, used as the graph's target band, the GeoTIFF band description and the `LAYER_NAME` tag: RTC `gamma0` and `scattering_area`, GTC `beta0`, and `coherence`. CEOS-ARD PFS SAR v1.3.1 governs, and its Composite Backscatter product covers the LRW output. Do not rename `QA-NUM` to match item 2.21 of that standard, because the token is embedded in output filenames and the `filemanager.py` discovery regexes. The `tests/fixtures/regenerate_*_reference.py` scripts read bands by description and silently fall back to band 1 on a miss, so a band rename must be made there too.

### Design decisions

- **Minimal metadata in filenames.** A name contains only the identifiers a glob needs, and settings are GeoTIFF tags. One table, `_NAME_FORMATS` in `filemanager.py`, builds and parses every name, so `find()` and `get_product_path()` cannot disagree.
- **The scattering area is stored with its backscatter**, as band 2 of every RTC GeoTIFF, never as a separate product. It is date-aligned with the acquisition by construction, and a coherence LRW composite takes it from the RTC product of the same burst and date.
- **LRW needs RTC.** Terrain effects must be corrected before weighting, so GTC products get pass composites only. Terrain flattening happens inside the SNAP graph, with no post-processing step.
- **The pair graphs multilook only on request.** `CoregisteredConfig.multilook` defaults to `None`, and the estimation window stays the only control over the looks that enter the estimator. A `Multilook` can only sit after the estimator, where it averages the complex interferogram and the coherence magnitudes: it reduces noise, not the bias of a small window. `CoherenceConfig` and `InterferogramConfig` share the field, so the interferogram's coherence band equals the coherence product at any setting. `test_gpt_stitches_multilooked_interferograms` asserts it.
- **Composites are keyed by `mgrs_code`**, since they combine several footprints. Within one relative orbit and date, bursts are mosaicked at the midline of each overlap (see [Burst overlaps](#burst-overlaps)), so seams are never averaged. The orbit-date observations are then aggregated in time.
- **The burst-ID map is optional.** Relative orbit and pass direction come from the search response or the SLC filename, so the normal workflow never opens the map. Only a hand-built burst, and the footprint of a burst found with `find(Burst)`, need it.

### Metadata tags

`product_tags.py` builds every product's tags. Its module docstring maps each tag to the CEOS-ARD metadata parameter it is named after.

- **Vocabulary, not conformance.** Tag names follow the CEOS-ARD SAR specification so a reader can look a term up. Tags without a counterpart get plain descriptive names, as OPERA does. `METADATA_VOCABULARY`, identical on every product, is the only tag that refers to the specification, and it points to the vocabulary without claiming conformance: no tag key may look like a CEOS-defined field (no `CEOS_ARD_` namespace). No conformance is assessed or claimed. Items 2.2 (data mask) and 4.3 (geolocation accuracy) are known unmet Threshold requirements. `PRODUCT_FAMILY = Composite Coherence` is this package's own term, since coherence composites fall between [InSAR] 3.8 and [CB].
- **Provenance.** `DEM` and `PROCESSING_SOFTWARE(_VERSION)` are written per burst and inherited by composites. `PIPELINE_SOFTWARE(_VERSION, _URL)` is stamped by whichever s1bursts writes the file and never inherited, because the definition of `QA-NUM` has changed between releases. `PRODUCT_LEVEL` runs L1 → L2 (burst, as OPERA's RTC-S1) → L3 (composite).
- **The DEM is recorded by name**, the SNAP name or `GeocodingConfig.dem_name`, never by path: a path is machine-specific, so a campaign processed on two machines could not be composited. A config with an external DEM and no or a blank `dem_name` therefore fails validation.
- **Every setting is a tag.** Every field of `RTCConfig`, `GTCConfig`, `CoherenceConfig` and `InterferogramConfig` is recorded under the tag `_SETTING_TAGS` names for it, so a file read on its own says how it was made and the skip check can compare it. `test_every_field_has_a_tag` fails for a field without one. Only `dem_name`, recorded through `DEM`, and the computed `standard_grid_origin` are exempt. The tags have plain descriptive names and cite no CEOS-ARD item. The settings of an external DEM are written only when `dem` is a path.
- **Every provenance field is always present**, as `N/A` (`product_tags.UNKNOWN`) when it cannot be determined, because absence is ambiguous with a file written before the tag existed. Conditional fields, such as the coherence window on a backscatter composite, are omitted instead.
- **Inherited fields must be unanimous.** `ResolutionWeighter._input_tags` reads every input and refuses inputs that differ on a setting tag, the DEM or a known SNAP version (see [Composite inputs](#composite-inputs)), so a composite records every setting tag of its inputs, in every layer. Where inputs differ only by an undetermined SNAP version, the version and the tags that depend on it are `N/A`. Any other tag is carried forward only where all inputs agree. `COMPOSITING_PARAMETERS` is built from the arguments of the `compose_*` call, never from a configuration object.
- **Not emitted:** decibel-stored data (a composite still tagged `BACKSCATTER_SCALING` or `CQM_SCALING = decibel` counts as made with other settings), a conversion equation on coherence or `QA-NUM`, a data-mask description of `QA-NUM`, and composite or NRB wording on a per-burst product. Backscatter bands have the unit `linear power` (the PFS wording), and dimensionless bands none. The `BACKSCATTER_CONVENTION` tag stays `Power`, as the metadata specification enumerates it.
- **Backfilling tags.** Burst products are plain tiled GeoTIFFs and can be retagged in place, also on S3: `rasterio_open(path, "r+")` stages through `TMPDIR` and fails without a writable one, `rewrite_tiff()` holds the uncompressed raster in memory. Composites are COGs, which a metadata write would turn into plain GeoTIFFs, so regenerate them instead.

### Burst overlaps

Within one relative orbit and date, `_mosaic.trim` drops the darkened edge of every burst and `_mosaic.mosaic_by_orbit_date` takes each remaining pixel from the burst whose data edge is farthest from it, which puts the seam on the midline of every overlap. A burst is darker towards its own data edge in range and azimuth alike, measured at -2.4 to -8.8 dB in backscatter at the outermost pixel at the default settings, with a tail of a few tenths of a dB over 10–30 px. Taking the lowest burst ID, as before, put one burst's faded edge into every composite of that orbit.

The darkening happens upstream of Terrain-Correction (microwave-toolbox 13.0.0 and 14.0.0 have the same code): `Multilook` divides the look block that straddles the edge of the valid samples by the full look count, without testing for zeros (`MultilookOp.getMeanValue`), so that block is k/n too dark. The SLC's own first and last valid lines are 2.6–3.7 dB dark as well. For coherence, `Coherence` also runs before `TOPSAR-Deburst`, so its window includes the degraded samples outside the valid area. Terrain-Flattening divides pixel by pixel and adds nothing. Bilinear Terrain-Correction returns its upper-left kernel sample when one is missing, which moves the dark block about one radar pixel outward, towards far range and the last lines for backscatter.

- **Depth is measured along grid rows and columns**, to the first and last finite pixel of each. Rows and columns are roughly range and azimuth, so this is the map-space analogue of SNAP's TOPSAR-Deburst (one azimuth line in the middle of the overlap) and TOPSAR-Merge (the slant-range midpoint per line), each of which cuts in one radar dimension. For the two parallel edges of an overlap strip, the distance along any fixed axis is proportional to the true distance, so the seam is exactly on the midline. Only the corners where range and azimuth overlaps meet are approximate. Euclidean distance would need a distance transform, which means scipy.
- **The footprint is the product's own finite pixels**, not the ESA burst polygon, which ignores the kilometre-scale terrain displacement of range edges in the Alps. Holes inside it are not edges, because only the first and last finite pixel of a row or column count. Their borders are not trimmed either, since backscatter there changes gradually with the geometry towards shadow and layover rather than fading.
- **The edge is looked for 3 km beyond the cell** (`EDGE_SEARCH_MARGIN_M` in `_mosaic`), because a cell often cuts an overlap. Depths are capped at the margin plus one pixel, which is also the depth of a run that extends to the border of the read. In an overlap no wider than twice the margin, at least one of the bursts has its edge within the margin, so its exact depth ranks against the other's, capped or not, so the rule is exact for overlaps up to 6 km. The widest measured on 80 random Alpine cells in 2023 is 4.84 km (IW2/IW3, terrain-displaced), and azimuth overlaps are about 1.8 km. Where two bursts are both capped, the tie-break decides and a warning is logged. A NaN gap that crosses the border of the read counts as an edge there, which can only matter in the same wide-overlap case. Reading a 10 km cell covers about 2.6 times its area, and each loaded burst keeps an int16 depth beside its float32 values.
- **Ties go to the lowest `(burst_id, sub_swath)`**, whatever the input order.
- **The scattering area follows the value's burst.** An RTC composite takes band 2 of the burst band 1 came from; a coherence composite takes it from the RTC product of the same burst and primary date, and refuses a burst some pixel comes from without one.
- **The trim width follows the settings** (`_mosaic.auto_edge_trim_px`). Backscatter loses `2 · max(n_rg · 3.9 m, n_az · 14 m)`, two multilooked pixels. Coherence loses `max(win_rg / 2 · 3.9 m, (win_az / 2 + 1) · 14 m)`, half the window plus the dark first line. A multilooked coherence or interferogram has both causes and loses the wider of the two. Both are divided by the grid spacing and rounded up. 3.9 m is the ground size of one 2.33 m slant-range sample at the far edge of IW1, the widest of the far edges, and 14 m is the IW azimuth line spacing. The partly valid fraction of the edge block differs from burst to burst and is in no tag, so the rule takes the worst case. Measured on one 2023 descending Alpine acquisition (bursts 140418–140421, SNAP 14), as the pixels whose bias exceeds 0.5 dB or 0.05 in coherence against an overlapping burst: RTC (5, 1) at 10 m 4 (rule 4), (2, 1) 2 (3), none 2 (3), (10, 2) 7 (8), (5, 1) at 20 m 3 (2, borderline at -0.55 dB) and at 30 m 1 (2); coherence (35, 7) 6 (7), (10, 2) 3 (3), (25, 5) 2–5 (5). SNAP 13, ascending passes, GTC, and edges at the sea or a DEM void were not measured.
- **Over-trimming is cheap, under-trimming is not.** The trim only changes pixels no deeper burst of the same orbit and date covers, the outer edges of a data take, since overlaps are split 90 px or more inside both bursts. Too wide a trim loses a 40–100 m strip there; too narrow a one leaves a stripe 1–7 dB too dark. `burst_edge_trim=False` keeps every pixel.
- **Recorded in `COMPOSITING_PARAMETERS`** as the number of pixels dropped (`burst_edge_trim_px=4` for RTC at the defaults on a 10 m grid), so the skip check refuses a composite trimmed another way. The pipeline version records the mosaicking rule. The skip check derives the requested width from the setting tags the existing composite inherited from its inputs, so it still reads no input.

### Composite inputs

Differences that would make a composite wrong are refused: a CRS, pixel size or sub-pixel grid offset other than the cell's (the read window is computed in the cell's coordinates against each source's transform, so it would read the wrong pixels), a mixed DEM, mixed processing settings or SNAP versions (the composite records one of each), and a mixed polarization or coherence baseline (a composite's filename includes one of each) raise `InconsistentInputsError`. It is a `ValueError` but deliberately not a `CompositeError`: such inputs fail every cell they are given to, so a loop over cells must stop at them rather than record one failure per cell. A missing input, including an observation without a matching RTC scattering area, is a `CompositeInputError`, since it affects only the cells that observation covers.

An undetermined SNAP version (`N/A`) matches any, as in the skip check, while an absent version tag is a difference. A coherence LRW composite compares the RTC products that supply the scattering area of one of its observations among themselves on their settings, which come from another config than the coherence's, and with the coherence inputs on the DEM and the SNAP version. RTC products that weight no observation are not compared. Pass composites compare the inputs of every direction they build with each other, before the first write, so neither direction is written when they differ. The composite of a direction skipped as existing counts as one more input: its measurement file's setting tags, DEM and SNAP version must agree too, under the same rules, so a call cannot add a direction that disagrees with the one already on disk. Its own burst inputs are not read, since they may have been deleted. When every direction exists, nothing is built and nothing is compared.

### Skipping existing products

With `overwrite=False`, `settings_check.py` compares an existing product's tags with the request and raises `ProductSettingsMismatchError` on a difference. It stops the batch rather than being recorded per item, because changed settings affect every product of a call. Per-burst products compare every setting tag (`_BURST_SETTING_KEYS`), with the requested values taken from the builders that write them, so formatting cannot differ, and `PROCESSING_SOFTWARE_VERSION` with the running SNAP version. Composites compare each layer's grid with the target geobox and `COMPOSITING_PARAMETERS`, but nothing inherited, so a skip reads no input.

A missing tag is a difference like any other: a file that does not record a compared setting, such as one written before s1bursts recorded it, raises rather than being skipped unchecked. Another known SNAP version raises like another setting, since SNAP 13 and 14 outputs differ. An undetermined version, recorded or running, is not compared, and neither are `COHERENCE_BIAS_CORRECTED` and `LOCAL_PHASE_RAMP_REMOVED`, which follow it. `SNAPConfig` already warns when it cannot determine the version or resolves an untested one. `PIPELINE_SOFTWARE_VERSION` is not compared. `BurstProcessor` checks all existing products before the first GPT run.

### Stitched interferograms

`stitch_interferograms()` joins the per-burst interferograms of one relative orbit, polarization and pair into a `StitchedInterferogram`, written to `comp_dir`. It trims and mosaics as a composite does, with the same `_mosaic` helpers, and then stops. It doesn't aggregate in time, because the phases of different pairs cannot be averaged. It also keeps the bursts' own grid instead of an MGRS cell, because a cell border would cut fringes that unwrapping needs contiguous. The phase is taken from the selected real and imaginary parts as the last step, and the overviews are built by nearest neighbour, since a wrapped angle cannot be averaged.

- **The name states the orbit and pair, not the extent.** A relative orbit has no fixed set of bursts, so the bursts are a setting like any other: recorded in `STITCHED_BURSTS` and compared by the skip check. One `comp_dir` therefore contains one extent per orbit and pair, and a request for other bursts raises `ProductSettingsMismatchError` unless `overwrite=True`. The name has no burst range, because a selection need not be contiguous. It has no hash either, because `find()` could then no longer build the name from orbit and dates.
- **The skip check reads no input**, as for composites. It compares `STITCHED_BURSTS` and `BURST_EDGE_TRIM_PX`, deriving the requested trim from the setting tags the existing file inherited, and it checks every existing raster of a call before the first is written.
- **Inputs must be unanimous** under the rules of [Composite inputs](#composite-inputs), through the same `_agreed_tags`. Polarization is part of the group, so two polarizations of one pair give two rasters.
- **Tags are built for the stitched raster.** `stitched_interferogram_metadata()` stamps `PIPELINE_SOFTWARE(_VERSION, _URL)` and `PRODUCT_LEVEL = L3` itself and inherits only the setting tags, the DEM and the SNAP version.
- **The trim is the one of a coherence product made with the same settings**, the window's rule and, if multilooked, the wider of it and the multilook's.
- **The mosaic is built in blocks** of `_BLOCK` pixels and written block by block, so memory does not grow with the number of bursts. Each burst's coherence band is read whole once, one burst at a time, to find the first and last finite pixel of each row and column (`_mosaic.EdgeExtents`). Those extents give the exact edge depth inside any block. The depth is therefore not capped at a search margin as in a composite, and two bursts are never tied beyond it. The output is identical to mosaicking the whole extent at once. The block cache of GDAL (`GDAL_CACHEMAX`, 5 % of RAM by default) holds the largest share of the memory a stitch takes.

## Releasing

Versions come from git tags via `hatch-vcs`, so there is no version string to edit. Record
changes in [`CHANGELOG.md`](CHANGELOG.md) under `## Unreleased` as you go, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

The project is pre-1.0, so minor releases may contain breaking changes, but they must be
labeled. Mark behavior changes with **Breaking:** and show the before/after so downstream
call sites can be updated from the entry alone.

A new backward-compatible feature is a **minor** bump, and a pure bug fix with no new public
API is a **patch**.

The release PR moves the `## Unreleased` entries under the new version and date, and
bumps `version` and `date-released` in [`CITATION.cff`](CITATION.cff) to match.
`tests/test_citation.py` fails until both agree. Zenodo archives every published GitHub
Release under the concept DOI in `CITATION.cff` and reads its metadata from that file.

## Code style guidelines

### Docstrings

- Use NumPy-style docstrings for all public functions, classes, and methods.
- Avoid `Examples` and `Notes` sections, and omit implementation details callers do not need.
- Private helpers, fixtures, and test doubles need only a one-line summary.

Docstrings are the source for the [Great Docs](https://posit-dev.github.io/great-docs/)
API reference, which renders them with `parser: numpy`. That parser passes
docstring bodies through to Quarto verbatim, so RST inline markup is never
interpreted.

A `References` section renders as a numbered list when each entry starts
`.. [N]`, and bare URLs in it are linked automatically. The renderer matches
those entries with a regular expression that spans one HTML-free paragraph, so **any
markup inside an entry silently breaks the whole block**.

Because methods render onto their class's page, put the `References` section on
the class only and cite it from the methods as `[1]`, rather than repeating the
bibliography in each one.

### Comments

- Keep comments brief and explain why, not what.
- Describe current behavior. Only regression-test comments may reference the former bug, for example
  `# Previously raised IndexError for a scalar geometry query.`

### Type checking

- Python 3.12+ annotations: `type X = ...` instead of `TypeVar`, `collections.abc` instead of
  `typing` for collection types, `X | None` instead of `Optional[X]`.
- Pyrefly runs under the `strict` preset on `src/s1bursts` and `tests`. Keep casts and
  `# pyrefly: ignore[code]` suppressions to a minimum, and give each one a comment
  saying why.
- Only annotate what Pyrefly cannot infer on its own (function arguments, return values, empty
  collections).

### Imports

- Place imports at the top of the file in the standard import section.
- Start every module with `from __future__ import annotations`.
