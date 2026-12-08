# s1bursts development setup

s1bursts is a Sentinel-1 SLC burst download and InSAR processing package, built on the CDSE APIs and ESA SNAP GPT. The [user guide](user_guide/) describes the product model and the API from a user's side. This file gives the rules for changing the package and says where the code explains the reasoning behind them.

Shared geo/IO helpers (MGRS grid, rasterio/S3 raster access, HTTP download tooling) come from the sibling [freezebase](https://github.com/lqgentner/freezebase) package, the only first-party dependency. s1bursts is released on PyPI with a wheel-only dependency set, so don't add GDAL or scipy.

Treat signatures, return types, exceptions, import paths, and documented behavior as public
API. Preserve compatibility unless a change is explicitly breaking.

## Environment

The project uses uv and supports Python 3.12–3.15. `.python-version` pins the interpreter of `.venv/`, and CI jobs that test another version pass `--python`.

```bash
uv sync
```

The `Programming Language :: Python` classifiers are the source of truth for the supported versions. `tests/test_supported_python_versions.py` names every other place that states them and fails when one drifts, so change them together.

## Required checks

```bash
uv run pytest
uv run ruff format
uv run ruff check --fix
uv run ruff format
uv run pyrefly check
```

After every code change, run tests, Ruff formatting and linting, and Pyrefly. After changing a Markdown or Quarto file, run Vale (see [Prose](#prose)). Rerun affected checks after fixes. Add or update tests for behavior changes. Bug fixes should include a regression test.

```bash
uv run pytest -m integration              # CDSE and SNAP
uv run pytest -m "integration and snap"   # only the tests that run gpt
uv run pytest -m validation               # against OPERA RTC-S1 and HyP3 burst InSAR
```

Unit tests are offline: network, CDSE credentials, the burst-map lookup tables, and SNAP GPT are mocked. Integration and validation tests need credentials in the environment and SNAP (`SNAP_BIN`). They are deselected by default and skip themselves when a prerequisite is missing. `S1BURSTS_REQUIRE_INTEGRATION=1` and `S1BURSTS_REQUIRE_VALIDATION=1` turn those skips into failures (`tests/conftest.py`). Decorate a test that runs `gpt` with `requires_snap` from `tests/test_integration.py`, which applies the `snap` marker and the skip together.

Unexpected warnings fail the suite. Don't widen the filter: add a narrow `ignore` to `filterwarnings` in `pyproject.toml`, with its reason and removal condition.

### Coverage

Patch coverage must be at least 90% (checked on PRs), and so must project-wide coverage (`fail_under` in `pyproject.toml`). Check before opening a PR:

```bash
uv run pytest -q --cov=s1bursts --cov-branch --cov-report=term-missing
```

### Prose

Vale checks the Markdown and Quarto files against `.vale.ini`, and the `prose` job in CI fails on any alert, warnings included.

```bash
uv run vale sync                      # downloads the packages into .vale/styles
uv run vale $(git ls-files '*.md' '*.qmd')
```

When the spelling check reports a correct term, add it to `.vale/styles/config/vocabularies/s1bursts/accept.txt`. An inline comment can't turn off a package rule, so reword a false positive or turn the rule off for that file in `.vale.ini`. A frozen user-guide page shows a text change only after it is refreshed (see "Frozen tutorials" in `user_guide/17-contributing.qmd`).

### Dependency lower bounds

Every dependency's lower bound is the oldest release that installs and works on Python 3.12.
When using a newer dependency API, raise its lower bound with a justification and run:

```bash
uv sync --resolution lowest-direct --python 3.12
uv run --no-sync pytest -q
```

Keep `--no-sync`. Without it, `uv run` re-resolves the environment at the latest versions.

### Scientific validation

SNAP is the reference implementation of the graphs, so its output can't be checked against itself. `pytest -m validation` compares the products with those of the same bursts from independent processors: RTC with OPERA RTC-S1 (ISCE3), and coherence and interferogram phase with ASF HyP3 burst InSAR (ISCE2). [`tests/fixtures/REFERENCE.md`](tests/fixtures/REFERENCE.md) describes both references, what each comparison asserts and why, and the measured differences. Don't compare with s1ard, which is built on SNAP.

```bash
uv sync --group validation     # adds asf-search and hyp3-sdk
uv run --env-file .env pytest -m validation
uv run --env-file .env python tests/fixtures/regenerate_insar_reference.py --submit
```

It needs CDSE credentials, Earthdata credentials (`EOSDIS_USERNAME` / `EOSDIS_PASSWORD`, which are also the HyP3 login), and SNAP. HyP3 products are ordered on demand, cost HyP3 credits and expire after about two weeks. Without `--submit`, or `S1BURSTS_HYP3_SUBMIT=1` for pytest, only jobs already completed under the account are used. Regenerate `opera_reference.json` and `insar_reference.json` with the `regenerate_*_reference.py` scripts beside them and review the diff, since every moved number is a change in what users receive.

SNAP output is bit-reproducible run to run and doesn't depend on `-q` or `-Xmx`, but it is specific to one SNAP version (see [SNAP versions](#snap-versions)).

### External DEM handling

`prepare_dem_for_snap()` in `dem.py` compensates for two SNAP bugs, explained in its docstring: SNAP samples an external DEM half a pixel off, and EGM96 is the only geoid it knows. The half-pixel bug is fixed from version 14.0.2 of the `snap-dem` module, which SNAP updates without changing `VERSION.txt`, so `snap_dem_module_version()` reads the module's jar and `EXTERNAL_DEM_FIXED_IN` in `snap_client.py` sets the boundary. Once SNAP fixes either bug, the compensation becomes the error, and no unit test notices. `TestExternalDEMSampling` in `tests/test_integration.py` does, by measuring the installed `gpt` with the probe in `tests/dem_probe.py`. Run it after any SNAP or module update.

### No-data in the graphs

`ReplaceZerosWithNoData` maps the SLC's zero fill onto the finite `NODATA_SENTINEL` (`-2**40`) between Terrain-Flattening and Terrain-Correction. `_normalize_nodata()` in `snap_client.py` turns the marker, and the all-band zeros Terrain-Correction writes over DEM voids, into `NaN` in the product. The comments at `NODATA_SENTINEL`, `_REFUSED_IMAGE_RESAMPLING` and the `ReplaceZerosWithNoData` nodes in `snap_graph.py`, and in `_normalize_nodata()`, give the reasons. Don't move the node before Terrain-Flattening, don't make the marker `NaN`, and keep the cubic and sinc image kernels refused.

### SNAP versions

`SNAPConfig` resolves the installed version (`snap_version()` reads `VERSION.txt`) and passes it to `to_xml(snap_version=...)`. An undetermined version logs a warning and builds the SNAP 13 graph. GPT rejects a parameter or band name the running version doesn't know, so write anything that differs between versions through a helper keyed on the version, as `supports_coherence_options()` and `stack_band_suffixes()` in `snap_graph.py` do. `SUPPORTED_SNAP_VERSIONS` in `snap_client.py` lists the tested versions, and `tests/test_supported_snap_versions.py` holds the CI matrix and the README badge to it.

SNAP 13 and 14 don't produce identical pixels, so never mix them in one time series. Products record `PROCESSING_SOFTWARE_VERSION`, and neither the skip check nor a composite accepts two known versions. An undetermined version (`N/A`) matches any, and so do `COHERENCE_BIAS_CORRECTED` and `LOCAL_PHASE_RAMP_REMOVED`, which follow it. The comment at `SUPPORTED_SNAP_VERSIONS` gives the measured differences. Under SNAP 14.0.0 to 14.0.2, every graph runs on the orbit annotated in the SLC instead of the precise one, a SNAP bug left to upstream (see the comment at `_apply_orbit_file()` in `snap_graph.py`).

### SNAP in CI

The scheduled integration workflow runs in `ghcr.io/lqgentner/s1bursts-snap`, built from [`containers/Dockerfile.snap`](containers/Dockerfile.snap) by `.github/workflows/container.yml`, with one leg per SNAP version. The comments in both workflows explain the setup.

To add or bump a SNAP version, run the container workflow with `snap_version` (only the Dockerfile's `ARG SNAP_VERSION` moves the `latest` tag), then add or bump the image tag in the `legs` job of `integration.yml`. A dispatch of the integration workflow can set `snap_image` to test a new image before its tag is pinned. The matrix shows whether the package runs under each version, not whether the output is correct, which only `pytest -m validation` checks.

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

The burst extractor reproduces the products of CDSE's burst service. Its GCP rows and footprint coordinates differ from CDSE's or from the reference script's on purpose, so don't "fix" them: the docstrings of `burst_extractor.py`, `_build_footprint()` and `_diff_gcps()` in `tests/safe_conformance.py` give the reasons. Before changing what `burst_extractor.py` outputs, run `uv run --env-file .env pytest -m integration -k ReferenceConformance` and diff against CDSE instead of reasoning from the SAFE spec.

### Terminology and band names

The area Terrain-Flattening divides beta-0 by is the **local scattering area**, the CEOS-ARD wording. Its other names (see the `resolution_weighter.py` module docstring) appear only where they are external identifiers. Each band of a per-burst or stitched product has one snake_case name, used as the graph's target band, the GeoTIFF band description and the `LAYER_NAME` tag: `gamma0` and `scattering_area`, `beta0`, `coherence`, `ifg_real` and `ifg_imag`, and `phase`. CEOS-ARD PFS SAR v1.3.1 governs, and its Composite Backscatter product covers the LRW output. Don't rename `QA-NUM` to match item 2.21 of that standard, because the token is embedded in output filenames and the `filemanager.py` discovery regexes. `read_aligned()` in `tests/raster_comparison.py` reads bands by description and silently falls back to band 1 on a miss, so check the validation code after renaming a band.

### Design decisions

- **Minimal metadata in filenames.** A name contains only the identifiers a glob needs, and settings are GeoTIFF tags. One table, `_NAME_FORMATS` in `filemanager.py`, builds and parses every name, so `find()` and `get_product_path()` can't disagree.
- **The scattering area is stored with its backscatter**, as band 2 of every RTC GeoTIFF, never as a separate product, so it is date-aligned with the acquisition. A coherence LRW composite takes it from the RTC product of the same burst and primary date.
- **LRW needs RTC.** Terrain effects must be corrected before weighting, so GTC products get pass composites only.
- **The pair graphs multilook only on request.** A `Multilook` can only follow the estimator, where it reduces noise but not the bias of a small window, so the window stays the control over the looks (see `CoregisteredConfig`).
- **Composites are keyed by `mgrs_code`**, since they combine several footprints.

### Metadata tags

`product_tags.py` builds every product's tags, and its module docstring maps each CEOS-ARD-named tag to its metadata parameter.

Tag names borrow the CEOS-ARD SAR vocabulary without claiming conformance, which isn't assessed: items 2.2 (data mask) and 4.3 (geolocation accuracy) are known unmet. So no tag key may look like a CEOS-defined field (no `CEOS_ARD_` namespace), and `METADATA_VOCABULARY` is the only tag that refers to the specification. Don't emit decibel-stored data, a conversion equation on coherence or `QA-NUM`, a data-mask description of `QA-NUM`, or composite or NRB wording on a per-burst product.

`_SETTING_TAGS` gives each config field a tag, and `test_every_field_has_a_tag` fails for a field without one. Every provenance tag is always written, as `N/A` (`UNKNOWN`) when it can't be determined. The DEM is recorded by name, never by path, so that a campaign processed on two machines can be composited. Composites and stitched rasters inherit `DEM`, `PROCESSING_SOFTWARE(_VERSION)` and the setting tags from inputs that must agree on them. `PIPELINE_SOFTWARE(_VERSION, _URL)` is stamped by the s1bursts that writes the file and never inherited, because the definition of `QA-NUM` has changed between releases. `COMPOSITING_PARAMETERS` is built from the arguments of the `compose_*` call, never from a config.

Per-burst products are plain tiled GeoTIFFs and can be retagged in place, also on S3, where `rasterio_open(path, "r+")` needs a writable `TMPDIR`. Composites are COGs, which a metadata write turns into plain GeoTIFFs, so regenerate them instead.

### Burst overlaps

Within one relative orbit and date, each burst loses its darkened edge and each overlap is split at its midline, never averaged. `_mosaic.py` holds the rule for composites and stitched interferograms alike, and its module docstring, `auto_edge_trim_px()`, `edge_depth()`, `EDGE_SEARCH_MARGIN_M` and `mosaic_at_midline()` explain it, with the measurements behind it. Depth is measured along grid rows and columns, because a Euclidean distance would need a distance transform and so scipy. The trim width is recorded (`burst_edge_trim_px` in `COMPOSITING_PARAMETERS`, `BURST_EDGE_TRIM_PX` on a stitched raster), so the skip check refuses an existing product once the rule changes.

### Composite inputs and skipping existing products

Inputs that would make a composite or stitched raster wrong, such as another grid, DEM, setting or known SNAP version, raise `InconsistentInputsError`. It is a `ValueError` but deliberately not a `CompositeError`, so a loop over cells stops at it, while a missing input is a `CompositeInputError` and fails only its cells. The `errors.py` module docstring and `_agreed_tags()` in `resolution_weighter.py` give the rules.

With `overwrite=False`, `settings_check.py` compares an existing product's tags with the request, and a difference, or a compared tag the file doesn't record, raises `ProductSettingsMismatchError`, which stops the batch. Per-burst products compare every setting tag and the SNAP version. Composites and stitched rasters compare only their grid and their own parameters, so a skip reads no input. Every existing product of a call is checked before the first GPT run or write, so keep that order in a new `create_*` or `compose_*` method.

### Stitched interferograms

`stitch_interferograms()` in `stitch.py` mosaics the per-burst interferograms of one orbit, polarization and pair as a composite does, and stops there. It doesn't aggregate in time, because the phases of different pairs can't be averaged, and it keeps the bursts' own grid, because an MGRS cell border would cut fringes that unwrapping needs contiguous. The name states the orbit and pair but no burst range or hash, so that `find()` can build it from orbit and dates. The bursts are recorded in `STITCHED_BURSTS` instead and compared like a setting.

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
`tests/test_citation.py` fails until both agree.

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
