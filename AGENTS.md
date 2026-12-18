# s1bursts development guide

s1bursts downloads Sentinel-1 SLC bursts from the CDSE APIs and turns them into RTC, GTC, coherence and interferogram products with ESA SNAP GPT. It composites the first three per MGRS cell and stitches interferograms per orbit and pair. Its main method is local resolution weighting (LRW): composites weight each acquisition by how finely it resolves the terrain at each pixel, following Small et al. (2022), with an extension to coherence. The [user guide](user_guide/) explains the product model and the API.

This file is loaded into every agent session, so each line costs context. A short reason belongs in the comment next to the code it explains. Reasoning that spans modules, measurements and ruled-out causes go in `docs/design/`, one file per topic, which agents read on demand. Add at most a pointer here.

## Principles

- **Public API.** Signatures, return types, exceptions, import paths and documented behavior are public. Keep them compatible unless a change is explicitly breaking (see [Releasing](#releasing)).
- **Wheel-only dependencies.** s1bursts is released on PyPI without GDAL or scipy. Shared raster, grid and download helpers come from [freezebase](https://github.com/lqgentner/freezebase), the only first-party dependency. A dependency without wheels for every supported Python is a blocker.
- **Core methods, not a workflow suite.** Prefer making existing methods correct and clear over adding orchestration such as batch runners, run reports or retry logic. Users write their own loops.
- **SNAP bugs go upstream.** Document the cause next to the code it affects. Work around a bug only when it corrupts output badly and upstream has no fix, and record which SNAP version fixes it, so the workaround can be removed.
- **Never mix SNAP versions.** SNAP 13 and 14 give different pixels. Products record the version, and neither the skip check nor a composite accepts two known versions. `SUPPORTED_SNAP_VERSIONS` in `snap_client.py` is the source of truth.
- **LRW is built on the scattering area.** RTC products store the local scattering area as their `scattering_area` band, which supplies the weights. Coherence composites take it from the RTC product of the same burst and date, and GTC products get pass composites only.
- **Settings are recorded in GeoTIFF tags.** Filenames contain only identifiers. `_SETTING_TAGS` in `product_tags.py` maps each config field to a GeoTIFF tag, which the skip check (`settings_check.py`) and composites compare. A new field needs a tag.
- **Describe downstream use generically.** Do not name private downstream projects in code, docs, issues or commits. Describe their use cases generically.

## Where the design is explained

| Topic | Location |
| --- | --- |
| No-data marker, zero fill over DEM voids | `docs/design/nodata.md` |
| SNAP version gates, 13 vs 14 differences, CI legs | `docs/design/snap-versions.md` |
| External DEM half-pixel and geoid workarounds | `dem.prepare_dem_for_snap`, `snap_client.EXTERNAL_DEM_FIXED_IN` |
| Burst extractor parity with CDSE | `burst_extractor.py` module docstring |
| Product design, band names, metadata tags | `docs/design/products.md`, `product_tags.py` module docstring |
| Composite input checks, skipping existing products | `docs/design/composites.md` |
| LRW method, weights and quality layers | `resolution_weighter.py` module docstring, `user_guide/15-resolution-weighting.qmd` |
| Burst-edge trim and overlap seams | `docs/design/burst-overlaps.md` |
| Misplaced last geolocation grid row (IPF 003.10) | `docs/design/geolocation-grid.md` |
| Interferograms, stitching and seam phase | `docs/design/interferograms.md` |
| Error classes and which ones stop a batch | `errors.py` module docstring |
| Validation against OPERA and HyP3 | `tests/fixtures/REFERENCE.md` |

## Environment

The project uses uv and supports Python 3.12–3.15. `uv sync` creates `.venv/`, and `.python-version` pins its interpreter.

The `Programming Language :: Python` classifiers in `pyproject.toml` are the source of truth for the supported versions. `tests/test_supported_python_versions.py` fails when the CI matrix, `requires-python`, Pyrefly, the SNAP image or `.python-version` drift from them. To add a Python version, check that it installs from wheels with `uv sync --python <ver> --no-build`, and upgrade only the packages that need it with `uv lock --upgrade-package`.

## Checks

Run these after every code change, and rerun them after fixes:

```bash
uv run pytest
uv run ruff format
uv run ruff check --fix
uv run ruff format
uv run pyrefly check
```

- Add or update tests for behavior changes. A bug fix includes a regression test.
- Unit tests run offline: network, credentials, the burst map and SNAP are mocked. Unexpected warnings fail the suite. Add a narrow `ignore` with its reason rather than widening the filter.
- Patch and project coverage must both stay at 90 % or more: `uv run pytest --cov=s1bursts --cov-branch --cov-report=term-missing`.
- After changing a Markdown or Quarto file, run Vale. When it reports a correct term, add it to `.vale/styles/config/vocabularies/s1bursts/accept.txt`. An inline comment cannot turn off a package rule, so reword a false positive or turn the rule off for that file in `.vale.ini`. A frozen user-guide page shows a text change only after it is refreshed (see `user_guide/17-contributing.qmd`).

  ```bash
  uv run vale sync
  uv run vale $(git ls-files '*.md' '*.qmd')
  ```

### Integration and validation tests

```bash
uv run --env-file .env pytest -m integration              # CDSE and SNAP
uv run --env-file .env pytest -m "integration and snap"   # only the tests that run gpt
uv run --env-file .env pytest -m validation               # against OPERA RTC-S1 and HyP3 InSAR
```

These need CDSE credentials, and SNAP through `SNAP_BIN`. Validation also needs Earthdata credentials and `uv sync --group validation`. Missing prerequisites skip a test, and `S1BURSTS_REQUIRE_INTEGRATION=1` or `S1BURSTS_REQUIRE_VALIDATION=1` turns those skips into failures. Tests that run `gpt` take the `requires_snap` decorator in `tests/test_integration.py`.

Without a local SNAP, run the tests in the CI image:

```bash
docker build -f containers/Dockerfile.snap -t s1bursts-snap:local .
docker run --rm -v "$PWD:/w" -w /w --env-file .env \
    -e SNAP_BIN=/opt/esa-snap/bin -e UV_PROJECT_ENVIRONMENT=/opt/venv \
    -e S1BURSTS_REQUIRE_INTEGRATION=1 \
    s1bursts-snap:local sh -c 'uv sync && uv run pytest -m integration'
```

`SNAP_BIN` overrides the host path in `.env`, and `UV_PROJECT_ENVIRONMENT` keeps the container from overwriting the host `.venv` on the bind mount.

SNAP output is bit-reproducible for one version, so golden products are checksums. The validation records (`tests/fixtures/*_reference.json`) are regenerated with the `regenerate_*_reference.py` scripts beside them. Review their diff, since every changed number changes what users receive.

### Dependency lower bounds

Each lower bound is the oldest release that installs and works on Python 3.12. When code uses a newer dependency API, raise the bound, give the reason, and run:

```bash
uv sync --resolution lowest-direct --python 3.12
uv run --no-sync pytest -q
git checkout uv.lock && uv sync
```

Keep `--no-sync`: without it, `uv run` re-resolves to the latest versions. The resolution rewrites `uv.lock`, so restore it afterwards and redo the intended lock change. Never add `--frozen`, which ignores `--resolution`.

## Pull requests

- **Review AI-written changes before creating a PR.** Run a code review (for example `/code-review`) on the diff, fix what it finds, and only then open the PR.
- The description is short: a summary, a few one-line change bullets and a test plan. Put details in the changelog or the issue.

## Releasing

Versions come from git tags through `hatch-vcs`. Record changes in `CHANGELOG.md` under `## Unreleased` as you go, following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

The project is pre-1.0: a backward-compatible feature is a minor release, and a bug fix without new public API is a patch release. A minor release may contain breaking changes, but they are marked **Breaking:** with a before/after example that lets callers update their code.

The release PR moves the `## Unreleased` entries under the new version and date, and updates `version` and `date-released` in `CITATION.cff`, which `tests/test_citation.py` checks.

## Code style

- Modules start with `from __future__ import annotations`. Imports go at the top.
- Use Python 3.12+ annotations: `type X = ...`, `collections.abc`, `X | None`. Annotate only what Pyrefly cannot infer. Pyrefly runs in strict mode, so keep casts and `# pyrefly: ignore[code]` to a minimum, each with a comment saying why.
- Public functions, classes and methods have NumPy-style docstrings, without `Examples` or `Notes` sections and without implementation details callers do not need. Private helpers and test doubles need only a one-line summary.
- The API reference renders docstrings verbatim with Great Docs, so RST inline markup is not interpreted. A `References` section uses `.. [N]` entries without any markup inside them. Put it on the class only, and cite it from the methods as `[1]`.
- Comments explain why, not what, and describe current behavior. Only regression-test comments mention the former bug.
- The user guide leaves out the exception raised for input that the text already rules out.
