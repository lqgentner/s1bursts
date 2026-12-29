<div align="center">

<img src="https://raw.githubusercontent.com/lqgentner/s1bursts/main/docs/assets/s1burst-logo.svg" alt="s1bursts" width="360">

*Sentinel-1 download, processing and compositing in Python.*

[![CI](https://github.com/lqgentner/s1bursts/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/lqgentner/s1bursts/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/lqgentner/s1bursts/graph/badge.svg?token=V6PEU2U4DW)](https://codecov.io/gh/lqgentner/s1bursts)
[![PyPI](https://img.shields.io/pypi/v/s1bursts.svg)](https://pypi.org/project/s1bursts/)
[![Python versions](https://img.shields.io/pypi/pyversions/s1bursts.svg)](https://pypi.org/project/s1bursts/)
[![SNAP](https://img.shields.io/badge/SNAP-13%20%7C%2014-blue)](https://step.esa.int/main/download/snap-download/)
[![License](https://img.shields.io/pypi/l/s1bursts.svg)](https://github.com/lqgentner/s1bursts/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23918246.svg)](https://doi.org/10.5281/zenodo.23918246)
[![pyrefly](https://img.shields.io/endpoint?url=https://pyrefly.org/badge.json)](https://github.com/facebook/pyrefly)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

</div>

s1bursts makes Sentinel-1 synthetic aperture radar (SAR) data easy to use from
Python. It searches and downloads the data from the
[Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/) (CDSE),
processes it with [ESA SNAP](https://step.esa.int/main/toolboxes/snap/) into
backscatter, coherence and interferograms, and composites backscatter and
coherence on the MGRS grid with local resolution weighting.

## Features

- **Search** the CDSE catalog by area, time window, polarization, orbit and more
- **Download** single bursts, with automatic fallback between CDSE's burst
  service and its S3 storage
- **Process** to terrain-corrected backscatter, interferometric coherence and
  geocoded interferograms, with SNAP processing graphs built from Python
  arguments
- **Composite** many acquisitions onto the 10 km MGRS grid with
  [local resolution weighting](https://lqgentner.github.io/s1bursts/user-guide/martigny-composite.html),
  which favors the acquisitions with the highest spatial resolution at each
  pixel
- **Stitch** the interferograms of neighboring bursts into one
  [map of wrapped phase](https://lqgentner.github.io/s1bursts/user-guide/etna-interferogram.html),
  correcting the phase steps between bursts
- **Store** everything on local disk or S3

## Installation

```bash
pip install s1bursts
```

Processing needs [ESA SNAP](https://step.esa.int/main/download/snap-download/)
13 or 14, and downloading a free [CDSE account](https://dataspace.copernicus.eu/).
The [installation guide](https://lqgentner.github.io/s1bursts/user-guide/installation.html)
covers both.

## Quick start

With your CDSE credentials in the environment, download and process two
acquisitions of one burst over the Aletsch glacier, 12 days apart:

```python
from s1bursts import BurstCatalog, BurstProcessor, FileManager, SearchQuery, TimeRange

fm = FileManager("data/quickstart")
catalog = BurstCatalog(fm)

bursts = catalog.search(
    SearchQuery(
        time_range=TimeRange("2022-08-01", "2022-08-13"),
        burst_id=30346,
        sub_swath="IW1",
        polarization="VV",
    )
)
catalog.download(bursts).raise_on_failure()

# "auto" geocodes each burst in its own UTM zone, here EPSG:32632.
processor = BurstProcessor(fm)
rtc = processor.create_backscatter(bursts, crs="auto").raise_on_failure()

pairs = bursts.find_pairs(baseline=12)
coherence = processor.create_coherences(pairs, crs="auto").raise_on_failure()
```

## Documentation

The [documentation](https://lqgentner.github.io/s1bursts/) has a user guide,
tutorials on real data, and the API reference.

## Development

The [contributing guide](https://lqgentner.github.io/s1bursts/user-guide/contributing.html)
covers setting up the environment with uv, the tests and other checks, and
building the documentation, locally and in CI.

## Citation

If you use s1bursts in your research, please cite it with its DOI,
[10.5281/zenodo.23918246](https://doi.org/10.5281/zenodo.23918246), which always
points to the latest release. Zenodo lists a DOI for each version, and
[`CITATION.cff`](https://github.com/lqgentner/s1bursts/blob/main/CITATION.cff)
holds the citation metadata.

s1bursts produced [GLACE Alps](https://source.coop/giuz/glace-alps), annual
coherence and backscatter composites of the European Alps. The paper describing
the dataset, including local resolution weighting of coherence, is under review
in *Scientific Data*. If you use the compositing method, please also cite the
preprint:

> Gentner, L. Q., Piermattei, L., & Wulf, H. (2026). *Annual Sentinel-1 coherence
> and backscatter composites of the European Alps for glacier mapping* [Preprint].
> EarthArXiv. https://doi.org/10.31223/X5NV66

## License

[MIT](https://github.com/lqgentner/s1bursts/blob/main/LICENSE)
