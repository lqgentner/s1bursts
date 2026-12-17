# Validation references

`pytest -m validation` compares this package's products with products of the same bursts from two independent processors. This file describes the references, why each comparison is made the way it is, and what the measured differences mean. The suite needs CDSE and Earthdata credentials (`EOSDIS_USERNAME` and `EOSDIS_PASSWORD`, also the HyP3 login), SNAP, and `uv sync --group validation`. HyP3 products are ordered on demand, cost HyP3 credits and expire after about two weeks. Only jobs already completed under the account are used unless `regenerate_insar_reference.py --submit`, or `S1BURSTS_HYP3_SUBMIT=1` for pytest, orders new ones. The measurements are in `opera_reference.json` and `insar_reference.json`, and the bounds the tests assert are the constants at the top of `tests/test_opera_validation.py` and `tests/test_insar_validation.py`.

## OPERA RTC-S1 reference

OPERA uses the same inputs (single Sentinel-1 bursts and the Copernicus GLO-30 DEM) and the same backscatter convention (gamma-0 in linear power) but processes with ISCE3 instead of SNAP.

| | |
| --- | --- |
| Product | OPERA Level-2 RTC-S1 (`OPERA_L2_RTC-S1_V1`) and static layers (`OPERA_L2_RTC-S1-STATIC_V1`) |
| Producer | NASA/JPL, processed with ISCE3 (<https://github.com/opera-adt/RTC>) |
| Catalog | <https://doi.org/10.5067/SNWG/OPERA_L2_RTC-S1_V1> |
| Distribution | ASF DAAC, downloaded with `asf_search` (requires Earthdata credentials) |
| Product version | v1.0, part of each granule name in `opera_reference.json` |

Citation:

> NASA/JPL/OPERA. (2023). *OPERA Radiometric Terrain Corrected SAR Backscatter from Sentinel-1 validated product (Version 1)* [Dataset]. NASA Alaska Satellite Facility Distributed Active Archive Center. <https://doi.org/10.5067/SNWG/OPERA_L2_RTC-S1_V1> Date Accessed: 2026-08-18

The comparison uses these layers:

- **gamma-0:** OPERA's acquisition layer against this package's `gamma0` band.
- **area normalization factor (ANF):** OPERA's `rtc_anf_gamma0_to_beta0` static layer against this package's `scattering_area` band. Both hold the local scattering area, so this tests terrain flattening and geocoding apart from calibration and speckle.

The static layers are derived from one acquisition and encode its orbit, so the ANF is compared with this package's product of that acquisition, not of the gamma-0 one (`Scene.static_date` in `tests/opera_validation.py`, verified by `fetch_opera` in the regeneration script). Speckle makes single pixels unsuitable, so gamma-0 is averaged in linear power over 150 m blocks before it is compared (`BLOCK` and `agreement` in `tests/opera_validation.py`). `TestRadiometricContract` bounds the gamma-0 bias, its correlation and the noise-floor offset below, and `TestGeometryContract` the ANF ratio and correlation.

### Difference near the noise floor

Over the darkest targets the products diverge. At the 1st percentile of their distributions, this package reads between 0.74 dB (Aletsch VV) and 2.44 dB (Iceland VH) below OPERA, while the block medians agree within 0.07 dB. OPERA clips negative noise-corrected samples to zero before averaging, and SNAP does not, which raises OPERA's level where the signal is close to the noise. The record stores the offset per scene and polarization as `p01_dB_offset`. Gamma-0 near the noise floor is not interchangeable between the products.

## ASF HyP3 burst InSAR reference

OPERA has no coherence or phase layer, so both are checked against ASF's HyP3 burst InSAR product, which uses the same bursts and DEM but processes them with ISCE2 topsApp.

| | |
| --- | --- |
| Product | ASF HyP3 Sentinel-1 burst InSAR (`INSAR_ISCE_BURST`), 5 × 1 looks |
| Producer | ASF, using the `hyp3-isce2` plugin and ISCE2 topsApp (<https://github.com/ASFHyP3/hyp3-isce2>) |
| Guide | <https://hyp3-docs.asf.alaska.edu/guides/burst_insar_product_guide> |
| Distribution | Ordered with `hyp3_sdk` (requires Earthdata credentials and HyP3 credits) |
| Layers compared | `_corr.tif` against this package's `coherence` band, `_wrapped_phase.tif` against the angle of `ifg_real` and `ifg_imag` |
| Versions | Recorded per scene under `hyp3_job` in `insar_reference.json`, read from the product README |

Citation:

> Hogenson, K., Kristenson, H., Kennedy, J., Johnston, A., Rine, J., Logan, T., Zhu, J., Williams, F., Herrmann, J., Smale, J., & Meyer, F. (2020). *Hybrid Pluggable Processing Pipeline (HyP3): A cloud-native infrastructure for generic processing of SAR data* [Computer software]. <https://doi.org/10.5281/zenodo.4646138>

### How the coherence values differ

| | This package | HyP3 |
| --- | --- | --- |
| Calculation | Complex cross-correlation | ISCE2 `phsig.cor` phase consistency |
| Input | Single-look samples before geocoding | A 5 × 1 multilooked, Goldstein-filtered interferogram |
| Window | 25 × 5 samples | 5 × 5 multilooked pixels, equal to 25 × 5 samples |
| Uses amplitude | Yes | No |

The 5 × 1 looks give both the same window. Because of its phase filter, HyP3 usually reads higher and often reaches 1 over coherent ground, so the values are not compared one to one. The tests check that the difference has the expected sign and a bounded size at every quantile (`TestCoherenceContract`), that both rank the burst alike and line up on the ground where the reference varies (`TestPatternContract`), and that a burst the reference calls coherent reads coherent here too (`TestSaturatedReferenceContract`). `Scene.reference_has_pattern` declares which applies, and the tests check the declaration against the measurement. The record keeps quantiles rather than one offset because the difference changes with coherence.

The remaining conditions are documented where they are enforced, in `tests/insar_validation.py` unless noted: the shared 20 m grid (`LOOKS`, `GRID_SPACING`, and `_check_projection` in the regeneration script, which refuses a product in another UTM zone), the edge erosion (`EDGE_EROSION_PX`), HyP3's 0 as missing data (`valid_mask`, `phase_valid_mask`), what a peak on the edge of the alignment search means (`alignment_scan`), and the co-polarized channels HyP3 supports (`Scene.polarization`).

### Known difference: HyP3 reads higher

At the median, HyP3 reads about 0.18 higher in both scenes: +0.186 on Aletsch (0.34 against 0.19) and +0.179 on Mojave (0.99 against 0.81). On Aletsch, whose reference spans 0.25 to 0.88 between its 10th and 90th percentiles, the 60 m blocks have a rank correlation of 0.72 and the products line up within 12 m. On Mojave, HyP3's 10th percentile is already 0.94, which leaves too little variation for a ranking or an alignment, so the tests check only that the scene reads coherent.

Coherence values and thresholds do not transfer between the two products. Their spatial ordering can be compared only where the reference varies.

### Phase

Each interferogram is processed at HyP3's 5 × 1 looks and 20 m. HyP3 filters its wrapped phase with a Goldstein filter (dampening factor 0.5) and this package does not, so the two never agree pixel for pixel. The comparison therefore uses circular statistics of the difference, this package's phase minus HyP3's, where this package's coherence exceeds 0.5 (`phase_agreement` in `tests/insar_validation.py` defines each). The Etna scenes are three neighbouring IW1 bursts of the Etna tutorial pair, compared for phase only.

| | Aletsch | Mojave | Etna 092582 | Etna 092583 | Etna 092584 |
| --- | --- | --- | --- | --- | --- |
| Offset (`offset_rad`) | -0.10 rad | -0.06 rad | -0.69 rad | -0.72 rad | -0.87 rad |
| Agreement (`resultant_length`) | 0.61 | 0.93 | 0.90 | 0.88 | 0.82 |
| Agreement of the sum (`conjugate_resultant_length`) | 0.05 | 0.41 | 0.12 | 0.08 | 0.04 |
| Ramp (row, column), rad/km | -0.012, 0.003 | 0.008, -0.002 | -0.007, -0.001 | 0.019, 0.004 | -0.022, -0.003 |

Both conjugate the pair the same way, and no ramp beyond the bound separates them. Mojave's phase is nearly flat, so there the sum agrees too and only the difference tells the conventions apart.

The constant offset of -0.7 to -0.9 rad on the Etna bursts is not explained, and the tests bound it loosely (`MAX_PHASE_OFFSET_RAD`). SNAP 14.0.0 to 14.0.2 compute the phase from the annotated orbit instead of the precise one, which moves the offset by about 1.8 rad and steps the phase along each burst (see the comment at `_apply_orbit_file` in `src/s1bursts/snap_graph.py`). The phase and seam claims therefore skip under those versions, also in strict mode, and run under SNAP 13 and 14.0.3 or later; the coherence claims run under every version. Along azimuth, the Etna offset drifts by about 0.3 rad within a burst, differently in each. Both processors coregister geometrically, so they disagree slightly about the azimuth misregistration, which in TOPS mode shows as a phase that changes along the burst.

### Phase steps at burst seams

Neither this package nor HyP3's single-burst product estimates the azimuth misregistration from the burst overlaps (Enhanced Spectral Diversity, ESD). What geometric coregistration leaves steps the phase where two bursts overlap, by an amount proportional to the change of the Doppler centroid between them. Measured as the first burst minus the second on the same overlap pixels, the step is -0.36 rad here against -0.30 rad in HyP3 for 092582/092583, and -0.47 against -0.60 rad for 092583/092584. HyP3 steps the same way and by about as much, so the step is in the data rather than introduced by this package. These are per-burst products; `stitch_interferograms()` removes the step with its own ESD, which estimates one shift per pair from the stitched bursts' overlaps (see `docs/design/interferograms.md`).

## Choosing a reference

s1ard is built on SNAP, so a comparison against it would be circular.

## Regenerating a record

Regenerate every scene after a toolchain change. A record states one `_toolchain` for all its scenes, and both scripts refuse a single-scene run that would change it (`toolchain_conflict` in `tests/validation_toolchain.py`).
