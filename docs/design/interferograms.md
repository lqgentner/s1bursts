# Interferograms

`BurstProcessor.create_interferograms()` makes one geocoded interferogram per burst pair, with the bands `ifg_real`, `ifg_imag` and `coherence`. `stitch_interferograms()` in `stitch.py` joins those of one relative orbit, polarization and pair into a `StitchedInterferogram` with the wrapped `phase` and the `coherence`.

## Per-burst products

- **The real and imaginary parts are geocoded as a complex pair**, so Terrain-Correction never interpolates the phase as an angle. The stitched `phase` is the angle of the stitched complex values.
- **The coherence band is the `Interferogram` operator's own**, which equals the `Coherence` operator's estimate with its SNAP 14 bias correction and phase-ramp removal off. So it matches the coherence product of the same pair, window, phase removal and looks.
- **Multilooking averages the complex pair** after the estimator, as for coherence (see [products.md](products.md)).

## Stitching

`stitch_interferograms()` mosaics the bursts as a composite does, by the rule in [burst-overlaps.md](burst-overlaps.md), and stops there:

- **No aggregation in time.** The phases of different pairs cannot be averaged.
- **The bursts' own grid**, not an MGRS cell, because a cell border would cut fringes that unwrapping needs contiguous.
- **The name states the orbit and pair** but no burst range or hash, so that `find()` can build it from orbit and dates. The bursts are recorded in `STITCHED_BURSTS` instead and compared like a setting by the skip check (see [composites.md](composites.md)).
- **Overviews are nearest neighbour**, because GDAL would otherwise resample the wrapped angles by cubic convolution.

## Phase steps at burst seams (ESD)

The graphs coregister geometrically, from orbits and the DEM. The azimuth misregistration `dt` that leaves shows as a phase `2π f_DC dt` in every burst, where `f_DC` is the Doppler centroid of the deramped TOPS spectrum, from about -2.5 kHz to +2.5 kHz along a burst. Where two bursts overlap, they see the ground about 4.8 kHz apart, so the phase steps there, by tenths of a radian on the validation pair (as in HyP3's burst product; see `tests/fixtures/REFERENCE.md`). SNAP's own `Enhanced-Spectral-Diversity` node needs the bursts of a stack coregistered together and breaks the single-burst `TOPSAR-Deburst`, so `stitch_interferograms()` estimates and removes the shift itself, phase only, after geocoding. The `s1bursts.esd` module docstring explains the estimate.

- **One shift per pair.** On one 12-day pair of each of the 15 relative orbits over the Alpine Convention perimeter (576 bursts, orbit paths of 130-540 km, 2026), a linear and three local along-track models (8-30 s kernels) did not predict left-out burst cycles better than one constant. The drift along the longest path was at most 2.4 µs. A drift seen earlier on the Etna pair was the volcano's motion. The shifts of the 15 pairs ranged from -15.7 to +15.4 µs, within 0.25 µs of the prototype that chose the method.
- **The Doppler centroid is recorded per burst.** `create_interferograms()` fits it from the primary SLC's annotation, as a cubic in the product's map coordinates (`DOPPLER_CENTROID`), so stitching needs no SLC. The cubic matches the annotation's model within 0.15 Hz over a burst, 1e-5 rad at 15 µs. Products without the tag were never released, so there is no fallback to the SLC.
- **A block counts by its phase consistency.** The coherence estimator is biased upward at low coherence: on incoherent forest seams of orbit 22, with 12-16 effective looks, 20-33 % of pure-noise pixels exceed 0.3, and blocks of them made seams read as steps of up to 2.2 rad. A block's phase consistency `|Σz| / Σ|z|`, `z = I1 conj(I2)`, is its own coherence over hundreds of pixels, whose noise level is about `sqrt(π / 4n)`, far below 0.7 for any window, so the threshold needs no calibration. A pixel threshold at the 1 % noise tail (0.565 for 13 looks) worked as well, but depends on the window, the looks and the grid. SNAP 14's `correctCoherenceBias` subtracts `(1 - γ²) / 2N` with the nominal window size, a high-coherence approximation that moves 0.35 by about 0.01 and does not help. On the 15 orbits the gate cut the seams flagged over 0.3 rad from 1.20 to 0.47 per orbit and moved the shift by at most 0.2 µs.
- **The weighted median, not a trimmed mean.** With the gate, a 3-MAD rejection dropped only 0.4-5 % of the weight, and the median, the trimmed mean and the plain weighted mean gave the same seam steps (median 0.05 rad, 90th percentile 0.11 rad). The median needs no threshold or iteration and holds while coherent outliers, such as ground motion, carry less than half the weight.
- **QA.** The stitched raster records the shift, the blocks and seams behind it, and the median and largest step left at a seam with an accepted block (`ESD_*` tags). After the correction, 0.47 seams per orbit keep a step of 0.3-1.5 rad, each on 1-3 consistent blocks, which one shift per pair cannot explain; local motion is the likely cause. Fewer than `MIN_BLOCKS` accepted blocks leave the raster uncorrected, with `ESD_AZIMUTH_SHIFT = N/A`.
