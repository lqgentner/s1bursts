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

## Phase steps at burst seams

The graphs coregister geometrically, from orbits and the DEM. What that leaves of the azimuth misregistration steps the phase where two bursts overlap, by an amount proportional to the change of the Doppler centroid between them (tenths of a radian on the validation pair, as in HyP3's burst product; see `tests/fixtures/REFERENCE.md`). SNAP's own Enhanced Spectral Diversity (ESD) node needs the bursts of a stack coregistered together and does not fit single-burst graphs.
