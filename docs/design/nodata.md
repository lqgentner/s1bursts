# No-data in the SNAP graphs

Products mark no-data as `NaN` by default (`SNAPConfig.rasterio_profile` can set another value). Inside the SNAP graphs a finite marker is used instead, and `_normalize_nodata()` in `snap_client.py` converts both the marker and SNAP's leftover zero fill to the product's no-data while the staging GeoTIFF is finalized. One flag, `replace_zeros_with_nan`, gates both.

## The marker

`ReplaceZerosWithNoData` sits between Terrain-Flattening and Terrain-Correction and maps the SLC's zero fill onto a no-data marker, because TC otherwise averages those zeros into its interpolation kernel and biases edge pixels dark ([forum report](https://forum.step.esa.int/t/sentinel-1-slc-terrain-correction-operator-uses-zero-values-in-interpolation-instead-of-treating-them-as-no-data/45336)).

The marker is the finite `NODATA_SENTINEL` (`-2**40`), not `NaN`. TC recognizes a no-data sample only through `v == tileData.noDataValue`, which is false for every `v` when the declared value is `NaN`. SNAP 13 therefore never reached its no-data path and let the `NaN` poison every output pixel whose kernel touched it, eroding the footprint, while SNAP 14 tests `Double.isNaN(v)` as well and did reach it. That was the whole of the 13-vs-14 mask difference (measured at 52,892 pixels on burst 30346).

A finite marker is detected by both versions, so bilinear in both returns its upper-left kernel sample instead of blending (SNAP's `BilinearInterpolationResampling`), and nearest neighbour never blends. The cubic and sinc kernels (`CUBIC_CONVOLUTION`, `BICUBIC_INTERPOLATION`, `BISINC_*`) detect the finite marker too, but replace only `NaN` samples with the mean of the others, so they weight the marker into every pixel next to missing data. `ResamplingMethod` therefore offers only nearest neighbour and bilinear, and `GeocodingConfig` refuses the others with the reason. Allowing them would take a `NaN` marker under SNAP 14 for those graphs, whose kernels then fill the gap with the mean.

The value has to meet two conditions:

- **Outside every band's range.** Each band's `ReplaceZerosWithNoData` expression keeps only positive values (`x > 0 ? x : marker`), so any negative marker does, and `test_the_no_data_marker_cannot_match_a_valid_sample` asserts that form for every graph. A signed band cannot be added without revisiting the marker.
- **Exactly representable in float32.** SNAP compares the float32 sample widened to double against the double it parsed from the XML. `-1e12` and `-1e30` are not representable, so they would silently fail the same way `NaN` does.

Powers of two written out in full satisfy both. The magnitude, `2**40`, is left over from the removed interferogram, whose signed bands reached `2**31`. It was kept so the golden graphs did not move.

## Where the node sits

Do not move the node earlier. Terrain-Flattening divides by the simulated area without testing its input against no-data, so a finite marker placed before it is scaled into a different number and stops matching the declaration. SNAP 13's Terrain-Flattening also writes zeros of its own in layover, after any earlier node has run.

## Zeros where the DEM has no coverage

Terrain-Correction skips a tile whose DEM is entirely no-data and fills it with the band's no-data value, but writes that fill into a copy of the tile buffer it never hands back (`Tile.getRawSamples` without the matching `setRawSamples`). The copy is only taken for tiles the image edge clips, so an edge tile over a DEM void ends up in the product as exact zeros while interior tiles are correctly no-data. It is not specific to external DEMs: a coastal burst whose edge tile is all ocean does the same under the built-in Copernicus path. SNAP 13 and 14 behave identically.

`_normalize_nodata()` therefore also converts a pixel that is zero in *every* band into no-data. This is safe because `ReplaceZerosWithNoData` has already removed the radar-geometry zeros, so the writer receives no valid pixel that is zero. For the current products, whose valid pixels are positive in every band, requiring *every* band masks the same pixels as requiring *any*. It is kept as the narrower rule, so that a band which can legitimately be zero never masks the others. That is also why the conversion runs only with `replace_zeros_with_nan`: with the node off, zeros are data. Drop the workaround once SNAP writes its fill back.
