# Composite inputs and skipping existing products

## Composite inputs

Differences that would make a composite or a stitched interferogram wrong are refused with `InconsistentInputsError`:

- a CRS, pixel size or sub-pixel grid offset other than the cell's, since the read window is computed in the cell's coordinates against each source's transform, so it would read the wrong pixels;
- a mixed DEM, mixed processing settings or mixed SNAP versions, since the composite records one of each;
- a mixed polarization or coherence baseline, since a composite's filename includes one of each.

`InconsistentInputsError` is a `ValueError` but deliberately not a `CompositeError`: such inputs fail every cell they are given to, so a loop over cells must stop at them rather than record one failure per cell. A missing input, including an observation without a matching RTC scattering area, is a `CompositeInputError`, since it affects only the cells that observation covers.

An undetermined SNAP version (`N/A`) matches any, as in the skip check, while an absent version tag is a difference. A coherence LRW composite compares the RTC products that supply the scattering area of one of its observations among themselves on their settings, which come from another config than the coherence's, and with the coherence inputs on the DEM and the SNAP version. RTC products that weight no observation are not compared.

Pass composites compare the inputs of every direction they build with each other, before the first write, so neither direction is written when they differ. The composite of a direction skipped as existing counts as one more input: its measurement file's setting tags, DEM and SNAP version must agree too, under the same rules, so a call cannot add a direction that disagrees with the one already on disk. Its own burst inputs are not read, since they may have been deleted. When every direction exists, nothing is built and nothing is compared.

## Skipping existing products

With `overwrite=False`, `settings_check.py` compares an existing product's tags with the request and raises `ProductSettingsMismatchError` on a difference. It stops the batch rather than being recorded per item, because changed settings affect every product of a call.

Per-burst products compare every setting tag (`_BURST_SETTING_KEYS`), with the requested values taken from the builders that write them, so formatting cannot differ, and `PROCESSING_SOFTWARE_VERSION` with the running SNAP version. Composites compare each layer's grid with the target geobox and `COMPOSITING_PARAMETERS`, and stitched interferograms their `STITCHED_BURSTS`, `BURST_EDGE_TRIM_PX` and `ESD`, but nothing inherited, so a skip reads no input.

A missing tag is a difference like any other: a file that does not record a compared setting, such as one written before s1bursts recorded it, raises rather than being skipped unchecked. Another known SNAP version raises like another setting, since SNAP 13 and 14 outputs differ. An undetermined version, recorded or running, is not compared, and neither are `COHERENCE_BIAS_CORRECTED` and `LOCAL_PHASE_RAMP_REMOVED`, which follow it. `SNAPConfig` already warns when it cannot determine the version or resolves an untested one. `PIPELINE_SOFTWARE_VERSION` is not compared.

`BurstProcessor` checks all existing products before the first GPT run, so a mismatch stops the batch before hours of processing rather than after.
