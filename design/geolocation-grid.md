# Misplaced last row of the geolocation grid

`_stage_slc()` in `snap_client.py` hands SNAP a repaired copy of an SLC burst whose last geolocation grid row is misplaced. `_geolocation.py` holds the check and the repair. The stored SLC stays as CDSE delivered it.

## The defect

Products of IPF 003.10 (in operation 2019-06-26 to 2020-01-29) often annotate the last row of the geolocation grid (line `numberOfLines - 1` of the slice) with a latitude and longitude 18 to 22 km along track from its true position. The row's azimuth time, slant range time and height are correct: its slant range times match the row before it to within 3e-11 s, and its azimuth time follows the line timing. Only the position is wrong, by about twice the spacing of the rows before it.

SAR-MPC confirmed in December 2026, in a reply through CDSE support, that the defect is known and that IPF 003.20 fixed it. The reply calls it an issue of IPF versions "before 003.10", which from its other dates means before 003.20. According to the reply, the change record for 003.20 updates the geolocation grid without changing focusing or timing: it gives each ground control point its own height, and in SLC products it corrects the latitude, longitude and height of each point to agree with its slant range and azimuth time. The first change is why earlier versions keep the height constant along a row (see below). The record is not published, but the [SAR-MPC IPF version history](https://sar-mpc.eu/processor/ipf/) gives the dates each version was in operation. According to SAR-MPC, any product processed before IPF 003.20 went into operation on 2020-01-29 may be affected, and there is no plan to reprocess them.

A CDSE burst keeps every point of its parent's grid, with the line numbers shifted to the burst. Every burst of an affected slice therefore carries the misplaced row, but only for the last burst of the slice is it inside the burst. SNAP interpolates the scene's map extent from the grid, so it maps that burst's last lines to a position about 20 km too far along track. Terrain-Correction then loses the last 5 km of the burst, about a quarter of its area. A composite shows a strip with fewer observations along every slice boundary.

## How often it occurs

IPF 003.10 and 003.20 slices at eight sites covered both hemispheres, the equator, 78° N, both sides of the antimeridian, IW and EW, and the polarizations VV, VH, HH and HV. The last row was misplaced in IW2 and IW3 of every IPF 003.10 slice but one, and in IW1 of one. It was never misplaced in the EW slice, or in any slice of IPF 003.20. A slice of IPF 003.10 can be clean in every swath, and SAR-MPC does not rule out earlier versions, although no IPF 002.91 slice in the sample was affected. The IPF version therefore cannot decide, and every burst is checked instead.

## Check and repair

Each point of the last row is placed again from the annotation itself: at zero Doppler on the annotated orbit at its azimuth time, at the slant range of its slant range time, and at its annotated height. The orbit is a degree-5 polynomial over the eight nearest state vectors, and Newton's method solves for latitude and longitude. This reproduces every row of the IPF 003.20 and 003.30 grids in the sample to within 2 cm, and the correct last rows of IPF 003.10 as well.

A row is rewritten when one of its points lies more than 8 km from its solution. Misplaced rows lie 18 km or more from it. The interior rows of IPF 002.91 and 003.10 deviate by up to 3 km from their solution at the annotated height, which those versions keep constant along a row. Interior rows are never changed. The repaired row is therefore consistent with the orbit at its height, not with the terrain placement of the rows before it, and may lie up to about 3 km from where IPF 003.10 would have placed it. The extent SNAP derives from it matches the unaffected years (see below), so this does not crop the burst.

The check reads the annotation and costs a few milliseconds per burst. A burst that needs the repair is copied uncompressed into the job's temporary directory, which takes about a second for an IW burst. The repair changes the latitude and longitude of the last row in the swath annotation and nothing else.

Every burst of an affected slice is repaired, since the grid of each other burst includes the same row outside its lines, yet SNAP ignores such rows and their products stay the same: burst 168 359502 IW2 VV of 2019-07-05, the first burst of the next slice, came out bit-identical. Telling the bursts apart would rely on how CDSE shifts the line numbers, for a saving of a second each.

An SLC whose annotation cannot be read or whose zip is damaged is staged as stored, with a warning. SNAP then rejects it for that burst alone, as it did before, where an exception from the check would stop the whole batch.

## Alternatives

- **Dropping the row.** The last burst of a slice would keep no grid row after its first line, so SNAP would extrapolate its whole extent. Not tried.
- **Extrapolating from the two rows before.** This misses by up to 2.2 km in steep terrain, where the rows' heights differ. At a mid-swath point of burst 168 359501 IW2, the orbit solution lies 0.35 km from where the IPF 003.30 annotation of 2020 puts the burst's end, and extrapolation 2.3 km.
- **Repairing by IPF version.** It would repair slices that are correct and could miss affected versions before 003.10, and the check is cheap enough to run on all.

## Effect on the products

For the last burst of a slice, the repair restores the RTC extent: on burst 168 359501 IW2 VV of 2019-07-05 the valid area grows from 1,422 to 1,865 km², which matches the same burst in other years. The coherence product of a pair kept its extent with and without the repair, but its LRW weights come from the RTC product of the same burst, so a composite lost the strip in both.

Where both versions have data, γ⁰ differs by a median of 2 % (0.06 to 0.10 dB MAD) and coherence by 0.0004, without shift or bias. This is most likely SNAP sampling the DEM differently once the scene extent changes, not a geolocation change: a burst reprocessed unchanged is bit-identical, and two different repairs of the same burst differ by the same amount.

The Doppler centroid model of an interferogram (`esd.py`) is fitted from the staged SLC and so uses the repaired row, where it had used the misplaced one as an outlier. Interferograms of a pair made before and after the repair can therefore carry models fitted from different grids; recreate them together.

The perpendicular baseline (`baseline.py`) reads the stored SLC, misplaced row included, and changes by at most 0.1 m with the repair. It is left unchanged.
