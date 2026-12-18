# Burst overlaps

Within one relative orbit and date, `_mosaic.trim` drops the darkened edge of every burst and `_mosaic.mosaic_by_orbit_date` takes each remaining pixel from the burst whose data edge is farthest from it, which puts the seam on the midline of every overlap. A burst is darker towards its own data edge in range and azimuth alike, measured at -2.4 to -8.8 dB in backscatter at the outermost pixel at the default settings, with a tail of a few tenths of a dB over 10–30 px. Taking the lowest burst ID, as before, put one burst's faded edge into every composite of that orbit.

## Why the edge is dark

The darkening happens upstream of Terrain-Correction (microwave-toolbox 13.0.0 and 14.0.0 have the same code):

- `Multilook` divides the look block that straddles the edge of the valid samples by the full look count, without testing for zeros (`MultilookOp.getMeanValue`), so that block is k/n too dark.
- The SLC's own first and last valid lines are 2.6–3.7 dB dark as well.
- For coherence, `Coherence` runs before `TOPSAR-Deburst`, so its window includes the degraded samples outside the valid area.
- Terrain-Flattening divides pixel by pixel and adds nothing.
- Bilinear Terrain-Correction returns its upper-left kernel sample when one is missing, which moves the dark block about one radar pixel outward, towards far range and the last lines for backscatter.

## The seam

- **Depth is measured along grid rows and columns**, to the first and last finite pixel of each. Rows and columns are roughly range and azimuth, so this is the map-space analogue of SNAP's TOPSAR-Deburst (one azimuth line in the middle of the overlap) and TOPSAR-Merge (the slant-range midpoint per line), each of which cuts in one radar dimension. For the two parallel edges of an overlap strip, the distance along any fixed axis is proportional to the true distance, so the seam is exactly on the midline. Only the corners where range and azimuth overlaps meet are approximate. Euclidean distance would need a distance transform, which means scipy.
- **The footprint is the product's own finite pixels**, not the ESA burst polygon, which ignores the kilometre-scale terrain displacement of range edges in the Alps. Holes inside it are not edges, because only the first and last finite pixel of a row or column count. Their borders are not trimmed either, since backscatter there changes gradually with the geometry towards shadow and layover rather than fading.
- **The edge is looked for 3 km beyond the cell** (`EDGE_SEARCH_MARGIN_M`), because a cell often cuts an overlap. Depths are capped at the margin plus one pixel, which is also the depth of a run that extends to the border of the read. In an overlap no wider than twice the margin, at least one of the bursts has its edge within the margin, so its exact depth ranks against the other's, capped or not, so the rule is exact for overlaps up to 6 km. The widest measured on 80 random Alpine cells in 2023 is 4.84 km (IW2/IW3, terrain-displaced), and azimuth overlaps are about 1.8 km. Where two bursts are both capped, the tie-break decides and a warning is logged. A NaN gap that crosses the border of the read counts as an edge there, which can only matter in the same wide-overlap case. Reading a 10 km cell covers about 2.6 times its area, and each loaded burst keeps an int16 depth beside its float32 values.
- **Ties go to the lowest `(burst_id, sub_swath)`**, whatever the input order.
- **The scattering area follows the value's burst.** An RTC composite takes band 2 of the burst band 1 came from; a coherence composite takes it from the RTC product of the same burst and primary date, and refuses a burst some pixel comes from without one.

## The trim width

`auto_edge_trim_px` derives the width from the settings. Backscatter loses `2 · max(n_rg · 3.9 m, n_az · 14 m)`, two multilooked pixels. Coherence loses `max(win_rg / 2 · 3.9 m, (win_az / 2 + 1) · 14 m)`, half the window plus the dark first line. Both are divided by the grid spacing and rounded up. 3.9 m is the ground size of one 2.33 m slant-range sample at the far edge of IW1, the widest of the far edges, and 14 m is the IW azimuth line spacing. The partly valid fraction of the edge block differs from burst to burst and is in no tag, so the rule takes the worst case.

Measured on one 2023 descending Alpine acquisition (bursts 140418–140421, SNAP 14), as the pixels whose bias exceeds 0.5 dB, or 0.05 in coherence, against an overlapping burst. The rule's width is in parentheses.

| Product | Settings | Grid | Measured | Rule |
| --- | --- | --- | --- | --- |
| RTC | looks (5, 1) | 10 m | 4 | 4 |
| RTC | looks (2, 1) | 10 m | 2 | 3 |
| RTC | no multilook | 10 m | 2 | 3 |
| RTC | looks (10, 2) | 10 m | 7 | 8 |
| RTC | looks (5, 1) | 20 m | 3 (borderline at -0.55 dB) | 2 |
| RTC | looks (5, 1) | 30 m | 1 | 2 |
| Coherence | window (35, 7) | 10 m | 6 | 7 |
| Coherence | window (10, 2) | 10 m | 3 | 3 |
| Coherence | window (25, 5) | 10 m | 2–5 | 5 |

SNAP 13, ascending passes, GTC, and edges at the sea or a DEM void were not measured.

**Over-trimming is cheap, under-trimming is not.** The trim only changes pixels no deeper burst of the same orbit and date covers, the outer edges of a data take, since overlaps are split 90 px or more inside both bursts. Too wide a trim loses a 40–100 m strip there; too narrow a one leaves a stripe 1–7 dB too dark. `burst_edge_trim=False` keeps every pixel.

The width is recorded in `COMPOSITING_PARAMETERS` as the number of pixels dropped (`burst_edge_trim_px=4` for RTC at the defaults on a 10 m grid), so the skip check refuses a composite trimmed another way. The pipeline version records the mosaicking rule. The skip check derives the requested width from the setting tags the existing composite inherited from its inputs, so it still reads no input.
