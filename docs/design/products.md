# Products, band names and metadata tags

## Design decisions

- **Minimal metadata in filenames.** A name contains only the identifiers a glob needs, and settings are GeoTIFF tags. One table, `_NAME_FORMATS` in `filemanager.py`, builds and parses every name, so `find()` and `get_product_path()` cannot disagree.
- **The scattering area is stored with its backscatter**, as band 2 of every RTC GeoTIFF, never as a separate product. It is date-aligned with the acquisition by construction, and a coherence LRW composite takes it from the RTC product of the same burst and date.
- **LRW needs RTC.** Terrain effects must be corrected before weighting, so GTC products get pass composites only. Terrain flattening happens inside the SNAP graph, with no post-processing step.
- **No Multilook in the coherence graph.** The estimation window is the only control over the looks. A multilook after the estimator would only average coherence magnitudes.
- **Composites are keyed by `mgrs_code`**, since they combine several footprints. Within one relative orbit and date, bursts are mosaicked at the midline of each overlap (see [burst-overlaps.md](burst-overlaps.md)), so seams are never averaged. The orbit-date observations are then aggregated in time.
- **The burst-ID map is optional.** Relative orbit and pass direction come from the search response or the SLC filename, so the normal workflow never opens the map. Only a hand-built burst, and the footprint of a burst found with `find(Burst)`, need it.

## Terminology and band names

The area Terrain-Flattening divides beta-0 by is the **local scattering area** (the CEOS-ARD SAR PFS wording, which Small et al. call contributing area, OPERA the area normalization factor and SNAP `simulatedImage`), kept only where those are external identifiers.

Each band has one snake_case name, used as the graph's target band, the GeoTIFF band description and the `LAYER_NAME` tag: RTC `gamma0` and `scattering_area`, GTC `beta0`, and `coherence`. The `tests/fixtures/regenerate_*_reference.py` scripts read bands by description and silently fall back to band 1 on a miss, so a band rename must be made there too.

CEOS-ARD PFS SAR v1.3.1 governs, and its Composite Backscatter product covers the LRW output. Do not rename `QA-NUM` to match item 2.21 of that standard, because the token is embedded in output filenames and the `filemanager.py` discovery regexes.

## Metadata tags

`product_tags.py` builds every product's tags. Its module docstring maps each tag to the CEOS-ARD metadata parameter it is named after.

- **Vocabulary, not conformance.** Tag names follow the CEOS-ARD SAR specification so a reader can look a term up. Tags without a counterpart get plain descriptive names, as OPERA does. `METADATA_VOCABULARY`, identical on every product, is the only tag that refers to the specification, and it points to the vocabulary without claiming conformance: no tag key may look like a CEOS-defined field (no `CEOS_ARD_` namespace). No conformance is assessed or claimed. Items 2.2 (data mask) and 4.3 (geolocation accuracy) are known unmet Threshold requirements. `PRODUCT_FAMILY = Composite Coherence` is this package's own term, since coherence composites fall between [InSAR] 3.8 and [CB].
- **Provenance.** `DEM` and `PROCESSING_SOFTWARE(_VERSION)` are written per burst and inherited by composites. `PIPELINE_SOFTWARE(_VERSION, _URL)` is stamped by whichever s1bursts writes the file and never inherited, because the definition of `QA-NUM` has changed between releases. `PRODUCT_LEVEL` runs L1 → L2 (burst, as OPERA's RTC-S1) → L3 (composite).
- **The DEM is recorded by name**, the SNAP name or `GeocodingConfig.dem_name`, never by path: a path is machine-specific, so a campaign processed on two machines could not be composited. A config with an external DEM and no or a blank `dem_name` therefore fails validation.
- **Every setting is a tag.** Every field of `RTCConfig`, `GTCConfig` and `CoherenceConfig` is recorded under the tag `_SETTING_TAGS` names for it, so a file read on its own says how it was made and the skip check can compare it. `test_every_field_has_a_tag` fails for a field without one. Only `dem_name`, recorded through `DEM`, and the computed `standard_grid_origin` are exempt. The tags have plain descriptive names and cite no CEOS-ARD item. The settings of an external DEM are written only when `dem` is a path.
- **Every provenance field is always present**, as `N/A` (`product_tags.UNKNOWN`) when it cannot be determined, because absence is ambiguous with a file written before the tag existed. Conditional fields, such as the coherence window on a backscatter composite, are omitted instead.
- **Inherited fields must be unanimous.** `ResolutionWeighter._input_tags` reads every input and refuses inputs that differ on a setting tag, the DEM or a known SNAP version (see [composites.md](composites.md)), so a composite records every setting tag of its inputs, in every layer. Where inputs differ only by an undetermined SNAP version, the version and the tags that depend on it are `N/A`. Any other tag is carried forward only where all inputs agree. `COMPOSITING_PARAMETERS` is built from the arguments of the `compose_*` call, never from a configuration object.
- **Not emitted:** decibel-stored data (a composite still tagged `BACKSCATTER_SCALING` or `CQM_SCALING = decibel` counts as made with other settings), a conversion equation on coherence or `QA-NUM`, a data-mask description of `QA-NUM`, and composite or NRB wording on a per-burst product. Backscatter bands have the unit `linear power` (the PFS wording), and dimensionless bands none. The `BACKSCATTER_CONVENTION` tag stays `Power`, as the metadata specification enumerates it.
- **Backfilling tags.** Burst products are plain tiled GeoTIFFs and can be retagged in place, also on S3: `rasterio_open(path, "r+")` stages through `TMPDIR` and fails without a writable one, `rewrite_tiff()` holds the uncompressed raster in memory. Composites are COGs, which a metadata write would turn into plain GeoTIFFs, so regenerate them instead.
