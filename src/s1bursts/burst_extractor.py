"""Extract Sentinel-1 bursts from parent SLC products in CDSE S3.

The implementation was inspired by CDSE's
`Sentinel-1 burst extractor v1.3
<https://github.com/eu-cdse/utilities/blob/main/sentinel1_burst_extractor.sh>`_.
The script is retained as a provenance reference, not a validation source;
products served by CDSE's burst endpoint define the expected behavior.

The extractor provides a fallback for bursts that CDSE's OData endpoint cannot
serve. Its output follows the structure of CDSE's own single-burst products,
and ``tests/test_integration.py`` compares the two routes where they overlap.

The following properties of CDSE burst products are retained:

- ``manifest.safe`` byte-stream ``size`` attributes and ``checksum`` values are
  blanked, not recomputed, because the edited files no longer match the parent
  product's values.
- The geolocation grid keeps every point of the parent product with its line
  numbers shifted to the burst origin, so points outside the burst window carry
  negative or out-of-range line numbers. SNAP tolerates this and uses the grid
  for interpolation only.
- The manifest footprint is derived from the whole shifted grid, so an interior
  burst inherits a footprint wider than its own extent.

GCP rows deliberately differ from CDSE: they follow the reference script's
corrected behavior, since CDSE's are one whole burst too far (-9006 where this
extractor has -4503), and ``tests/safe_conformance.py`` reports the offset as a
``KNOWN DEVIATION``. Footprint coordinates are copied as the annotation's raw
text, as CDSE delivers them, where the reference script's XPath ``number()``
loses a digit. ``tests/safe_conformance.py`` checks these rules independently of
the extractor. Before changing the output, diff it against CDSE with
``uv run --env-file .env pytest -m integration -k ReferenceConformance`` rather
than reasoning from the SAFE specification.
"""

from __future__ import annotations

from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
import glob
import logging
from operator import itemgetter
import os
from pathlib import Path
from secrets import token_hex
import shutil
import tempfile
import time
from typing import TYPE_CHECKING
import warnings

from freezebase.download import retry_request
from freezebase.raster import rasterio_open
from freezebase.s3 import make_s3_upath, upload_object
from lxml import etree
import rasterio
from rasterio.control import GroundControlPoint
from rasterio.crs import CRS
from rasterio.errors import NotGeoreferencedWarning
from rasterio.windows import Window
import requests
from upath import UPath

from s1bursts.config import get_settings
from s1bursts.errors import BurstDownloadError, BurstNotFoundError, ConfigurationError

if TYPE_CHECKING:
    from collections.abc import Generator

    from s1bursts.config import CDSES3Settings

logger = logging.getLogger(__name__)


# What a malformed SAFE file raises while it is parsed: lxml's parse errors,
# and the conversions and lookups of the values read from it.
_PARSE_ERRORS = (
    etree.LxmlError,
    ValueError,
    IndexError,
    AttributeError,
    InvalidOperation,
    TypeError,
)


@contextmanager
def _parsing(product_name: str, what: str) -> Generator[None]:
    """Report a parse error of a SAFE file as a failure of this burst."""
    try:
        yield
    except _PARSE_ERRORS as e:
        msg = f"Malformed {what} in '{product_name}': {type(e).__name__}: {e}"
        raise BurstDownloadError(msg) from e


def _parse_xml(data: bytes) -> etree._Element:
    """Parse untrusted SAFE XML with entity resolution and network access disabled.

    A fresh parser is created per call because ``lxml`` parsers are not safe to
    share across the threads that drive concurrent burst extraction.
    """
    parser = etree.XMLParser(resolve_entities=False, no_network=True)
    return etree.fromstring(data, parser=parser)


_CATALOG_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1"

_MANIFEST_NS = {
    "xfdu": "urn:ccsds:schema:xfdu:1",
    "safe": "http://www.esa.int/safe/sentinel-1.0",
    "s1": "http://www.esa.int/safe/sentinel-1.0/sentinel-1",
    "s1sarl1": "http://www.esa.int/safe/sentinel-1.0/sentinel-1/sar/level-1",
    "gml": "http://www.opengis.net/gml",
}


@dataclass(frozen=True)
class _SubswathTiming:
    t0_delta: float  # half-duration of Doppler centroid crossing (seconds)
    tbeam: float  # burst repetition period (seconds)
    t_pre: float  # pre-beam steering interval (seconds)


_SUBSWATH_TIMING: dict[str, _SubswathTiming] = {
    "iw1": _SubswathTiming(0.81531490 / 2.0, 2.758273, 2.299849),
    "iw2": _SubswathTiming(1.06087913 / 2.0, 2.758273, 2.299849),
    "iw3": _SubswathTiming(0.83045822 / 2.0, 2.758273, 2.299849),
    "ew1": _SubswathTiming(0.66551400 / 2.0, 3.038376, 2.299970),
    "ew2": _SubswathTiming(0.54139519 / 2.0, 3.038376, 2.299970),
    "ew3": _SubswathTiming(0.59473403 / 2.0, 3.038376, 2.299970),
    "ew4": _SubswathTiming(0.54745052 / 2.0, 3.038376, 2.299970),
    "ew5": _SubswathTiming(0.60098234 / 2.0, 3.038376, 2.299970),
}

# Sentinel-1 orbital repeat period in seconds (12 days / 175 orbits)
_ORBIT_PERIOD = Decimal(12) * Decimal(24) * Decimal(3600) / Decimal(175)


@dataclass(frozen=True)
class _BurstMeta:
    """Resolved burst metadata used to name and edit output files."""

    burst_number: int
    byte_offset: str
    starting_line: int
    number_of_lines: int
    number_of_samples: int
    azimuth_start: str  # ISO 8601 UTC azimuthTime
    azimuth_end: str  # ISO 8601 UTC azimuthTime + (lines-1) * interval
    sensing_time_compact: str  # e.g. "20220825T171550" for SAFE directory name
    datatake_id: str  # zero-padded 6-digit missionDataTakeId
    platform_number: str  # "A" or "B"
    new_pattern: str  # e.g. "s1a-iw1-slc-vv-030346-20220825T171550-349850"
    new_pattern_short: str  # new_pattern with hyphens removed


@retry_request(logger=logger)
def _lookup_s3_path(product_name: str) -> str:
    """Return the CDSE S3 path for a named SLC parent product."""
    resp = requests.get(
        f"{_CATALOG_URL}/Products",
        params={"$filter": f"Name eq '{product_name}'"},
        timeout=30,
    )
    resp.raise_for_status()
    body = resp.json()
    values = body.get("value") if isinstance(body, dict) else None
    if not isinstance(values, list):
        msg = f"Unexpected CDSE catalog response for product '{product_name}': {body!r:.200}"
        raise BurstDownloadError(msg)
    if not values:
        msg = f"Product '{product_name}' not found in CDSE catalog."
        raise BurstNotFoundError(msg)
    s3_path = values[0].get("S3Path") if isinstance(values[0], dict) else None
    if not isinstance(s3_path, str):
        msg = f"The CDSE catalog entry of product '{product_name}' has no S3Path."
        raise BurstDownloadError(msg)
    return s3_path


def _make_s3_upath(s3_path: str, settings: CDSES3Settings) -> UPath:
    """Build an s3fs-backed UPath from an OData S3Path and CDSE S3 settings.

    The OData S3Path starts with a leading slash (e.g. /eodata/Sentinel-1/...),
    which becomes s3://eodata/Sentinel-1/... after prepending ``s3:``.

    Authenticates with the configured profile, falling back to the explicit key
    pair. ``make_s3_upath`` rejects the two together, so only one is ever passed.
    """
    if settings.profile is not None:
        return make_s3_upath(
            f"s3:/{s3_path}",
            profile=settings.profile,
            endpoint_url=settings.endpoint_url,
        )
    if settings.access_key_id is not None and settings.secret_access_key is not None:
        return make_s3_upath(
            f"s3:/{s3_path}",
            key=settings.access_key_id,
            secret=settings.secret_access_key.get_secret_value(),
            endpoint_url=settings.endpoint_url,
        )
    msg = (
        "CDSE S3 credentials not configured (CDSE_S3_PROFILE, or "
        "CDSE_S3_ACCESS_KEY_ID / CDSE_S3_SECRET_ACCESS_KEY)."
    )
    raise ConfigurationError(msg)


def _glob_annotation_xml(product_root: UPath, sub_swath: str, polarization: str) -> UPath:
    """Return the S3 path to the annotation XML for a given subswath and polarization."""
    matches = list(product_root.glob(f"annotation/s1*{sub_swath}-slc-{polarization}*.xml"))
    if len(matches) != 1:
        msg = (
            f"Expected 1 annotation XML for {sub_swath}/{polarization}, "
            f"found {len(matches)}: {matches}"
        )
        raise BurstNotFoundError(msg)
    return matches[0]


def _orbital_burst_number(
    annotation_root: etree._Element,
    manifest_root: etree._Element,
    *,
    relative_burst_id: int,
    sub_swath: str,
) -> int:
    """Compute 1-based burst number via orbital-mechanics timing.

    Used as a fallback for legacy products that pre-date the ``<burstId>``
    annotation field. Uses ``Decimal`` arithmetic to preserve 8-digit
    precision.
    """
    timing = _SUBSWATH_TIMING[sub_swath]

    sensing_times = [
        Decimal(
            str(
                datetime.fromisoformat(burst.findtext("sensingTime"))
                .replace(tzinfo=UTC)
                .timestamp(),
            ),
        )
        for burst in annotation_root.findall("swathTiming/burstList/burst")
    ]

    ant_str = manifest_root.xpath(
        "metadataSection/metadataObject/metadataWrap/xmlData"
        "/safe:orbitReference/safe:extension/s1:orbitProperties/s1:ascendingNodeTime",
        namespaces=_MANIFEST_NS,
    )[0].text
    tanx = Decimal(
        str(datetime.fromisoformat(ant_str).replace(tzinfo=UTC).timestamp()),
    )

    orbit_number = int(
        manifest_root.xpath(
            "metadataSection/metadataObject/metadataWrap/xmlData"
            "/safe:orbitReference/safe:relativeOrbitNumber[@type='start']",
            namespaces=_MANIFEST_NS,
        )[0].text,
    )

    t0_delta = Decimal(str(timing.t0_delta))
    tbeam = Decimal(str(timing.tbeam))
    t_pre = Decimal(str(timing.t_pre))

    for i, t0 in enumerate(sensing_times, 1):
        raw_bid = 1 + ((t0 + t0_delta - tanx) + (orbit_number - 1) * _ORBIT_PERIOD - t_pre) / tbeam
        # Truncate rather than round: the fractional part regularly exceeds
        # 0.5, and rounding would then match the wrong burst.
        if int(raw_bid) == relative_burst_id:
            return i

    msg = f"Relative burst ID {relative_burst_id} not found via orbital fallback."
    raise BurstNotFoundError(msg)


def _resolve_burst(
    annotation_root: etree._Element,
    manifest_root: etree._Element,
    *,
    relative_burst_id: int,
    sub_swath: str,
    annotation_filename: str,
) -> _BurstMeta:
    """Resolve burst position and build all derived naming metadata.

    Tries a direct ``<burstId>`` XPath match first; falls back to
    ``_orbital_burst_number`` for legacy products without that field.
    """
    bursts = annotation_root.findall("swathTiming/burstList/burst")

    burst_number = 0
    for i, burst_el in enumerate(bursts, 1):
        bid_text = burst_el.findtext("burstId")
        if bid_text is not None and int(bid_text) == relative_burst_id:
            burst_number = i
            break

    if burst_number == 0:
        burst_number = _orbital_burst_number(
            annotation_root,
            manifest_root,
            relative_burst_id=relative_burst_id,
            sub_swath=sub_swath,
        )

    burst_el = bursts[burst_number - 1]
    byte_offset = burst_el.findtext("byteOffset")
    azimuth_start = burst_el.findtext("azimuthTime")
    sensing_time = burst_el.findtext("sensingTime")  # e.g. "2022-08-25T17:15:50.399045"

    lines = int(annotation_root.findtext("swathTiming/linesPerBurst"))
    samples = int(annotation_root.findtext("swathTiming/samplesPerBurst"))
    starting_line = (burst_number - 1) * lines

    azimuth_interval = annotation_root.findtext(
        "imageAnnotation/imageInformation/azimuthTimeInterval",
    )
    azimuth_end = (
        datetime.fromisoformat(azimuth_start)
        + timedelta(seconds=float(azimuth_interval) * (lines - 1))
    ).strftime("%Y-%m-%dT%H:%M:%S.%f")

    datatake_id = f"{int(annotation_root.findtext('adsHeader/missionDataTakeId')):06d}"
    burst_id_padded = f"{relative_burst_id:06d}"
    sensing_compact = sensing_time.split(".")[0].replace("-", "").replace(":", "")
    prefix = annotation_filename[:15]  # "s1a-iw1-slc-vv-"
    new_pattern = f"{prefix}{burst_id_padded}-{sensing_compact}-{datatake_id}"

    platform_number = manifest_root.xpath(
        "metadataSection/metadataObject/metadataWrap/xmlData/safe:platform/safe:number",
        namespaces=_MANIFEST_NS,
    )[0].text

    return _BurstMeta(
        burst_number=burst_number,
        byte_offset=byte_offset,
        starting_line=starting_line,
        number_of_lines=lines,
        number_of_samples=samples,
        azimuth_start=azimuth_start,
        azimuth_end=azimuth_end,
        sensing_time_compact=sensing_compact,
        datatake_id=datatake_id,
        platform_number=platform_number,
        new_pattern=new_pattern,
        new_pattern_short=new_pattern.replace("-", ""),
    )


def _edit_annotation(root: etree._Element, meta: _BurstMeta) -> bytes:
    """Edit the annotation XML tree in-place and return the serialized bytes."""
    burst_list = root.find("swathTiming/burstList")
    for burst in list(burst_list.findall("burst")):
        if burst.findtext("byteOffset") != meta.byte_offset:
            burst_list.remove(burst)
    burst_list.set("count", "1")

    img_info = root.find("imageAnnotation/imageInformation")
    img_info.find("numberOfLines").text = str(meta.number_of_lines)
    img_info.find("productFirstLineUtcTime").text = meta.azimuth_start
    img_info.find("productLastLineUtcTime").text = meta.azimuth_end

    hdr = root.find("adsHeader")
    hdr.find("startTime").text = meta.azimuth_start
    hdr.find("stopTime").text = meta.azimuth_end

    for el in root.findall(
        "geolocationGrid/geolocationGridPointList/geolocationGridPoint/line",
    ):
        el.text = str(int(el.text) - meta.starting_line)

    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", pretty_print=True)


def _edit_calibration(text: str, meta: _BurstMeta) -> bytes:
    """Shift calibrationVector line numbers and update start/stop times."""
    root = _parse_xml(text.encode())
    for el in root.findall("calibrationVectorList/calibrationVector/line"):
        el.text = str(int(el.text) - meta.starting_line)
    root.find("adsHeader/startTime").text = meta.azimuth_start
    root.find("adsHeader/stopTime").text = meta.azimuth_end
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", pretty_print=True)


def _edit_noise(text: str, meta: _BurstMeta) -> bytes:
    """Shift noiseRangeVector line numbers and update start/stop times."""
    root = _parse_xml(text.encode())
    for el in root.findall("noiseRangeVectorList/noiseRangeVector/line"):
        el.text = str(int(el.text) - meta.starting_line)
    root.find("adsHeader/startTime").text = meta.azimuth_start
    root.find("adsHeader/stopTime").text = meta.azimuth_end
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", pretty_print=True)


def _edit_rfi(text: str, meta: _BurstMeta) -> bytes:
    """Update start/stop times in an RFI annotation file."""
    root = _parse_xml(text.encode())
    root.find("adsHeader/startTime").text = meta.azimuth_start
    root.find("adsHeader/stopTime").text = meta.azimuth_end
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", pretty_print=True)


def _build_footprint(root: etree._Element) -> str:
    """Build a GML coordinate string from the annotation geolocation grid.

    Coordinates are ordered: first and last points of the top row
    (``line=0``, sorted by pixel), then last and first of all non-zero-line
    points (document order), closing with the first top point again.
    Format: ``"lon lat,lon lat,..."``.

    The second group spans every remaining grid row rather than just the
    extracted burst, so an interior burst inherits a footprint wider than its
    own extent. This matches the products CDSE serves.

    Coordinate text is copied verbatim from the annotation. That matches the
    products CDSE serves, which carry the annotation's scientific notation
    (``7.628802608148144e+00``) without losing precision, where the reference
    script's XPath ``number()`` drops a digit.
    """
    pts = root.findall("geolocationGrid/geolocationGridPointList/geolocationGridPoint")
    top_row: list[tuple[str, str, float]] = [
        (p.findtext("longitude"), p.findtext("latitude"), float(p.findtext("pixel")))
        for p in pts
        if int(p.findtext("line")) == 0
    ]
    top = sorted(top_row, key=itemgetter(2))
    nontop = [
        (p.findtext("longitude"), p.findtext("latitude"))
        for p in pts
        if int(p.findtext("line")) != 0
    ]
    top_first = f"{top[0][0]} {top[0][1]}"
    top_last = f"{top[-1][0]} {top[-1][1]}"
    nontop_last = f"{nontop[-1][0]} {nontop[-1][1]}"
    nontop_first = f"{nontop[0][0]} {nontop[0][1]}"
    return f"{top_first},{top_last},{nontop_last},{nontop_first},{top_first}"


def _edit_manifest(  # noqa: C901
    text: str,
    meta: _BurstMeta,
    *,
    sub_swath: str,
    old_pattern: str,
    footprint: str,
) -> bytes:
    """Produce a burst-specific manifest.safe from the full product manifest.

    Two text-level substitutions rename the annotation-file basename to the
    burst-specific pattern before lxml parsing, so that attribute values
    (``dataObjectID``, ``dataObjectPointer``) are also updated.
    """
    old_pattern_short = old_pattern.replace("-", "")
    text = text.replace(old_pattern, meta.new_pattern)
    text = text.replace(old_pattern_short, meta.new_pattern_short)

    root = _parse_xml(text.encode())

    # Update acquisition period
    for el in root.xpath(
        "metadataSection/metadataObject/metadataWrap/xmlData"
        "/safe:acquisitionPeriod/safe:startTime",
        namespaces=_MANIFEST_NS,
    ):
        el.text = meta.azimuth_start
    for el in root.xpath(
        "metadataSection/metadataObject/metadataWrap/xmlData/safe:acquisitionPeriod/safe:stopTime",
        namespaces=_MANIFEST_NS,
    ):
        el.text = meta.azimuth_end

    # Clear byte stream integrity fields (now stale)
    for el in root.xpath("dataObjectSection/dataObject/byteStream/checksum"):
        el.text = None
    for el in root.xpath("dataObjectSection/dataObject/byteStream"):
        el.set("size", "")

    # Update footprint
    for el in root.xpath(
        "metadataSection/metadataObject/metadataWrap/xmlData"
        "/safe:frameSet/safe:frame/safe:footPrint/gml:coordinates",
        namespaces=_MANIFEST_NS,
    ):
        el.text = footprint

    # Remove thumbnail / overlay dataObjects
    for id_val in ("quicklook", "mapoverlay", "productpreview"):
        for el in root.xpath(f"dataObjectSection/dataObject[@ID='{id_val}']"):
            el.getparent().remove(el)

    # Remove non-target swath entries
    subswath_upper = sub_swath.upper()
    for el in root.xpath(
        "metadataSection/metadataObject/metadataWrap/xmlData/safe:platform"
        "/safe:instrument/safe:extension/s1sarl1:instrumentMode"
        f"/s1sarl1:swath[text()!='{subswath_upper}']",
        namespaces=_MANIFEST_NS,
    ):
        el.getparent().remove(el)

    # Remove dataObjects not referencing this burst
    for el in root.xpath(
        "dataObjectSection/dataObject[not(contains(@ID, $p))]",
        p=meta.new_pattern_short,
    ):
        el.getparent().remove(el)

    # Remove metadataObjects whose pointer doesn't reference this burst
    for ptr in root.xpath(
        "metadataSection/metadataObject/dataObjectPointer[not(contains(@dataObjectID, $p))]",
        p=meta.new_pattern_short,
    ):
        parent = ptr.getparent()
        parent.getparent().remove(parent)

    # Remove informationPackageMap contentUnits not referencing this burst
    for ptr in root.xpath(
        "informationPackageMap/xfdu:contentUnit/xfdu:contentUnit"
        "/dataObjectPointer[not(contains(@dataObjectID, $p))]",
        namespaces=_MANIFEST_NS,
        p=meta.new_pattern_short,
    ):
        parent = ptr.getparent()
        parent.getparent().remove(parent)

    # Remove schema-reference metadata
    for el in root.xpath("metadataSection/metadataObject[@classification='SYNTAX']"):
        el.getparent().remove(el)

    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", pretty_print=True)


def _extract_tiff(
    tiff_s3_path: UPath,
    dst_tiff: Path,
    *,
    geoloc_pts: list[tuple[float, float, float, float, float]],
    meta: _BurstMeta,
) -> None:
    """Extract a single burst from a CDSE S3 TIFF using windowed read and GCPs."""
    gcps = [
        GroundControlPoint(row=line, col=pixel, x=lon, y=lat, z=height)
        for pixel, line, lon, lat, height in geoloc_pts
    ]
    window = Window(
        col_off=0,
        row_off=meta.starting_line,
        width=meta.number_of_samples,
        height=meta.number_of_lines,
    )
    # SLC TIFFs use GCPs instead of a geotransform, so this warning is expected.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
        with rasterio_open(tiff_s3_path) as src:
            profile = src.profile.copy()
            src_tags = src.tags()
            data = src.read(window=window)
    profile.update(width=meta.number_of_samples, height=meta.number_of_lines, crs=None)
    # blockxsize is invalid for the striped SLC output inherited from the source.
    profile.pop("blockxsize", None)
    # Rasterio writes a default transform that GDAL clears when GCPs are assigned.
    _rasterio_logger = logging.getLogger("rasterio")
    _prev_level = _rasterio_logger.level
    _rasterio_logger.setLevel(logging.ERROR)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
            with rasterio.open(dst_tiff, "w", **profile) as dst:
                dst.write(data)
                dst.gcps = (gcps, CRS.from_epsg(4326))
                dst.update_tags(0, **src_tags)
    finally:
        _rasterio_logger.setLevel(_prev_level)


def _zip_safe_dir(safe_dir: Path) -> Path:
    """Zip a .SAFE directory and delete the source tree."""
    zip_stem = str(safe_dir.with_suffix(""))
    shutil.make_archive(zip_stem, "zip", root_dir=safe_dir.parent, base_dir=safe_dir.name)
    shutil.rmtree(safe_dir)
    return Path(f"{zip_stem}.zip")


# Age after which a staged SLC counts as left behind by a killed run. A copy in
# progress keeps its mtime fresh, so another run's download is never removed.
_STALE_STAGED_SLC_AGE_S = 3600


def _move_into_place(src: Path, dst: Path) -> None:
    """Move ``src`` to ``dst`` so that ``dst`` never holds a partial file."""
    # Across file systems a move is a copy, which a kill or a full disk can cut
    # short. The staging name is hidden and lacks the .zip suffix, so FileManager
    # never takes it for an SLC.
    staged = dst.with_name(f".{dst.name}.{token_hex(8)}.tmp")
    # A run killed before it could clean up leaves its staged file behind.
    now = time.time()
    for stale in dst.parent.glob(f".{glob.escape(dst.name)}.{'[0-9a-f]' * 16}.tmp"):
        # Renamed into place or removed by its own run since the listing.
        with suppress(FileNotFoundError):
            if now - stale.stat().st_mtime > _STALE_STAGED_SLC_AGE_S:
                stale.unlink()
    try:
        shutil.move(src, staged)
        # Flushed before the rename, so a power loss cannot leave a short file at dst.
        with staged.open("rb+") as f:
            os.fsync(f.fileno())
        staged.replace(dst)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise


def extract_burst_from_s3(  # noqa: PLR0915
    save_path: str | Path | UPath,
    *,
    parent_product_name: str,
    polarization: str,
    sub_swath: str,
    burst_id: int,
) -> Path | UPath:
    """Extract a single Sentinel-1 SLC burst from CDSE S3.

    All intermediate files (edited XMLs, extracted TIFF) are written to a
    local temporary directory. Only the final ``.zip`` is moved or uploaded
    to ``save_path``, which may be a local path or a remote UPath (e.g. S3).

    Parameters
    ----------
    save_path
        Full destination path (including filename) for the ``.zip``.
    parent_product_name
        Name of the parent ``*.SAFE`` product on CDSE.
    polarization
        Polarization channel, e.g. ``"VV"``, ``"VH"``, ``"HH"``, ``"HV"``.
    sub_swath
        Subswath identifier, e.g. ``"IW1"``, ``"IW2"``, ``"IW3"``.
    burst_id
        Relative burst ID within the subswath.

    Returns
    -------
    Path or UPath
        Path to the produced ``.zip`` file.

    Raises
    ------
    ValueError
        If ``sub_swath`` is not a recognized subswath identifier.
    BurstNotFoundError
        If the parent product or the requested burst cannot be found.
    BurstDownloadError
        If the product's annotation, calibration, noise, RFI or manifest file
        is malformed. The parse error is kept as the cause.
    ConfigurationError
        If the CDSE S3 credentials are not configured.
    """
    pol = polarization.lower()
    swath = sub_swath.lower()

    if swath not in _SUBSWATH_TIMING:
        msg = f"Unknown subswath '{swath}'. Must be one of: {sorted(_SUBSWATH_TIMING)}"
        raise ValueError(msg)

    s3_settings = get_settings().cdse.s3
    save_upath = UPath(save_path)

    logger.info("Looking up S3 path for '%s'", parent_product_name)
    s3_path = _lookup_s3_path(parent_product_name)
    product_root = _make_s3_upath(s3_path, s3_settings)

    logger.info("Downloading annotation XML (%s/%s)", swath, pol)
    ann_upath = _glob_annotation_xml(product_root, swath, pol)
    ann_text = ann_upath.read_text()
    manifest_text = (product_root / "manifest.safe").read_text()

    with _parsing(parent_product_name, "annotation or manifest"):
        ann_root = _parse_xml(ann_text.encode())
        mfst_root = _parse_xml(manifest_text.encode())
        meta = _resolve_burst(
            ann_root,
            mfst_root,
            relative_burst_id=burst_id,
            sub_swath=swath,
            annotation_filename=ann_upath.name,
        )
        # Read GCPs before editing shifts annotation lines to the burst origin.
        geoloc_pts: list[tuple[float, float, float, float, float]] = [
            (
                float(p.findtext("pixel")),
                float(p.findtext("line")) - meta.starting_line,
                float(p.findtext("longitude")),
                float(p.findtext("latitude")),
                float(p.findtext("height")),
            )
            for p in ann_root.findall(
                "geolocationGrid/geolocationGridPointList/geolocationGridPoint",
            )
        ]
    logger.debug(
        "Burst %d → burst_number=%d, starting_line=%d",
        burst_id,
        meta.burst_number,
        meta.starting_line,
    )

    safe_name = (
        f"S1{meta.platform_number}_SLC_{meta.sensing_time_compact}"
        f"_{burst_id:06d}_{sub_swath.upper()}_{polarization.upper()}_{meta.datatake_id}.SAFE"
    )
    with tempfile.TemporaryDirectory(prefix="s1bursts-") as tmp:
        tmp_dir = Path(tmp)
        safe_dir = tmp_dir / safe_name
        (safe_dir / "annotation" / "calibration").mkdir(parents=True)
        (safe_dir / "measurement").mkdir()

        logger.info("Editing annotation and auxiliary XML files")
        with _parsing(parent_product_name, "annotation"):
            ann_bytes = _edit_annotation(ann_root, meta)
        (safe_dir / "annotation" / f"{meta.new_pattern}.xml").write_bytes(ann_bytes)

        cal_text = (
            product_root / f"annotation/calibration/calibration-{ann_upath.name}"
        ).read_text()
        with _parsing(parent_product_name, "calibration annotation"):
            cal_bytes = _edit_calibration(cal_text, meta)
        (
            safe_dir / "annotation" / "calibration" / f"calibration-{meta.new_pattern}.xml"
        ).write_bytes(cal_bytes)

        noise_text = (product_root / f"annotation/calibration/noise-{ann_upath.name}").read_text()
        with _parsing(parent_product_name, "noise annotation"):
            noise_bytes = _edit_noise(noise_text, meta)
        (safe_dir / "annotation" / "calibration" / f"noise-{meta.new_pattern}.xml").write_bytes(
            noise_bytes,
        )

        rfi_upath = product_root / f"annotation/rfi/rfi-{ann_upath.name}"
        if rfi_upath.exists():
            rfi_text = rfi_upath.read_text()
            with _parsing(parent_product_name, "RFI annotation"):
                rfi_bytes = _edit_rfi(rfi_text, meta)
            (safe_dir / "annotation" / "rfi").mkdir()
            (safe_dir / "annotation" / "rfi" / f"rfi-{meta.new_pattern}.xml").write_bytes(
                rfi_bytes,
            )

        # Build the manifest after shifting the annotation footprint.
        old_pattern = ann_upath.name[:-4]
        with _parsing(parent_product_name, "annotation or manifest"):
            footprint = _build_footprint(ann_root)
            manifest_bytes = _edit_manifest(
                manifest_text,
                meta,
                sub_swath=swath,
                old_pattern=old_pattern,
                footprint=footprint,
            )
        (safe_dir / "manifest.safe").write_bytes(manifest_bytes)

        tiff_s3_path = product_root / f"measurement/{ann_upath.name[:-4]}.tiff"
        dst_tiff = safe_dir / "measurement" / f"{meta.new_pattern}.tiff"
        logger.info(
            "Extracting burst TIFF (starting_line=%d, lines=%d)",
            meta.starting_line,
            meta.number_of_lines,
        )
        _extract_tiff(tiff_s3_path, dst_tiff, geoloc_pts=geoloc_pts, meta=meta)

        logger.info("Creating zip archive")
        zip_path = _zip_safe_dir(safe_dir)

        # Keep the ESA name inside the caller-named archive.
        save_upath.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(save_upath, Path):
            _move_into_place(zip_path, save_upath)
        else:
            # One verified put: a refused or truncated upload raises here. An
            # object store such as S3 creates the object only once the put or
            # multipart upload completes; a file store such as sftp need not.
            upload_object(zip_path, save_upath)

    logger.info("Burst extracted to: %s", save_upath)
    return save_upath
