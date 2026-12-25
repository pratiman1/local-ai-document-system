"""
exporters/print_ready.py
------------------------
Turns a finished book PDF into a file for an offset printer: CMYK and black only, trim and bleed boxes, crop
marks, embedded fonts and the identification of PDF/X-4 or PDF/X-1a.

What cannot be put right here, such as pictures with too few pixels, is reported and not hidden.
"""

from __future__ import annotations

import io
import re
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pymupdf
from PIL import Image, ImageCms

PDF_X4, PDF_X1A = "PDF/X-4", "PDF/X-1a:2003"
_ICC_FOLDER = Path(__file__).resolve().parent.parent / "assets" / "icc"
# paper: (profile, name in the ICC characterization data registry, description)
PAPERS = {
    "uncoated": ("FOGRA47L_uncoated.icc", "FOGRA47", "Offset printing on uncoated white paper (ISO 12647-2)"),
    "coated": ("FOGRA39L_coated.icc", "FOGRA39", "Offset printing on coated paper (ISO 12647-2)"),
}
MM = 72.0 / 25.4
_MARK_LENGTH, _MARK_GAP, _MARK_WIDTH = 5 * MM, 1 * MM, 0.25
_SAFE_MARGIN = 5 * MM
_ENOUGH_DPI, _BLEED_DPI = 200, 300

_NUMBER = rb"(?<![\w.#/-])([+-]?(?:\d+\.?\d*|\.\d+))"
_RGB_OPERATOR = re.compile(_NUMBER + rb"\s+([+-]?(?:\d+\.?\d*|\.\d+))\s+([+-]?(?:\d+\.?\d*|\.\d+))\s+(rg|RG)(?![\w*])")
_OTHER_COLOR = re.compile(r"/(?:DeviceRGB|CalRGB|CalGray|Lab|ICCBased)\b")
_NOT_EMBEDDED_BASE = {"helv": ("helvetica", "arial"), "tiro": ("times",), "cour": ("courier",)}


@dataclass
class PrintFile:
    pdf_bytes: bytes
    standard: str
    trim_mm: Tuple[float, float]
    page_count: int
    # Faults for which a printer sends a file back.
    problems: List[str] = field(default_factory=list)
    # What a person should look at before printing.
    notes: List[str] = field(default_factory=list)


class _Ink:
    """Converts screen colors to the inks of one printing condition. Neutral colors become black ink only."""

    def __init__(self, profile: Path) -> None:
        self._to_cmyk = ImageCms.buildTransform(
            ImageCms.createProfile("sRGB"),
            ImageCms.getOpenProfile(str(profile)),
            "RGB",
            "CMYK",
            renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
            flags=ImageCms.Flags.BLACKPOINTCOMPENSATION,
        )
        self._known: Dict[Tuple[int, ...], bytes] = {}

    def image(self, picture: Image.Image) -> Image.Image:
        return ImageCms.applyTransform(picture, self._to_cmyk)

    def operator(self, match: "re.Match[bytes]") -> bytes:
        red, green, blue = (min(1.0, max(0.0, float(v))) for v in match.groups()[:3])
        stroke = match.group(4) == b"RG"
        low, high = min(red, green, blue), max(red, green, blue)
        # Text in four inks blurs at the slightest misregister, so grays and near-blacks use one.
        if high <= 0.2 and high - low <= 0.12:
            return b"0 0 0 1 " + (b"K" if stroke else b"k")
        if high - low <= 0.03:
            return b"0 0 0 %.4g %s" % (1 - (red + green + blue) / 3, b"K" if stroke else b"k")
        color = tuple(int(round(v * 255)) for v in (red, green, blue))
        if color not in self._known:
            pixel = self.image(Image.new("RGB", (1, 1), color)).getpixel((0, 0))
            self._known[color] = b" ".join(b"%.4g" % (v / 255) for v in pixel)
        return self._known[color] + (b" K" if stroke else b" k")


def _is_neutral(pixels: np.ndarray) -> bool:
    step = max(1, int((pixels.shape[0] * pixels.shape[1] / 250_000) ** 0.5))
    sample = pixels[::step, ::step, :3].astype(np.int16)
    return float(np.percentile(sample.max(axis=2) - sample.min(axis=2), 99)) <= 8


def _convert_images(doc: pymupdf.Document, ink: _Ink) -> List[int]:
    """Gives every picture CMYK or gray pixels. Returns the pages whose pictures could not be read."""
    unreadable: Set[int] = set()
    done: Set[int] = set()
    for page in doc:
        for xref, _, width, height, _, space, _, _, filters, *_ in page.get_images(full=True):
            if xref in done:
                continue
            done.add(xref)
            source_space = doc.xref_get_key(xref, "ColorSpace")[1]
            if doc.xref_get_key(xref, "ImageMask")[1] == "true" or source_space in ("/DeviceGray", "/DeviceCMYK"):
                continue
            if space in ("Separation", "DeviceN"):  # inks of their own
                continue
            try:
                pixmap = pymupdf.Pixmap(doc, xref)
                if pixmap.colorspace is None or pixmap.n - pixmap.alpha not in (1, 3, 4):
                    continue
                if pixmap.colorspace.n not in (1, 3, 4) or space == "Lab":
                    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pixmap)
                pixels = np.frombuffer(pixmap.samples, np.uint8).reshape(pixmap.height, pixmap.stride)
                pixels = pixels[:, : pixmap.width * pixmap.n].reshape(pixmap.height, pixmap.width, pixmap.n)
            except Exception:
                unreadable.add(page.number + 1)
                continue
            channels = pixmap.colorspace.n
            if channels == 3 and _is_neutral(pixels):
                picture = Image.fromarray(np.ascontiguousarray(pixels[:, :, :3]), "RGB").convert("L")
            elif channels == 3:
                picture = ink.image(Image.fromarray(np.ascontiguousarray(pixels[:, :, :3]), "RGB"))
            elif channels == 1:
                picture = Image.fromarray(np.ascontiguousarray(pixels[:, :, 0]), "L")
            else:
                picture = Image.fromarray(np.ascontiguousarray(pixels[:, :, :4]), "CMYK")
            lossy = "DCT" in str(filters) or "JPX" in str(filters)
            _store_picture(doc, xref, picture, lossy=lossy)
            # MuPDF would keep hundreds of decoded scans in memory.
            pymupdf.TOOLS.store_shrink(100)
    return sorted(unreadable)


def _store_picture(doc: pymupdf.Document, xref: int, picture: Image.Image, *, lossy: bool) -> None:
    if lossy:
        buffer = io.BytesIO()
        picture.save(buffer, "JPEG", quality=95, subsampling=0)
        doc.update_stream(xref, buffer.getvalue(), new=True, compress=False)
        doc.xref_set_key(xref, "Filter", "/DCTDecode")
    else:
        doc.update_stream(xref, picture.tobytes(), new=True, compress=True)
    cmyk = picture.mode == "CMYK"
    # Pillow stores the inks of a JPEG the other way round, as Adobe programs do.
    inverted = "[1 0 1 0 1 0 1 0]" if lossy and cmyk else "null"
    for key, value in {
        "Width": str(picture.width),
        "Height": str(picture.height),
        "ColorSpace": "/DeviceCMYK" if cmyk else "/DeviceGray",
        "BitsPerComponent": "8",
        "Decode": inverted,
        "DecodeParms": "null",
        "Intent": "null",
    }.items():
        doc.xref_set_key(xref, key, value)


def _content_streams(doc: pymupdf.Document) -> Set[int]:
    streams: Set[int] = set()
    for page in doc:
        streams.update(page.get_contents())
    for xref in range(1, doc.xref_length()):
        try:
            if doc.xref_get_key(xref, "Subtype")[1] == "/Form" or doc.xref_get_key(xref, "PatternType")[1] == "1":
                streams.add(xref)
        except Exception:
            continue
    return streams


def _convert_colors(doc: pymupdf.Document, ink: _Ink) -> None:
    for xref in _content_streams(doc):
        content = doc.xref_stream(xref)
        if content and (b"rg" in content or b"RG" in content):
            changed = _RGB_OPERATOR.sub(ink.operator, content)
            if changed != content:
                doc.update_stream(xref, changed)


def _pages_with_other_colors(doc: pymupdf.Document) -> List[int]:
    """Pages that still use RGB or measured colors, for example in gradients."""
    found = []
    cache: Dict[int, bool] = {}

    def uses(xref: int, seen: Set[int]) -> bool:
        if xref in cache:
            return cache[xref]
        if xref in seen:
            return False
        seen.add(xref)
        text = doc.xref_object(xref, compressed=True)
        kind = doc.xref_get_key(xref, "Type")[1]
        if kind in ("/Page", "/Pages", "/Font", "/FontDescriptor", "/Catalog"):
            return False
        result = bool(_OTHER_COLOR.search(text)) or any(uses(int(x), seen) for x in re.findall(r"(\d+) 0 R", text))
        cache[xref] = result
        return result

    for page in doc:
        own = doc.xref_object(page.xref, compressed=True)
        links = re.sub(r"/(?:Parent|Contents|Annots|StructParents|B)\s*(?:\[[^\]]*\]|\d+ 0 R)", "", own)
        kind, resources = doc.xref_get_key(page.xref, "Resources")
        if kind == "null":
            resources = doc.xref_get_key(page.xref, "Parent/Resources")[1]
        text = f"{links} {resources}"
        if _OTHER_COLOR.search(text) or any(uses(int(x), set()) for x in re.findall(r"(\d+) 0 R", text)):
            found.append(page.number)
    return found


def _drop_page_groups(doc: pymupdf.Document) -> None:
    """A page group in RGB would blend in RGB. Without one, the page blends in the inks of the output intent."""
    for page in doc:
        if doc.xref_get_key(page.xref, "Group")[0] != "null":
            doc.xref_set_key(page.xref, "Group", "null")
    for xref in range(1, doc.xref_length()):
        if doc.xref_get_key(xref, "Group/CS")[0] != "null":
            doc.xref_set_key(xref, "Group/CS", "/DeviceCMYK")


def _transparent_pages(doc: pymupdf.Document) -> List[int]:
    see_through = re.compile(r"/(?:ca|CA)\s*(?:0(?:\.\d+)?|\.\d+)(?![\d.])|/SMask\s*(?:\d+ 0 R|<<)|/BM\s*/(?!Normal|Compatible)")
    marked = {xref for xref in range(1, doc.xref_length()) if see_through.search(doc.xref_object(xref, compressed=True))}
    pages = []
    for page in doc:
        used = {image[0] for image in page.get_images(full=True)}
        waiting = [page.xref, *used, *(form[0] for form in page.get_xobjects())]
        seen: Set[int] = set()
        while waiting:
            xref = waiting.pop()
            if xref in seen:
                continue
            seen.add(xref)
            if xref in marked:
                pages.append(page.number + 1)
                break
            for key in ("Resources", "Resources/ExtGState"):
                kind, value = doc.xref_get_key(xref, key)
                if kind == "xref":
                    waiting.append(int(value.split()[0]))
                elif kind == "dict" and key.endswith("ExtGState"):
                    waiting.extend(int(x) for x in re.findall(r"(\d+) 0 R", value))
            text = doc.xref_object(xref, compressed=True)
            states = re.search(r"/ExtGState\s*<<(.*?)>>", text)
            if states:
                waiting.extend(int(x) for x in re.findall(r"(\d+) 0 R", states.group(1)))
    return pages


def embed_standard_fonts(doc: pymupdf.Document) -> List[str]:
    """
    Puts the letters of the standard fonts into the file, which PDF viewers have built in and printers may
    replace. Returns the names of the other fonts that are missing.
    """
    missing: Set[str] = set()
    files: Dict[str, int] = {}
    done: Set[int] = set()
    for page in doc:
        for xref, extension, kind, name, _, encoding, *_ in page.get_fonts(full=True):
            if xref in done or extension != "n/a" or kind == "Type3":
                continue
            done.add(xref)
            plain = name.split("+")[-1].lower()
            family = next((k for k, names in _NOT_EMBEDDED_BASE.items() if plain.startswith(names)), None)
            if family is None or kind not in ("Type1", "TrueType"):
                missing.add(name)
                continue
            bold, italic = "bold" in plain, "italic" in plain or "oblique" in plain
            code = {
                "helv": ("helv", "hebo", "heit", "hebi"),
                "tiro": ("tiro", "tibo", "tiit", "tibi"),
                "cour": ("cour", "cobo", "coit", "cobi"),
            }[family][bold + 2 * italic]
            font = pymupdf.Font(code)
            if code not in files:
                files[code] = doc.get_new_xref()
                doc.update_object(files[code], "<</Subtype/Type1C>>")
                doc.update_stream(files[code], font.buffer, new=True)
                doc.xref_set_key(files[code], "Subtype", "/Type1C")
            letters = [bytes([c]).decode("cp1252", "replace") for c in range(32, 256)]
            widths = " ".join(str(round(font.glyph_advance(ord(c)) * 1000)) for c in letters)
            box = [round(getattr(font.bbox, side) * 1000) for side in ("x0", "y0", "x1", "y1")]
            flags = 32 + (64 if italic else 0) + (1 if family == "cour" else 0) + (2 if family != "helv" else 0)
            descriptor = doc.get_new_xref()
            doc.update_object(
                descriptor,
                f"<</Type/FontDescriptor/FontName/{font.name.replace(' ', '')}/Flags {flags}/ItalicAngle {-12 if italic else 0}"
                f"/Ascent {round(font.ascender * 1000)}/Descent {round(font.descender * 1000)}/CapHeight 700"
                f"/StemV {140 if bold else 80}/FontBBox[{' '.join(map(str, box))}]/FontFile3 {files[code]} 0 R>>",
            )
            for key, value in {
                "Subtype": "/Type1",
                "BaseFont": f"/{font.name.replace(' ', '')}",
                "FirstChar": "32",
                "LastChar": "255",
                "Widths": f"[{widths}]",
                "FontDescriptor": f"{descriptor} 0 R",
            }.items():
                doc.xref_set_key(xref, key, value)
            if not encoding:
                doc.xref_set_key(xref, "Encoding", "/WinAnsiEncoding")
    return sorted(missing)


def _edges_with_ink(page: pymupdf.Page, trim: pymupdf.Rect) -> List[str]:
    """The sides on which something is printed up to the edge of the page."""
    pixmap = page.get_pixmap(clip=trim, dpi=50, colorspace=pymupdf.csGRAY)
    dark = np.frombuffer(pixmap.samples, np.uint8).reshape(pixmap.height, pixmap.stride)[:, : pixmap.width] < 245
    if min(dark.shape) < 6:
        return []
    sides = {"left": dark[:, 1:3], "right": dark[:, -3:-1], "top": dark[1:3], "bottom": dark[-3:-1]}
    return [side for side, strip in sides.items() if strip.mean() > 0.04]


def _bleed_strips(
    page: pymupdf.Page, trim: pymupdf.Rect, bleed: float, sides: Sequence[str]
) -> List[Tuple[pymupdf.Rect, bytes]]:
    """
    Mirrors the edge of a page into its bleed. The page has no picture beyond its edge, and an uneven cut
    would otherwise show a white line.
    """
    depth = min(bleed, trim.width / 4, trim.height / 4)
    clips = {
        "left": pymupdf.Rect(trim.x0, trim.y0, trim.x0 + depth, trim.y1),
        "right": pymupdf.Rect(trim.x1 - depth, trim.y0, trim.x1, trim.y1),
        "top": pymupdf.Rect(trim.x0, trim.y0, trim.x1, trim.y0 + depth),
        "bottom": pymupdf.Rect(trim.x0, trim.y1 - depth, trim.x1, trim.y1),
    }
    strips = []
    for side in sides:
        look = page.get_pixmap(clip=clips[side], dpi=72)
        neutral = _is_neutral(np.frombuffer(look.samples, np.uint8).reshape(look.height, look.width, 3))
        space = pymupdf.csGRAY if neutral else pymupdf.csCMYK
        pixmap = page.get_pixmap(clip=clips[side], dpi=_BLEED_DPI, colorspace=space)
        pixels = np.frombuffer(pixmap.samples, np.uint8).reshape(pixmap.height, pixmap.width, space.n)
        across = side in ("left", "right")
        pixels = pixels[:, ::-1] if across else pixels[::-1]
        ends = round(depth * _BLEED_DPI / 72)
        # The strips above and below also fill the corners.
        if not across:
            left = ends if "left" in sides else 0
            right = ends if "right" in sides else 0
            pixels = np.pad(pixels, ((0, 0), (left, right), (0, 0)), mode="reflect")
            place = pymupdf.Rect(
                trim.x0 - (depth if left else 0), trim.y0 - depth if side == "top" else trim.y1,
                trim.x1 + (depth if right else 0), trim.y0 if side == "top" else trim.y1 + depth,
            )
        else:
            x0 = trim.x0 - depth if side == "left" else trim.x1
            place = pymupdf.Rect(x0, trim.y0, x0 + depth, trim.y1)
        pixels = np.ascontiguousarray(pixels)
        strip = Image.fromarray(pixels[:, :, 0], "L") if neutral else Image.fromarray(pixels, "CMYK")
        jpeg = io.BytesIO()
        strip.save(jpeg, "JPEG", quality=90, subsampling=0)
        strips.append((place, jpeg.getvalue()))
    return strips


def _pdf_box(box: Sequence[float]) -> str:
    return "[" + " ".join(f"{v:.4f}" for v in box) + "]"


def _crop_from_below(doc: pymupdf.Document, page: pymupdf.Page) -> pymupdf.Rect:
    """The crop box in the coordinates of the file. PyMuPDF counts it from the top of the page."""
    kind, value = doc.xref_get_key(page.xref, "CropBox")
    return pymupdf.Rect(*(float(v) for v in value.strip("[]").split())) if kind == "array" else pymupdf.Rect(page.mediabox)


def _set_up_page(doc: pymupdf.Document, page: pymupdf.Page, bleed: float, marks: bool) -> Tuple[pymupdf.Rect, bool]:
    """Adds bleed, boxes and crop marks. Returns the trim size and whether the bleed had to be made."""
    if page.rotation:
        page.remove_rotation()
    xref = page.xref
    media = pymupdf.Rect(page.mediabox)
    kind, value = doc.xref_get_key(xref, "TrimBox")
    trim = (
        pymupdf.Rect(*(float(v) for v in value.strip("[]").split())) if kind == "array" else _crop_from_below(doc, page)
    )
    trim = (trim & media) if not (trim & media).is_empty else media
    has_bleed = media.x0 <= trim.x0 - bleed + 0.5 and media.y0 <= trim.y0 - bleed + 0.5
    has_bleed = has_bleed and media.x1 >= trim.x1 + bleed - 0.5 and media.y1 >= trim.y1 + bleed - 0.5

    doc.xref_set_key(xref, "CropBox", _pdf_box(trim))
    made = False
    strips: List[Tuple[pymupdf.Rect, bytes]] = []
    if bleed and not has_bleed:
        page = doc[page.number]
        sides = _edges_with_ink(page, page.rect)
        strips = _bleed_strips(page, page.rect, bleed, sides)
        made = bool(strips)

    slug = bleed + (_MARK_GAP + _MARK_LENGTH if marks else 0.0)
    sheet = pymupdf.Rect(trim.x0 - slug, trim.y0 - slug, trim.x1 + slug, trim.y1 + slug)
    for key in ("ArtBox", "CropBox"):
        doc.xref_set_key(xref, key, "null")
    doc.xref_set_key(xref, "MediaBox", _pdf_box(sheet))
    doc.xref_set_key(xref, "TrimBox", _pdf_box(trim))
    doc.xref_set_key(xref, "BleedBox", _pdf_box((trim.x0 - bleed, trim.y0 - bleed, trim.x1 + bleed, trim.y1 + bleed)))
    page = doc[page.number]
    page.wrap_contents()
    # Only what lies inside the bleed is printed, so that nothing runs into the crop marks.
    x, y, w, h = trim.x0 - bleed, trim.y0 - bleed, trim.width + 2 * bleed, trim.height + 2 * bleed
    contents = page.get_contents()
    before, after = doc.get_new_xref(), doc.get_new_xref()
    for new in (before, after):
        doc.update_object(new, "<<>>")
    doc.update_stream(before, f"q {x:.4f} {y:.4f} {w:.4f} {h:.4f} re W n\n".encode(), new=True)
    doc.update_stream(after, b"\nQ\n" + (_crop_marks(trim, bleed) if marks else b""), new=True)
    doc.xref_set_key(xref, "Contents", "[" + " ".join(f"{c} 0 R" for c in (before, *contents, after)) + "]")
    page = doc[page.number]
    for place, picture in strips:
        page.insert_image(place + (slug, slug, slug, slug), stream=picture, overlay=False, keep_proportion=False)
    return trim, made


def _same_size_for_all(doc: pymupdf.Document) -> Tuple[List[int], Tuple[float, float]]:
    """
    Scales single pages of nearly the same shape to the size that most pages have: a book is cut to one size.
    Pages of another shape, such as a folded map, stay as they are.
    """
    sizes = [(round(p.rect.width, 1), round(p.rect.height, 1)) for p in doc]
    (width, height), count = Counter(sizes).most_common(1)[0]
    scaled: List[int] = []
    if count <= len(sizes) / 2:
        return scaled, (width, height)
    for number, (w, h) in enumerate(sizes):
        if abs(w - width) <= 1 and abs(h - height) <= 1 or abs(w / h * height / width - 1) > 0.05:
            continue
        page = doc[number]
        if page.rotation:
            page.remove_rotation()
        bottom_up = _crop_from_below(doc, page)
        kind, value = doc.xref_get_key(page.xref, "TrimBox")
        if kind == "array" and any(abs(float(a) - b) > 1 for a, b in zip(value.strip("[]").split(), bottom_up)):
            continue  # already set up for print, with its own bleed
        scale = min(width / w, height / h)
        x = (width - w * scale) / 2 - bottom_up.x0 * scale
        y = (height - h * scale) / 2 - bottom_up.y0 * scale
        page.wrap_contents()
        contents = page.get_contents()
        before, after = doc.get_new_xref(), doc.get_new_xref()
        for new in (before, after):
            doc.update_object(new, "<<>>")
        clip = " ".join(f"{v:.4f}" for v in (bottom_up.x0, bottom_up.y0, bottom_up.width, bottom_up.height))
        doc.update_stream(before, f"q {scale:.6f} 0 0 {scale:.6f} {x:.4f} {y:.4f} cm {clip} re W n\n".encode(), new=True)
        doc.update_stream(after, b"\nQ\n", new=True)
        doc.xref_set_key(page.xref, "Contents", "[" + " ".join(f"{c} 0 R" for c in (before, *contents, after)) + "]")
        for key in ("CropBox", "TrimBox", "BleedBox", "ArtBox"):
            doc.xref_set_key(page.xref, key, "null")
        doc.xref_set_key(page.xref, "MediaBox", _pdf_box((0, 0, width, height)))
        scaled.append(number + 1)
    return scaled, (width, height)


def _crop_marks(trim: pymupdf.Rect, bleed: float) -> bytes:
    near, far = bleed + _MARK_GAP, bleed + _MARK_GAP + _MARK_LENGTH
    lines = []
    for x, outward in ((trim.x0, -1), (trim.x1, 1)):
        for y in (trim.y0, trim.y1):
            lines.append((x + outward * near, y, x + outward * far, y))
    for y, outward in ((trim.y0, -1), (trim.y1, 1)):
        for x in (trim.x0, trim.x1):
            lines.append((x, y + outward * near, x, y + outward * far))
    drawn = " ".join(f"{a:.3f} {b:.3f} m {c:.3f} {d:.3f} l S" for a, b, c, d in lines)
    return f"q 1 1 1 1 K {_MARK_WIDTH} w {drawn} Q\n".encode()


def _identify(doc: pymupdf.Document, standard: str, paper: str, title: str) -> None:
    profile_name, condition, description = PAPERS[paper]
    profile = doc.get_new_xref()
    doc.update_object(profile, "<</N 4>>")
    doc.update_stream(profile, (_ICC_FOLDER / profile_name).read_bytes(), new=True)
    doc.xref_set_key(profile, "N", "4")
    catalog = doc.pdf_catalog()
    doc.xref_set_key(
        catalog,
        "OutputIntents",
        f"[<</Type/OutputIntent/S/GTS_PDFX/OutputCondition({description.replace('(', '').replace(')', '')})"
        f"/OutputConditionIdentifier({condition})/RegistryName(http://www.color.org)/Info({condition})"
        f"/DestOutputProfile {profile} 0 R>>]",
    )
    for key in ("OpenAction", "AA", "AcroForm", "Names", "PageMode"):
        doc.xref_set_key(catalog, key, "null")

    now = datetime.now(timezone.utc)
    stamp = now.strftime("D:%Y%m%d%H%M%SZ")
    known = doc.metadata or {}
    doc.set_metadata(
        {
            "title": title,
            "author": known.get("author") or "",
            "subject": known.get("subject") or "",
            "keywords": known.get("keywords") or "",
            "creator": "Book print export",
            "producer": "MuPDF",
            "creationDate": stamp,
            "modDate": stamp,
        }
    )
    info = int(doc.xref_get_key(-1, "Info")[1].split()[0])
    doc.xref_set_key(info, "Trapped", "/False")
    doc.xref_set_key(info, "GTS_PDFXVersion", f"({standard})")
    iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    x4 = (
        '<rdf:Description rdf:about="" xmlns:pdfxid="http://www.npes.org/pdfx/ns/id/">'
        f"<pdfxid:GTS_PDFXVersion>{standard}</pdfxid:GTS_PDFXVersion></rdf:Description>"
    )
    doc.set_xml_metadata(
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?><x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:pdf="http://ns.adobe.com/pdf/1.3/"'
        ' xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/">'
        f'<dc:title><rdf:Alt><rdf:li xml:lang="x-default">{escape(title)}</rdf:li></rdf:Alt></dc:title>'
        "<pdf:Producer>MuPDF</pdf:Producer><pdf:Trapped>False</pdf:Trapped>"
        f"<xmp:CreateDate>{iso}</xmp:CreateDate><xmp:ModifyDate>{iso}</xmp:ModifyDate><xmp:MetadataDate>{iso}</xmp:MetadataDate>"
        "<xmp:CreatorTool>Book print export</xmp:CreatorTool>"
        f"<xmpMM:DocumentID>uuid:{uuid.uuid4()}</xmpMM:DocumentID><xmpMM:VersionID>1</xmpMM:VersionID>"
        "<xmpMM:RenditionClass>default</xmpMM:RenditionClass></rdf:Description>"
        f'{x4 if standard == PDF_X4 else ""}</rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
    )


def _page_list(pages: Sequence[int]) -> str:
    """1, 2, 3, 7 as "1-3, 7"."""
    ranges: List[List[int]] = []
    for page in sorted(set(pages)):
        if ranges and page == ranges[-1][1] + 1:
            ranges[-1][1] = page
        else:
            ranges.append([page, page])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in ranges)


def _coarse_pictures(doc: pymupdf.Document) -> List[int]:
    pages = []
    for page in doc:
        for info in page.get_image_info():
            box = pymupdf.Rect(info["bbox"])
            if box.width > 36 and box.height > 36 and info["width"] / box.width * 72 < _ENOUGH_DPI:
                pages.append(page.number + 1)
                break
    return pages


def _text_near_the_edge(doc: pymupdf.Document) -> List[int]:
    pages = []
    for page in doc:
        safe = page.rect + (_SAFE_MARGIN, _SAFE_MARGIN, -_SAFE_MARGIN, -_SAFE_MARGIN)
        words = [pymupdf.Rect(w[:4]) for w in page.get_text("words")]
        if any(w.intersects(page.rect) and not (w & page.rect).is_empty and not safe.contains(w) for w in words):
            pages.append(page.number + 1)
    return pages


def build_print_file(
    pdf_bytes: bytes,
    *,
    title: str,
    paper: str = "uncoated",
    standard: str = PDF_X4,
    bleed_mm: float = 3.0,
    marks: bool = True,
    leave_out: Sequence[int] = (),
) -> PrintFile:
    """
    Makes the print file of a finished book. The layout of the pages does not change. leave_out are the numbers
    of pages that are printed separately, such as the cover.
    """
    if paper not in PAPERS or standard not in (PDF_X4, PDF_X1A):
        raise ValueError(f"Unknown paper or standard: {paper}, {standard}")
    ink = _Ink(_ICC_FOLDER / PAPERS[paper][0])
    bleed = max(0.0, bleed_mm) * MM
    problems: List[str] = []
    notes: List[str] = []
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        kept = [number for number in range(len(doc)) if number + 1 not in set(leave_out)]
        if not kept:
            raise ValueError("No page is left to print.")
        if len(kept) < len(doc):
            doc.select(kept)
        doc.bake()
        for page in doc:
            for link in page.get_links():
                page.delete_link(link)
        for name in list(doc.embfile_names()):
            doc.embfile_del(name)
        scaled, (width, height) = _same_size_for_all(doc)
        sizes = {(round(p.rect.width / MM), round(p.rect.height / MM)) for p in doc}
        coarse, near_edge = _coarse_pictures(doc), _text_near_the_edge(doc)

        unreadable = _convert_images(doc, ink)
        _convert_colors(doc, ink)
        _drop_page_groups(doc)
        for number in _pages_with_other_colors(doc):
            doc[number].recolor(4)
        missing_fonts = embed_standard_fonts(doc)

        made_bleed: List[int] = []
        trim = pymupdf.Rect()
        for number in range(len(doc)):
            pymupdf.TOOLS.store_shrink(100)
            page_trim, made = _set_up_page(doc, doc[number], bleed, marks)
            trim = trim or page_trim
            if made:
                made_bleed.append(number + 1)
        _identify(doc, standard, paper, title.strip() or "Book")

        see_through = _transparent_pages(doc) if standard == PDF_X1A else []
        data = doc.tobytes(garbage=3, deflate=True, clean=False)
        count = len(doc)
    finally:
        doc.close()
    version = b"%PDF-1.6" if standard == PDF_X4 else b"%PDF-1.4"
    data = version + data[len(version) :]

    problems += _check(data)
    if unreadable:
        problems.append(f"Pictures on page(s) {_page_list(unreadable)} could not be converted for print.")
    if missing_fonts:
        problems.append(f"Fonts missing in the source file: {', '.join(missing_fonts)}. The printer may replace them.")
    if see_through:
        problems.append(
            f"Page(s) {_page_list(see_through)} use transparency, which PDF/X-1a does not allow. Choose PDF/X-4 instead."
        )
    if coarse:
        notes.append(f"Pictures on page(s) {_page_list(coarse)} have under {_ENOUGH_DPI} dots per inch and may look coarse.")
    if near_edge:
        notes.append(f"Text on page(s) {_page_list(near_edge)} is less than 5 mm from the cut.")
    if made_bleed:
        notes.append(
            f"Page(s) {_page_list(made_bleed)} print up to the edge without bleed. The edge was mirrored outward, please look at it."
        )
    if scaled:
        notes.append(
            f"Page(s) {_page_list(scaled)} had another size than the rest of the book. They were scaled to "
            f"{width / MM:.0f} x {height / MM:.0f} mm."
        )
    if len(sizes) > 1:
        notes.append("The pages have different sizes: " + ", ".join(f"{w} x {h} mm" for w, h in sorted(sizes)) + ".")
    if count % 4:
        notes.append(f"{count} pages cannot be bound as they are. Printers add blank pages up to {count + 4 - count % 4}.")
    return PrintFile(data, standard, (round(trim.width / MM, 1), round(trim.height / MM, 1)), count, problems, notes)


def _check(pdf_bytes: bytes) -> List[str]:
    """Reads the finished file again and looks for what would make it no valid print file."""
    problems = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        colored, unembedded, unboxed = [], set(), []
        for page in doc:
            spaces = [image[5] for image in page.get_images(full=True)]
            if any(space not in ("DeviceGray", "DeviceCMYK", "Separation", "DeviceN", "", "Indexed") for space in spaces):
                colored.append(page.number + 1)
            unembedded |= {font[3] for font in page.get_fonts(full=True) if font[1] == "n/a" and font[2] != "Type3"}
            if doc.xref_get_key(page.xref, "TrimBox")[0] != "array":
                unboxed.append(page.number + 1)
        colored += [number + 1 for number in _pages_with_other_colors(doc)]
        for xref in _content_streams(doc):
            if _RGB_OPERATOR.search(doc.xref_stream(xref) or b""):
                problems.append("Some text or lines still use screen colors.")
                break
        if colored:
            problems.append(f"Page(s) {_page_list(colored)} still use screen colors.")
        if unembedded:
            problems.append(f"Fonts not embedded: {', '.join(sorted(unembedded))}.")
        if unboxed:
            problems.append(f"Page(s) {_page_list(unboxed)} have no trim box.")
        if doc.xref_get_key(doc.pdf_catalog(), "OutputIntents")[0] != "array":
            problems.append("The printing condition is missing.")
    return problems
