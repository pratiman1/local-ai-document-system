"""
Places MuPDF-shaped text as outlines, with every letter shape stored once per document.

Outlines avoid broken letters in Indic and Arabic scripts, but repeating the curves for each occurrence made books
of 50 to 265 MB. Here a letter is a small form that all pages refer to.
"""

import hashlib
import re
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple
from xml.etree import ElementTree

import pymupdf

_SVG = "{http://www.w3.org/2000/svg}"
_HREF = "{http://www.w3.org/1999/xlink}href"
_PATH_PART = re.compile(r"([A-Za-z])|([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")
_OPERANDS = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "Z": 0}
_CAPS = {"butt": 0, "round": 1, "square": 2}
_JOINS = {"miter": 0, "round": 1, "bevel": 2}
_DRAWING = "KDrawing"  # marks the forms that only draw letters, never hold text
# Letters may rise out of the box of their text, in Nastaliq most of all. They are drawn in full up to this many points
# around it, as a letter without its dots is another letter.
_ROOM_AROUND = 40
_UNITS = 1000  # letter forms use whole thousandths of the font size, the precision of the fonts themselves


class _Unsupported(Exception):
    """The drawing has something other than letters and plain lines."""


_KEPT_DOCUMENTS = 4
_FORMS_OF: "OrderedDict[int, Dict[str, int]]" = OrderedDict()  # by the number PyMuPDF gives each open document
_LOCK = threading.Lock()


def _forms_of(target: "pymupdf.Document") -> Dict[str, int]:
    """The letter forms already stored in this document: object number by the name of the shape."""
    with _LOCK:
        forms = _FORMS_OF.setdefault(target._graft_id, {})
        _FORMS_OF.move_to_end(target._graft_id)
        while len(_FORMS_OF) > _KEPT_DOCUMENTS:
            _FORMS_OF.popitem(last=False)
    return forms


def _num(value: float, digits: int = 3) -> str:
    text = f"{value:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _path_operators(data: str, scale: float, digits: int) -> Tuple[str, List[Tuple[float, float]]]:
    """SVG path data as PDF operators, and all its points."""
    out: List[str] = []
    points: List[Tuple[float, float]] = []
    x = y = 0.0
    command, numbers = "", []  # type: str, List[float]

    def flush() -> None:
        nonlocal x, y, command, numbers
        if not command:
            if numbers:
                raise _Unsupported("numbers without a command")
            return
        size = _OPERANDS.get(command)
        if size is None or (size and (not numbers or len(numbers) % size)) or (not size and numbers):
            raise _Unsupported(f"path command {command}")
        if not size:
            out.append("h")
        for start in range(0, len(numbers), size or 1):
            part = numbers[start : start + size]
            if command == "H":
                part = [part[0], y]
            elif command == "V":
                part = [x, part[0]]
            x, y = part[-2:]
            points.extend(zip(part[::2], part[1::2]))
            operator = "c" if command == "C" else "m" if command == "M" and start == 0 else "l"
            out.append(" ".join(_num(v * scale, digits) for v in part) + " " + operator)
        numbers = []

    position = 0
    for match in _PATH_PART.finditer(data):
        if data[position : match.start()].strip(" ,\t\r\n"):
            raise _Unsupported("path data")
        position = match.end()
        if match.group(1):
            flush()
            command = match.group(1)
        else:
            numbers.append(float(match.group(2)))
    if data[position:].strip():
        raise _Unsupported("path data")
    flush()
    return "\n".join(out), points


def _color(value: str, operator: str) -> str:
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        raise _Unsupported(f"color {value}")
    return " ".join(_num(int(value[i : i + 2], 16) / 255.0, 4) for i in (1, 3, 5)) + f" {operator}\n"


def _only(element: Any, allowed: set) -> None:
    unknown = set(element.attrib) - allowed
    if unknown:
        raise _Unsupported(f"{element.tag} with {sorted(unknown)}")


def _new_stream(target: "pymupdf.Document", dictionary: str, content: str) -> int:
    xref = target.get_new_xref()
    target.update_object(xref, dictionary)
    target.update_stream(xref, content.encode("ascii"))
    return xref


def _letter_form(target: "pymupdf.Document", forms: Dict[str, int], data: str) -> int:
    """The form for one letter shape, or 0 for a blank."""
    if not data.strip():
        return 0
    name = "/" + hashlib.sha256(data.encode("utf-8")).hexdigest()[:16]
    xref = forms.get(name, 0)
    # A cleaning save renumbers objects, so the name in the object is checked before it is used again.
    if xref and xref < target.xref_length() and target.xref_get_key(xref, "KLetter")[1] == name:
        return xref
    operators, points = _path_operators(data, _UNITS, 0)
    if not points:
        return 0
    xs, ys = [p[0] * _UNITS for p in points], [p[1] * _UNITS for p in points]
    box = f"{_num(min(xs) - 2, 0)} {_num(min(ys) - 2, 0)} {_num(max(xs) + 2, 0)} {_num(max(ys) + 2, 0)}"
    size = 1 / _UNITS
    forms[name] = _new_stream(
        target,
        f"<</Type/XObject/Subtype/Form/BBox[{box}]/Matrix[{size} 0 0 {size} 0 0]/Resources<<>>/KLetter{name}>>",
        f"{operators}\nf",
    )
    return forms[name]


def _line_operators(element: Any) -> str:
    _only(
        element,
        {"d", "fill", "stroke", "stroke-width", "stroke-linecap", "stroke-linejoin", "stroke-miterlimit", "transform"},
    )
    operators, _points = _path_operators(element.get("d", ""), 1.0, 3)
    fill, stroke = element.get("fill", "#000000"), element.get("stroke", "none")
    if not operators or (fill == "none" and stroke == "none"):
        return ""
    if fill != "none" and stroke != "none":
        raise _Unsupported("filled and stroked path")
    place = " ".join(_num(v, 5) for v in _matrix(element)) + " cm\n"
    if fill != "none":
        return "q\n" + place + _color(fill, "rg") + operators + "\nf\nQ\n"
    cap, join = _CAPS.get(element.get("stroke-linecap", "butt")), _JOINS.get(element.get("stroke-linejoin", "miter"))
    if cap is None or join is None:
        raise _Unsupported("line style")
    style = f"{_num(float(element.get('stroke-width', '1')))} w {cap} J {join} j {element.get('stroke-miterlimit', '4')} M\n"
    return "q\n" + place + _color(stroke, "RG") + style + operators + "\nS\nQ\n"


def _matrix(element: Any) -> Tuple[float, ...]:
    text = element.get("transform", "matrix(1,0,0,1,0,0)")
    match = re.fullmatch(r"matrix\(([^)]*)\)", text)
    values = tuple(float(v) for v in match.group(1).split(",")) if match else ()
    if len(values) != 6:
        raise _Unsupported(f"transform {text}")
    return values


def _covers_page(path: Any, width: float, height: float) -> bool:
    """Whether a clip is an upright rectangle around the whole page, which cuts nothing off."""
    _operators, points = _path_operators(path.get("d", ""), 1.0, 3)
    a, b, c, d, e, f = _matrix(path)
    xs = [a * x + c * y + e for x, y in points]
    ys = [b * x + d * y + f for x, y in points]
    corners = {(round(x, 2), round(y, 2)) for x, y in zip(xs, ys)}
    if len(corners) != 4 or len({x for x, _y in corners}) != 2 or len({y for _x, y in corners}) != 2:
        return False
    slack = 0.05
    return min(xs) <= slack and min(ys) <= slack and max(xs) >= width - slack and max(ys) >= height - slack


def _drawn_elements(root: Any, whole_page_clips: set) -> List[Any]:
    found: List[Any] = []
    for element in root:
        if element.tag == _SVG + "defs":
            continue
        if element.tag == _SVG + "g":
            _only(element, {"clip-path"})
            clip = element.get("clip-path")
            if clip is not None and clip not in whole_page_clips:
                raise _Unsupported("clip")
            found.extend(_drawn_elements(element, whole_page_clips))
        elif element.tag in (_SVG + "use", _SVG + "path"):
            found.append(element)
        else:
            raise _Unsupported(element.tag)
    return found


def _drawing(target: "pymupdf.Document", svg: str) -> Tuple[int, float, float]:
    """Stores the drawing as one form in the document. Returns its object number, width and height."""
    root = ElementTree.fromstring(svg)
    _x, _y, width, height = (float(v) for v in root.get("viewBox", "").split())
    shapes: Dict[str, str] = {}
    clips = set()
    for defs in root.iter(_SVG + "defs"):
        for item in defs:
            if item.tag == _SVG + "path":
                _only(item, {"id", "d"})
                shapes["#" + item.get("id", "")] = item.get("d", "")
            elif item.tag == _SVG + "clipPath":
                if len(item) == 1 and _covers_page(item[0], width, height):
                    clips.add(f"url(#{item.get('id')})")
            else:
                raise _Unsupported(item.tag)

    forms = _forms_of(target)
    content = [f"1 0 0 -1 0 {_num(height)} cm\n"]
    names: Dict[int, str] = {}
    form_of: Dict[str, int] = {}  # looked up once for each shape, as most letters occur many times
    run: Optional[Tuple[Any, ...]] = None  # color and matrix of the letters being written
    at_x = at_y = 0.0
    for element in _drawn_elements(root, clips):
        if element.tag == _SVG + "path":
            if run is not None:
                content.append("Q\n")
                run = None
            content.append(_line_operators(element))
            continue
        _only(element, {"data-text", _HREF, "transform", "fill"})
        shape = shapes.get(element.get(_HREF, ""))
        if shape is None:
            raise _Unsupported("letter")
        if shape not in form_of:
            form_of[shape] = _letter_form(target, forms, shape)
        form = form_of[shape]
        if not form:
            continue
        a, b, c, d, e, f = _matrix(element)
        determinant = a * d - b * c
        if abs(determinant) < 1e-9:
            continue
        fill = element.get("fill", "#000000")
        if run != (fill, a, b, c, d):
            content.append("Q\nq\n" if run is not None else "q\n")
            content.append(_color(fill, "rg"))
            content.append(" ".join(_num(v, 5) for v in (a, b, c, d, e, f)) + " cm\n")
            run, at_x, at_y = (fill, a, b, c, d), e, f
        # Steps are in units of the font size. The position is followed as rounded, so that errors do not add up.
        dx, dy = e - at_x, f - at_y
        step_x = round((d * dx - c * dy) / determinant, 4)
        step_y = round((a * dy - b * dx) / determinant, 4)
        if step_x or step_y:
            content.append(f"1 0 0 1 {_num(step_x, 4)} {_num(step_y, 4)} cm\n")
            at_x += a * step_x + c * step_y
            at_y += b * step_x + d * step_y
        content.append(f"/{names.setdefault(form, f'G{len(names)}')} Do\n")
    if run is not None:
        content.append("Q\n")

    letters = "".join(f"/{name} {xref} 0 R" for xref, name in names.items())
    box = " ".join(_num(v) for v in (-_ROOM_AROUND, -_ROOM_AROUND, width + _ROOM_AROUND, height + _ROOM_AROUND))
    drawing = _new_stream(
        target, f"<</Type/XObject/Subtype/Form/BBox[{box}]/Resources<</XObject<<{letters}>>>>/{_DRAWING} true>>", "".join(content)
    )
    return drawing, width, height


def without_letter_shapes(pdf_bytes: bytes) -> bytes:
    """
    The same document without its drawn letters, for reading its text only. The text stands apart from the
    drawings, and a page with thousands of drawn letters takes long to read.
    """
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        for xref in range(1, doc.xref_length()):
            if doc.xref_get_key(xref, _DRAWING)[1] == "true":
                doc.update_stream(xref, b" ")
        return doc.tobytes()


def _place_form(page: "pymupdf.Page", rect: "pymupdf.Rect", form: int, width: float, height: float) -> bool:
    """
    Shows a form in the middle of `rect`, as large as fits, like `Page.show_pdf_page`. That one lists all fonts,
    images and forms of the page again at each call, with those in every letter drawn before. Returns False when the
    page has no resources of its own.
    """
    target = page.parent
    holder, path = page.xref, ""
    for key in ("Resources", "XObject"):
        kind, value = target.xref_get_key(holder, path + key)
        if kind == "xref":
            holder, path = int(value.split()[0]), ""
        elif kind == "dict" or key == "XObject":
            path += key + "/"
        else:
            return False
    place = rect * ~page.transformation_matrix
    scale = min(place.width / width, place.height / height)
    left = (place.x0 + place.x1 - scale * width) / 2.0
    bottom = (place.y0 + place.y1 - scale * height) / 2.0
    target.xref_set_key(holder, f"{path}KD{form}", f"{form} 0 R")
    page.wrap_contents()
    matrix = " ".join(_num(v, 5) for v in (scale, 0.0, 0.0, scale, left, bottom))
    pymupdf.TOOLS._insert_contents(page, f"\nq {matrix} cm /KD{form} Do Q\n".encode("ascii"), True)
    return True


def place_svg_with_shared_letters(page: "pymupdf.Page", rect: "pymupdf.Rect", svg: str) -> bool:
    """Draws MuPDF's text SVG into `rect`. Returns False, with nothing drawn, for a drawing it does not know."""
    target = page.parent
    try:
        drawing, width, height = _drawing(target, svg)
    except (_Unsupported, ElementTree.ParseError, ValueError):
        return False
    if _place_form(page, rect, drawing, width, height):
        return True
    with pymupdf.open() as blank:
        blank.new_page(width=width, height=height)
        # PyMuPDF then places the form that is already here, instead of copying the blank page.
        target.ShownPages[(blank._graft_id, 0)] = drawing
        page.show_pdf_page(rect, blank, 0)
    return True
