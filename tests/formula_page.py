"""
Pages as an equation editor sets them, with loose lines for every sign, written down in a short form:
`block:line|line`, a line being `x,y,width` in tenths of a point (an empty y is that of the line before), then for
each span a letter for its style and its text. "~3D" stands for the sign with the code F03D of a Symbol font.
"""

import re

import pymupdf

# Style: size, line height, flags (0 Symbol font, 4 upright, 6 italic), of the letter in front of the text.
STYLES = {
    "c": (11.5, 12.7, 4), "l": (11.5, 12.7, 6), "m": (11.5, 12.7, 0), "e": (11.0, 12.2, 4), "g": (11.0, 12.2, 6),
    "h": (11.0, 13.5, 0), "d": (8.2, 9.1, 4), "f": (8.2, 9.1, 6), "o": (17.6, 21.5, 0),
}  # fmt: skip

FOURIER = """
90:1218,4368,3926cNote that the usage of the odd extension (not a series of functions) out of the way we|1008,4506,4136ccan now take a look at the Fourier series for certain functions for the convergence of the
91:3174,5317,41d0|1897,5375,83d=1
92:3049,5153,55e2|1609,5223,132e(`e `e)|2120,,127esin|3324,,272e(`e `e)sin|4025,,598e    =1,2,3,...|3194,5163,46fL|2056,5276,41fn|2871,,41fn|1853,5375,41fn
93:2328,5153,163gn`g `gx|3675,,164gn`g `gx|1546,5223,156gg`g `gx|1992,,67gB|2807,,67gB|3261,,157gg`g `gx|3917,,103gdx|4137,,55gn|2381,5309,61gL|3046,,61gL|3728,,61gL
94:1883,5117,58n~A5|2383,5141,60h~70|3733,,60h~70|2261,5149,42h~E6|2513,,42h~F6|3610,,42h~E6|3862,,42h~F6|1766,5210,61h~3D|2949,,60h~3D|2261,5228,42h~E7|2513,,42h~F7|3610,,42h~E7|3862,,42h~F7|2261,5297,42h~E8|2513,,42h~F8|3610,,42h~E8|3862,,42h~F8|1850,5173,125o~E5|3132,5189,48o~F2
95:1218,5493,3929cFinally, because we know that `lg`c(`lx`c) =`l f`c(`lx`c) on 0 `m~A3`c `lx`c `m~A3`c `lL `cwe can also see that as long as|1008,5644,901cwe are on it then,
"""

MATRIX = """
5:1218,1878,3926cYou cannot take back what these brackets around numbers mean. Here is the work for this|1008,2016,871csmall problem.
8:2108,2224,55e1|2354,,55e2|2543,,55e3|2791,,55e2|3361,,55e1|3581,,55e2|3766,,55e3|4013,,55e2|2144,2389,55e1|2323,,55e1|2573,,54e2|2761,,55e3|3362,,55e0|3585,,55e1|3765,,55e1|3981,,55e1
9:2111,2554,55e2|2359,,55e1|2542,,55e3|2759,,54e1|3362,,55e0|3551,,55e3|3798,,55e3|3982,,55e5
10:2944,2224,67hR|3151,,67hR|2978,2389,67hR|3186,,67hR|3065,2212,60h~2B|2294,,61h~2D|2731,,61h~2D|3521,,60h~2D|3952,,60h~2D|2028,2220,42h~E6|2856,,42h~F6|3306,,42h~E6|4079,,42h~F6|2028,2320,42h~E7|2856,,42h~F7|3306,,42h~E7|4079,,42h~F7|2911,2376,60h~2D|3100,,60h~2B|2084,,61h~2D|2513,,60h~2D|3525,,60h~2D|2028,2424,42h~E7|2856,,42h~F7|3306,,42h~E7|4079,,42h~F7|2299,2542,60h~2D|3737,,61h~2D|3044,2545,109h~AE|2028,2570,42h~E8|2856,,42h~F8|3306,,42h~E8|4079,,42h~F8
14:1218,2902,3738cWe will not do any further steps in this example. Let us go back to something else now.
"""

# One block holds the last signs of a formula and the paragraph below it.
JOINED = """
28:2993,4269,55e3|3144,,174e2`e `e1
33:3416,4269,49gx|2543,4121,145gy`g `gx
37:2753,4109,60h~3D
38:3064,4256,60h~2D|3329,,60h~2B|1182,4412,3924cSubstituting the initial condition gives us that the plus sign is the correct one. The explicit|972,4550,742csolution is then,
"""

# "s + 8" looks like a word of an index and its page.
TRANSFORM = """
7:1218,1660,3727cNow take the Laplace transform of everything and plug in the initial conditions there.
8:1500,1900,49gY|1600,,42e(|1660,,43gs|1720,,42e)|1800,,60h~3D|1900,,43gs|1960,,60h~2B|2040,,55e8
9:1500,2100,49gG|1600,,42e(|1660,,43gs|1720,,42e)|1800,,60h~3D|1900,,43gs|1960,,60h~2D|2040,,55e4
"""


def lines_of(page_text):
    """(block, x, y, width, [(style, text)]) for each line, in points."""
    for row in page_text.strip().splitlines():
        block, content = row.split(":", 1)
        y = 0.0
        for part in content.split("|"):
            place = re.match(r"(\d+),(\d*),(\d+)", part)
            y = float(place.group(2)) / 10 if place.group(2) else y
            spans = [(s[0].replace("n", "h"), s[1:]) for s in part[place.end() :].split("`")]
            yield int(block), float(place.group(1)) / 10, y, float(place.group(3)) / 10, spans


def blocks_of(page_text):
    """The page as `get_text("dict")` gives it, with the codes of the Symbol font."""
    blocks = {}
    for number, x, y, width, spans in lines_of(page_text):
        height = max(STYLES[style][1] for style, _ in spans)
        box = (x, y, x + width, y + height)
        made = [
            {
                "text": re.sub("~([0-9A-F]{2})", lambda m: chr(0xF000 + int(m.group(1), 16)), text),
                "size": STYLES[style][0], "flags": STYLES[style][2], "font": "CIDFont", "color": 0, "bbox": box,
                "origin": (x, y + 0.8 * height),
            }
            for style, text in spans
        ]  # fmt: skip
        blocks.setdefault(number, []).append({"bbox": box, "dir": (1.0, 0.0), "wmode": 0, "spans": made})
    return [
        {
            "type": 0, "number": number, "lines": lines,
            "bbox": tuple(edge(ln["bbox"][i] for ln in lines) for i, edge in enumerate((min, min, max, max))),
        }
        for number, lines in blocks.items()
    ]  # fmt: skip


def pdf_of(page_text):
    """The same page as a real PDF."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    for _, x, y, _, spans in lines_of(page_text):
        for style, text in spans:
            size, _, flags = STYLES[style]
            name = {0: "symb", 4: "tiro", 6: "tiit"}[flags]
            text = re.sub("~([0-9A-F]{2})", lambda m: _SYMBOL[m.group(1)], text)
            page.insert_text((x, y + size), text, fontsize=size, fontname=name)
            x += pymupdf.get_text_length(text, name, size)
    return doc.tobytes()


# The built-in Symbol font is asked for a sign by its Unicode letter.
_SYMBOL = {
    "3D": "=", "2B": "+", "2D": "-", "A3": "\u00a3", "A5": "\u00a5", "70": "p", "E5": "\u00e5", "F2": "\u00f2", "AE": "\u00ae",
    "E6": "\u00e6", "E7": "\u00e7", "E8": "\u00e8", "F6": "\u00f6", "F7": "\u00f7", "F8": "\u00f8",
}  # fmt: skip
