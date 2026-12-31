"""Static TrueType copies of the STIX Two fonts that come with macOS (SIL Open Font License).

Chrome embeds variable and CFF fonts in a PDF as Type 3, which arXiv does not accept, and
static TrueType fonts as TrueType.  The copies are written to a folder given by the caller,
under other names, and only used to print the paper.
"""
from pathlib import Path

from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable
from fontTools.varLib.instancer import instantiateVariableFont

SYSTEM = Path("/System/Library/Fonts/Supplemental")


def rename(font, family, style):
    for record in list(font["name"].names):
        if record.nameID in (1, 2, 3, 4, 6, 16, 17, 21, 22, 25):
            font["name"].removeNames(nameID=record.nameID)
    for number, text in ((1, family), (2, style), (4, f"{family} {style}"), (6, f"{family}-{style}".replace(" ", ""))):
        font["name"].setName(text, number, 3, 1, 0x409)


def math_as_truetype(out):
    font = TTFont(SYSTEM / "STIXTwoMath.otf")
    order, source = font.getGlyphOrder(), font.getGlyphSet()
    glyf = newTable("glyf")
    glyf.glyphOrder, glyf.glyphs = order, {}
    for name in order:
        pen = TTGlyphPen(source)
        source[name].draw(Cu2QuPen(pen, 0.5, reverse_direction=True))
        glyf.glyphs[name] = pen.glyph()
    font["loca"], font["glyf"] = newTable("loca"), glyf
    font["hmtx"].metrics = {
        n: (font["hmtx"].metrics[n][0], getattr(glyf.glyphs[n], "xMin", 0) if glyf.glyphs[n].numberOfContours else 0)
        for n in order
    }
    head, maxp = font["head"], font["maxp"]
    head.glyphDataFormat, head.indexToLocFormat = 0, 1
    maxp.tableVersion = 0x00010000
    for key in ("maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs",
                "maxStackElements", "maxSizeOfInstructions", "maxComponentElements", "maxPoints",
                "maxContours", "maxCompositePoints", "maxCompositeContours", "maxComponentDepth"):
        setattr(maxp, key, 1 if key == "maxZones" else 0)
    font["post"].formatType, font["post"].extraNames, font["post"].mapping = 2.0, [], {}
    for table in ("CFF ", "VORG"):
        if table in font:
            del font[table]
    font.sfntVersion = "\x00\x01\x00\x00"
    rename(font, "Paper Math", "Regular")
    font.save(out / "PaperMath.ttf")


def prepare(out):
    """Create the fonts if they are not there yet.  Returns the @font-face rules."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rules = []
    for file, style in (("STIXTwoText.ttf", "normal"), ("STIXTwoText-Italic.ttf", "italic")):
        for weight in (400, 700):
            target = out / f"PaperText-{style}-{weight}.ttf"
            if not target.exists():
                font = instantiateVariableFont(TTFont(SYSTEM / file), {"wght": weight})
                rename(font, "Paper Text", f"{style}{weight}")
                font.save(target)
            rules.append(
                f'@font-face{{font-family:"Paper Text";font-style:{style};font-weight:{weight};src:url("{target.as_uri()}")}}'
            )
    if not (out / "PaperMath.ttf").exists():
        math_as_truetype(out)
    rules.append(f'@font-face{{font-family:"Paper Math";src:url("{(out / "PaperMath.ttf").as_uri()}")}}')
    return "\n".join(rules)
