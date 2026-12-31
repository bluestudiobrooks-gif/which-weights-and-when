"""Turn a small subset of LaTeX mathematics into MathML, which Chrome typesets by itself."""
from __future__ import annotations

import re

GREEK = dict(
    alpha="α", beta="β", gamma="γ", delta="δ", epsilon="ε", eta="η", theta="θ", lambda_="λ", mu="μ", pi="π",
    rho="ρ", sigma="σ", tau="τ", phi="φ", omega="ω", ell="ℓ",
)
GREEK["lambda"] = "λ"
UPRIGHT = dict(Delta="Δ", Sigma="Σ", Omega="Ω", infty="∞", partial="∂", nabla="∇")
OPERATORS = dict(
    cdot="·", times="×", leq="≤", geq="≥", neq="≠", approx="≈", sim="∼", to="→", ldots="…", top="⊤", mid="|",
    pm="±", odot="⊙",
)
OPERATORS["in"] = "∈"
FENCES = dict(lVert="‖", rVert="‖", lvert="|", rvert="|", lfloor="⌊", rfloor="⌋")
FUNCTIONS = {"max", "min", "round", "log", "exp", "sigmoid", "rank"}
SPACES = {",": ".17em", ";": ".28em", ":": ".22em", "!": "-.1em", " ": ".3em", "quad": "1.1em"}
ACCENTS = dict(hat="^", bar="¯", tilde="~")
CALLIGRAPHIC = dict(L="ℒ", N="𝒩")
TOKEN = re.compile(r"\\[a-zA-Z]+|\\[,;:!|{}% ]|\\\\|[{}^_&]|\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?|\s+|.")


def escape(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class _Parser:
    def __init__(self, source, block):
        self.source, self.block = source, block
        self.tokens = [t for t in TOKEN.findall(source) if not t.isspace()]
        self.at = 0
        self.texts = iter(re.findall(r"\\text\{([^}]*)\}", source))  # spaces matter inside \text

    def next(self):
        self.at += 1
        return self.tokens[self.at - 1]

    def peek(self):
        return self.tokens[self.at] if self.at < len(self.tokens) else None

    def group(self):
        if self.peek() == "{":
            self.next()
            inside = self.row("}")
            self.next()
            return f"<mrow>{inside}</mrow>"
        return self.atom()

    def raw(self):
        assert self.next() == "{", self.source
        parts = []
        while self.peek() != "}":
            parts.append(self.next())
        self.next()
        return "".join(parts)

    def atom(self):
        token = self.next()
        if token == "{":
            self.at -= 1
            return self.group()
        if token[0].isdigit():
            return f"<mn>{token}</mn>"
        if token[0] != "\\":
            if token.isalpha():
                return f"<mi>{token}</mi>"
            if token == "|":
                return '<mo stretchy="false" lspace="0" rspace="0">|</mo>'
            if token in "()[]":
                return f'<mo stretchy="false">{token}</mo>'
            return f"<mo>{escape({'-': '−', '*': '∗'}.get(token, token))}</mo>"
        name = token[1:]
        if name in GREEK:
            return f"<mi>{GREEK[name]}</mi>"
        if name in UPRIGHT:
            return f'<mi mathvariant="normal">{UPRIGHT[name]}</mi>'
        if name in OPERATORS:
            return f"<mo>{OPERATORS[name]}</mo>"
        if name in FENCES:
            return f'<mo stretchy="false" lspace="0" rspace="0">{FENCES[name]}</mo>'
        if name in FUNCTIONS:
            return f"<mi>{name}</mi>"
        if name == "sum":
            return "<mo>∑</mo>"
        if name == "frac":
            return f"<mfrac>{self.group()}{self.group()}</mfrac>"
        if name == "sqrt":
            return f"<msqrt>{self.group()}</msqrt>"
        if name == "mathbf":
            bold = "".join(chr((0x1D41A - 97 if c.islower() else 0x1D400 - 65) + ord(c)) for c in self.raw())
            return f"<mi>{bold}</mi>"
        if name == "mathrm":
            word = self.raw()
            return f'<mi mathvariant="normal">{word}</mi>' if len(word) == 1 else f"<mi>{escape(word)}</mi>"
        if name == "mathcal":
            return f"<mi>{CALLIGRAPHIC[self.raw()]}</mi>"
        if name == "text":
            self.raw()
            return f"<mtext>{escape(next(self.texts))}</mtext>".replace(" ", "\u00a0")
        if name in ACCENTS:
            return f'<mover accent="true">{self.group()}<mo stretchy="false">{ACCENTS[name]}</mo></mover>'
        if name in ("left", "right"):
            fence = self.next().lstrip("\\")
            return "" if fence == "." else f'<mo stretchy="true" fence="true">{fence}</mo>'
        if name in SPACES:
            return f'<mspace width="{SPACES[name]}"/>'
        if name in "{}%":
            return f'<mo stretchy="false">{name}</mo>'
        raise ValueError(f"unknown command {token} in {self.source}")

    def item(self):
        first = self.peek()
        big = first == "\\sum" or (self.block and first in ("\\max", "\\min"))
        base, below, above = self.atom(), None, None
        while self.peek() in ("_", "^"):
            if self.next() == "_":
                below = self.group()
            else:
                above = self.group()
        if above and base.startswith("<mover"):  # an accent must not push the exponent up
            base = f'<mpadded height=".72em">{base}</mpadded>'
        under, over, both = ("munder", "mover", "munderover") if big and self.block else ("msub", "msup", "msubsup")
        if below and above:
            return f"<{both}>{base}{below}{above}</{both}>"
        if below:
            return f"<{under}>{base}{below}</{under}>"
        return f"<{over}>{base}{above}</{over}>" if above else base

    def row(self, end=None):
        parts = []
        while self.peek() is not None and self.peek() != end:
            function = self.peek().lstrip("\\") in FUNCTIONS
            parts.append(self.item())
            if function and self.peek() not in (None, end, "(", "\\left", "\\,"):
                parts.append('<mspace width=".17em"/>')
        return "".join(parts)


def mathml(source: str, block: bool = False) -> str:
    display = ' display="block"' if block else ""
    return f"<math{display}><mrow>{_Parser(source, block).row()}</mrow></math>"
