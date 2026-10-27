# -*- coding: utf-8 -*-
"""Convert fragments of the HTML review to LaTeX in the conventions of progress_review_latex/main.tex."""
import html as H
import re
from html.parser import HTMLParser

GREEK = {"κ": r"\kappa", "λ": r"\lambda", "μ": r"\mu", "ω": r"\omega", "θ": r"\theta", "ε": r"\varepsilon",
         "η": r"\eta", "ρ": r"\rho", "σ": r"\sigma", "α": r"\alpha", "β": r"\beta", "δ": r"\delta", "Δ": r"\Delta"}
SYM = {"≤": r"\le", "≥": r"\ge", "≈": r"\approx", "×": r"\times", "±": r"\pm", "−": "-", "→": r"\to", "∑": r"\sum",
       "‖": r"\|", "·": r"\cdot", "⅕": r"\tfrac{1}{5}", "∈": r"\in", "√": r"\surd", "∞": r"\infty", "≠": r"\ne",
       "⁻": "-", "∼": r"\sim", "≪": r"\ll", "≫": r"\gg", "°": r"^\circ", "′": "'", "∝": r"\propto"}
WORDS = {"max": r"\max", "min": r"\min", "log": r"\log", "exp": r"\exp", "mean": r"\operatorname{mean}",
         "diag": r"\operatorname{diag}", "sqrt": r"\sqrt"}
SPECIAL = [("L<sub>struct</sub>", "\x01Lstruct\x02"), ("L<sub>obj</sub>", "\x01Lobj\x02"), ("L<sub>reg</sub>", "\x01Lreg\x02"),
           ("&lambda;<sub>max</sub>", "\x01lmax\x02"), ("&lambda;<sub>min</sub>", "\x01lmin\x02"),
           ("λ<sub>max</sub>", "\x01lmax\x02"), ("λ<sub>min</sub>", "\x01lmin\x02")]


def esc_text(s):
    out = []
    for ch in s:
        if ch in "\\":
            out.append(r"\textbackslash{}")
        elif ch in "{}%&#_$":
            out.append("\\" + ch)
        elif ch == "^":
            out.append(r"\^{}")
        elif ch == "~":
            out.append(r"\textasciitilde{}")
        elif ch == "\u00a0":
            out.append("~")
        elif ord(ch) in (0x2009, 0x202F):
            out.append(r"\,")
        elif ch == "–":
            out.append("--")
        elif ch == "—":
            out.append("---")
        elif ch == "’":
            out.append("'")
        elif ch == "‘":
            out.append("`")
        elif ch == "“":
            out.append("``")
        elif ch == "”":
            out.append("''")
        elif ch == "…":
            out.append(r"\dots{}")
        elif ch == "§":
            out.append(r"\S")
        elif ch == "†":
            out.append(r"$^\dagger$")
        elif ch == "‡":
            out.append(r"$^\ddagger$")
        elif ch in GREEK:
            out.append("$" + GREEK[ch] + "$")
        elif ch in SYM:
            out.append("$" + SYM[ch] + "$")
        else:
            out.append(ch)
    s = "".join(out)
    return s.replace("$$", "")            # adjacent inline maths merge


def esc_math(s):
    out = []
    i = 0
    while i < len(s):
        ch = s[i]
        m = re.match(r"(max|min|log|exp|mean|diag)\b", s[i:])
        if m and (i == 0 or not s[i - 1].isalpha()):
            out.append(WORDS[m.group(1)] + " "); i += len(m.group(1)); continue
        if ch in GREEK:
            out.append(GREEK[ch] + " ")
        elif ch in SYM:
            out.append(SYM[ch] + " ")
        elif ch in "{}":
            out.append("\\" + ch)
        elif ch in "%&#_":
            out.append("\\" + ch)
        elif ch == "\u00a0":
            out.append(r"\ ")
        elif ord(ch) in (0x2009, 0x202F):
            out.append(r"\,")
        elif ch == "–":
            out.append("-")
        elif ch == "’":
            out.append("'")
        else:
            out.append(ch)
        i += 1
    return re.sub(r" +([)\],.|/=+-])", r"\1", "".join(out)).replace(r"\ ", r"\ ")


class Conv(HTMLParser):
    def __init__(self, math=False):
        super().__init__(convert_charrefs=True)
        self.stack = [[]]
        self.tags = []
        self.math = 0 if not math else 1

    def out(self, s):
        self.stack[-1].append(s)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get("class", "")
        if tag == "br":
            self.out(r"\newline "); return
        if tag == "img":
            return
        self.tags.append((tag, a))
        self.stack.append([])
        if tag == "span" and "m" in cls.split():
            self.math += 1

    def handle_endtag(self, tag):
        if not self.tags:
            return
        while self.tags and self.tags[-1][0] != tag:
            self._close()
        if self.tags:
            self._close()

    def _close(self):
        tag, a = self.tags.pop()
        inner = "".join(self.stack.pop())
        cls = a.get("class", "").split()
        inmath = self.math > (1 if (tag == "span" and "m" in cls) else 0)
        if tag in ("strong", "b"):
            r = r"\textbf{" + inner + "}"
        elif tag in ("em", "i"):
            r = r"\emph{" + inner + "}"
        elif tag == "code":
            r = r"\code{" + inner + "}"
        elif tag == "sub":
            if self.math:
                r = "_{" + (r"\mathrm{" + inner + "}" if re.fullmatch(r"[A-Za-z]{2,}", inner) else inner) + "}"
            else:
                r = "$_{" + (r"\mathrm{" + inner + "}" if re.fullmatch(r"[A-Za-z]{2,}", inner) else inner) + "}$"
        elif tag == "sup":
            if self.math:
                r = "^{" + inner + "}"
            else:
                r = "$^{" + inner.replace("$", "") + "}$"
        elif tag == "span" and "m" in cls:
            self.math -= 1
            r = inner if inmath else "$" + inner + "$"
        elif tag == "a":
            href = a.get("href", "")
            if href.startswith("#"):
                r = r"\sref{" + href[1:] + "}{" + inner + "}"
            elif href:
                r = r"\href{" + href.replace("%", r"\%").replace("#", r"\#") + "}{" + inner + "}"
            else:
                r = inner
        else:
            r = inner
        self.out(r)

    def handle_data(self, d):
        self.out(esc_math(d) if self.math else esc_text(d))

    def result(self):
        while self.tags:
            self._close()
        return "".join(self.stack[0])


def inline(frag):
    for a, b in SPECIAL:
        frag = frag.replace(a, b)
    frag = re.sub(r"\s+", " ", frag)
    c = Conv(); c.feed(frag); c.close()
    s = c.result()
    s = s.replace("\x01Lstruct\x02", r"\Lstruct{}").replace("\x01Lobj\x02", r"\Lobj{}").replace("\x01Lreg\x02", r"\Lreg{}")
    s = s.replace("\x01lmax\x02", r"\lmax{}").replace("\x01lmin\x02", r"\lmin{}")
    s = s.replace("$$", "")
    s = re.sub(r"\\(Lstruct|Lobj|Lreg|lmax|lmin)\{\}(?=[\s.,;:)\]])", r"\\\1{}", s)
    s = s.replace("on this page", "in this report").replace("this page", "this report").replace("This page", "This report")
    return s.strip()


def blocks(fragment):
    """Split a fragment into its p / li / ul blocks and convert each, keeping lists as itemize."""
    out = []
    pos = 0
    for m in re.finditer(r"<(p|ul|ol)(\s[^>]*)?>(.*?)</\1>", fragment, re.S):
        tag, attrs, body = m.group(1), m.group(2) or "", m.group(3)
        if tag == "p":
            out.append(inline(body))
        else:
            items = re.findall(r"<li[^>]*>(.*?)</li>", body, re.S)
            env = "itemize" if tag == "ul" else "enumerate"
            out.append("\\begin{" + env + "}\n" + "\n".join("  \\item " + inline(x) for x in items) + "\n\\end{" + env + "}")
    return out
