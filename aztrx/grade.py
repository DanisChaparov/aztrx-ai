"""Pull the final answer out of a school-style write-up and check it against the expected values.

Used by the benchmark and by the solver's own self-check. Numbers are read the way a Russian or
Kazakh textbook writes them: decimal comma, `2,7·10⁵`, `\\frac{32}{3}`, `672 000`.
"""

import re

ANSWER_HEADS = ("ответ", "жауабы", "жауап")
TASK_HEADS = {
    "given": ("дано", "берілгені", "берілген"),
    "find": ("найти", "табу керек", "табу"),
    "solution": ("решение", "шешуі", "шешу"),
}

_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
# unit prefixes that may legitimately rescale a value (кДж, мкКл, кПа, мА, см, мм ...)
_PREFIX_SCALES = (1e3, 1e-3, 1e6, 1e-6, 1e2, 1e-2)


def answer_section(text: str) -> str | None:
    """Text after the last 'Ответ' heading, or None if there is none."""
    low = text.lower()
    pos = -1
    for head in ANSWER_HEADS:
        for m in re.finditer(head, low):
            pos = max(pos, m.end())
    return text[pos:] if pos >= 0 else None


def has_format(text: str, kind: str) -> bool:
    """Does the write-up use the layout a teacher expects for this kind of problem?"""
    low = text.lower()
    if answer_section(text) is None:
        return False
    if kind != "task":
        return True
    return all(any(h in low for h in heads) for heads in TASK_HEADS.values())


def _normalise(s: str) -> str:
    s = re.sub("(?<=[A-Za-zА-Яа-яЁё])[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", "", s)   # м/с², см³: unit powers, not numbers
    s = re.sub("[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m: "^(" + m.group(0).translate(_SUP) + ")", s)
    s = s.replace("−", "-").replace("–", "-").replace("\u00a0", " ").replace("\u202f", " ")
    s = re.sub(r"\\(?:dfrac|tfrac|frac)\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\(?:text|mathrm|operatorname)\{([^{}]*)\}", r" \1 ", s)
    s = re.sub(r"(?<=[A-Za-zА-Яа-яЁё])\s*\^\s*\{?-?\d+\}?", "", s)  # м/с^2 in LaTeX
    s = s.replace("\\cdot", "·").replace("\\times", "·").replace("×", "·").replace("*", "·")
    s = re.sub(r"\\[,;:! ]", " ", s)                      # LaTeX spaces: 250\,000
    s = s.replace("{", "").replace("}", "").replace("$", " ").replace("\\", " ")
    s = re.sub(r"(?<=\d) (?=\d{3}(?!\d))", "", s)          # 672 000 -> 672000
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)                   # 2,7 -> 2.7
    return s


_NUM = r"-?\d+(?:\.\d+)?"
_TOKEN = re.compile(
    rf"(?P<a>{_NUM})\s*/\s*(?P<b>\d+(?:\.\d+)?)(?![\d.])"                   # 32/3
    rf"|\((?P<fa>{_NUM})\)/\((?P<fb>{_NUM})\)"                                # (32)/(3)
    rf"|(?P<m>{_NUM})\s*·\s*10\s*\^\s*\(?(?P<e>-?\s*\d+)\)?"                  # 2.7·10^5
    rf"|(?P<em>{_NUM})[eE](?P<ee>[-+]?\d+)"                                   # 2.7e5
    rf"|10\s*\^\s*\(?(?P<pe>-?\d+)\)?"                                        # 10^5
    rf"|(?P<n>{_NUM})"
)


def numbers(text: str) -> list[tuple[float, bool]]:
    """All numbers in the text as (value, followed_by_unit)."""
    s = _normalise(text)
    out = []
    for m in _TOKEN.finditer(s):
        g = m.groupdict()
        try:
            if g["a"] is not None:
                v = float(g["a"]) / float(g["b"])
            elif g["fa"] is not None:
                v = float(g["fa"]) / float(g["fb"])
            elif g["m"] is not None:
                v = float(g["m"]) * 10 ** int(g["e"].replace(" ", ""))
            elif g["em"] is not None:
                v = float(g["em"]) * 10 ** int(g["ee"])
            elif g["pe"] is not None:
                v = 10.0 ** int(g["pe"])
            else:
                v = float(g["n"])
        except (ZeroDivisionError, OverflowError, ValueError):
            continue
        unit = bool(re.match(r"\s*[A-Za-zА-Яа-яЁё°%]", s[m.end():]))
        out.append((v, unit))
    return out


def _close(x: float, y: float, tol: float) -> bool:
    if y == 0:
        return abs(x) <= 1e-9
    return abs(x - y) <= max(tol, 1e-9) * abs(y)


def _match_values(found, expected, tol) -> bool:
    for e in expected:
        ok = False
        for v, unit in found:
            if _close(v, e, tol):
                ok = True
            elif unit and tol > 0 and any(_close(v * k, e, tol) for k in _PREFIX_SCALES):
                ok = True
            if ok:
                break
        if not ok:
            return False
    return True


def check(text: str, answer: list, tol: float = 0.01, alts=(), forbid=()) -> bool:
    """True if every expected value appears in the final answer and no forbidden value does."""
    sec = answer_section(text)
    if sec is None:
        sec = text[-400:]
    sec = sec[:600]
    if answer and all(isinstance(a, str) for a in answer):
        return all(a.lower() in sec.lower() for a in answer)
    found = numbers(sec)
    # a forbidden value (an extraneous root) only counts if it is part of the stated answer itself,
    # not a remark such as "x = -3 is extraneous" further down
    first = next((ln for ln in sec.splitlines() if ln.strip(" :*#")), "")
    if forbid and any(_close(v, f, 1e-6) for v, _ in numbers(first) for f in forbid):
        return False
    return any(_match_values(found, exp, tol) for exp in [answer, *alts])
