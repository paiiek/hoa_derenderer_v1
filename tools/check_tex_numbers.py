#!/usr/bin/env python3
"""Number-invariance check between two LaTeX sources (comments stripped).

Usage: check_tex_numbers.py OLD.tex NEW.tex [--allow-drop N ...]
Extracts every numeric token (with sign, decimals, intervals, percentages) from the
non-comment text of both files and compares the multisets. Exit 1 if any number of
OLD is missing from NEW (unless listed in --allow-drop) or NEW has numbers absent
from OLD (unless --allow-add lists them). Figure widths / layout lengths (pt, em,
linewidth fractions inside \\includegraphics, \\setlength, \\vspace, \\resizebox,
tabcolsep) are ignored.
"""
import re, sys, argparse
from collections import Counter

LAYOUT = re.compile(r"\\(includegraphics|setlength|vspace|hspace|resizebox|emergencystretch|"
                    r"tabcolsep|itemsep|topsep|parsep|leftmargin)[^\n]*")
NUM = re.compile(r"[+\-\u2212]?\d+(?:[.,]\d+)?")

def strip(tex: str) -> str:
    out = []
    for line in tex.splitlines():
        # drop % comments (keep \%)
        s = re.sub(r"(?<!\\)%.*", "", line)
        s = LAYOUT.sub(" ", s)
        s = re.sub(r"\\(cite|ref|label|eqref|bibliography|bibliographystyle|usepackage|documentclass)\{[^}]*\}", " ", s)
        s = re.sub(r"\\(sisetup|thanks)\{[^}]*\}", " ", s)
        s = re.sub(r"\$\^\{?\d\}?\$|\^\{?\d\}?", " ", s)  # affiliation superscripts
        out.append(s)
    return "\n".join(out)

def nums(tex: str) -> Counter:
    t = strip(tex)
    toks = [n.replace("\u2212", "-").replace(",", ".") for n in NUM.findall(t)]
    # normalise: drop leading '+' and strip sign for matching magnitude+sign separately
    return Counter(toks)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old"); ap.add_argument("new")
    ap.add_argument("--allow-drop", nargs="*", default=[])
    ap.add_argument("--allow-add", nargs="*", default=[])
    ap.add_argument("--distinct", action="store_true",
                    help="compare the SET of distinct numbers (a number may repeat more or fewer times)")
    a = ap.parse_args()
    o, n = nums(open(a.old).read()), nums(open(a.new).read())
    def key(x): return x.lstrip("+")
    ok, nk = Counter(key(k) for k in o.elements()), Counter(key(k) for k in n.elements())
    if a.distinct:
        ok, nk = Counter(set(ok)), Counter(set(nk))
    missing = {k: v for k, v in (ok - nk).items() if k not in a.allow_drop}
    added = {k: v for k, v in (nk - ok).items() if k not in a.allow_add}
    print(f"old tokens {sum(ok.values())}, new tokens {sum(nk.values())}, distinct old {len(ok)}, new {len(nk)}")
    print("MISSING from new (count):", missing or "none")
    print("ADDED in new (count):", added or "none")
    sys.exit(1 if (missing or added) else 0)

if __name__ == "__main__":
    main()
