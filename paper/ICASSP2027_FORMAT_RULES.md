# ICASSP 2027 format rules — applies to ALL three submissions (vid2spatial, hoa_derender v1, hoa_derender v2)
Source: https://cmsworkshops.com/ICASSP2027/papers/paper_kit.php + ICASSP2027_Paper_Templates.zip (verified 2026-09-09).
Any branch/repo/worktree that builds one of these papers MUST keep these invariants.

## Hard rules (violations = automatic reject/withdrawal)
- Deadline 2026-09-16 23:59:59 UTC-12. No extension.
- Max 5 pages. Pages 1–4: technical content/figures/refs. Page 5: ONLY references, funding acknowledgements, Compliance-with-Ethical-Standards statement. No body text, figures or tables on page 5.
- Template: the 2027 kit's spconf.sty + IEEEbib.bst (identical bytes to the copies in each paper dir as of 2026-09-09; do not swap for IEEEtran). Do NOT use ICASSP 2025 templates.
- ORCID: every author needs one; entered ONLY in the CMS submission form (author-confirmed ORCID: https://orcid.org/0009-0005-5698-0751). NOT printed in the PDF (decision 2026-09-09).
- Author names on the PDF must match the CMS form exactly (name + order). Not blind: real name/affiliation on the PDF.
- Title: bold, ALL CAPS (spconf uppercases automatically), no LaTeX math in the title, Unicode-representable.
- Fonts: Times (spconf default). Minimum 9 pt everywhere incl. captions/tables (\small = 9 pt is the floor; \footnotesize/\scriptsize are below it).
- PDF: all fonts embedded+subsetted, Type 1 preferred, NO Type 3 (matplotlib: pdf.fonttype=42, or outline with `gs -dNoOutputFonts`), no security, Letter or A4, ≤5 MB, no page numbers (spconf sets \pagestyle{empty}), filename `Paik.pdf`.
- Abstract 100–150 words, identical to the CMS abstract field; ≤5 keywords.
- A "relation to prior work" discussion must be present in the body.
- Max 9 submissions per author.

## Author block (canonical, copy verbatim)
\name{Seungryeol Paik$^{1,2}$\thanks{This work was supported by the InnoCORE program of the Ministry of Science and ICT (AI Meta-Scientist, N10260110).}}
\address{$^1$KAIST InnoCORE AI Meta-Scientist, Korea Advanced Institute of Science and Technology (KAIST)\\
$^2$Department of Intelligence and Information, Seoul National University (SNU)}

## Build + compliance check (authoritative engine = real pdflatex, TeX Live at ~/texlive/2025)
export PATH=$HOME/texlive/2025/bin/x86_64-linux:$PATH
pdflatex main; bibtex main; pdflatex main; pdflatex main
pdfinfo main.pdf   # Pages ≤ 5, Letter
pdffonts main.pdf  # every row: emb=yes, sub=yes, no "Type 3"
Then confirm page 5 begins with REFERENCES (pdftotext). Tectonic/XeTeX builds substitute Latin Modern and are NOT authoritative for page count.

## Status 2026-09-09
| paper | pages | refs start | Type 3 | ≥9 pt | overfull |
|---|---|---|---|---|---|
| vid2spatial (mmhoa-vid2spatial worktree) | 5 | p5 | none | tables still use \scriptsize (fixing → 6 pp) | 0 |
| hoa_derender v1 (~/mmhoa/hoa_derender) | 5 | p5 | fixed (fig_window_delta_1p outlined; script patched) | 3× \scriptsize remain (fixing → 6 pp) | 0 |
| hoa_derender v2 (mmhoa-hoa-derender-v2 worktree) | 5 | p5 | none | enforced (\small) | 0 |
