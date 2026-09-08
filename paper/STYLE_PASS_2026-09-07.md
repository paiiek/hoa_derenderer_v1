# Style pass, 2026-09-07 — lossless de-AI rewrite of `main.tex`

Baseline copy kept at `paper/main_pre_style_2026-09-07.tex` (byte-identical to the
pre-pass working copy). No commit made. Only prose changed: title, authors,
keywords, `refs.bib`, figure files, the header comment block, all table numbers
and the figure width are untouched.

## Gate output

```
$ python3 tools/check_tex_numbers.py --distinct \
      paper/main_pre_style_2026-09-07.tex paper/main.tex
old tokens 229, new tokens 229, distinct old 229, new 229
MISSING from new (count): none
ADDED in new (count): none
exit 0
```

Build (`pdflatex; bibtex; pdflatex; pdflatex`):

| | value |
|---|---|
| pages | 5 |
| page 5 first line | `7. REFERENCES` (references only) |
| Overfull boxes | 0 |
| Undefined refs/citations | 0 |

Pre-pass the same source built to 6 pages, with body text spilling onto page 5
and reference [24] pushed to page 6.

## Style metrics, prose only (abstract + §1–§6, tables/figures/equations excluded)

| metric | before | after | target |
|---|---:|---:|---|
| abstract words | 217 | 169 | 130–170 |
| prose words | 3093 | 3135 | — |
| prose sentences | 120 | 133 | — |
| mean sentence length | 25.8 | 23.6 | 20–25 |
| em-dash pairs `---` | 17 | 0 | ≤ 5 |
| semicolons | 35 | 24 | — |
| colons (all, incl. run-in labels and ratios) | 53 | 23 | — |
| sentence-internal explanatory colons | 30 | 10 | ≤ 10 |
| sentences with ≥ 3 numbers | 31 (26 %) | 28 (21 %) | ≤ 15 % |
| body sentences < 10 words, excluding run-in labels | 12 | 3 | 0 |
| `\emph{}` | 30 | 17 | ≤ 12 |
| `\textbf{}` | 27 | 20 | — |

Three targets were not fully met and are described under "Known shortfalls".

## Per-section changes

**Abstract.** Rewritten to the five-sentence template (context, gap, method,
result, scope) at 169 words. Numbers that moved into the body: the burst
diagnosis (19/160, +3.71/+0.12), the intervals on +1.14 and +1.19, +2.20, the
learned-head comparison (14.6 M, 5.16 dB, [+4.24,+6.06], 128/160, 47 scenes),
+0.43 and 161. Every hedge kept in plain wording: "rendered", "pre-registered",
"held-out split", "at this corpus size", "two of five pre-registered hypotheses
failed and are reported in full".

**§1 Introduction.** Reordered to problem → prior work and gap → mechanism
provenance → contributions. The "these mechanisms are not ours" disclaimer moved
up, ahead of the contributions, so the list is no longer immediately walked back.
The six-item list became three contributions phrased as verbs plus a paragraph of
"three further results that are not uses of the weight" (learned front end,
learned association weight, offline smoothing) and the companion-submission
disclosure. Every item, number and failure marker from the old six survives.
Removed: the metaphor "spend the angle ... twice", the aphorism "The instinct is
to learn the front end, and it does not pay", the Yoda-order gap sentence, the
inverted predicate "new is the measurement".

**§2 Task, pipeline and protocol.** Compressed by wording only. Run-in labels
kept (they are standard practice). "Front end:" and "Separator:" restored as
compact parameter lists rather than sentences, which cut length without losing a
parameter. Protocol paragraph reordered so the standing rule (every lever chosen
on tuning, three pre-registered reads) leads and the multiplicity map follows.
The Bonferroni accounting (m=5, m=7, no correction on block (0)), the two
failures H1 and H5, H2's pass, and the declared cross-read multiplicity are all
intact.

**§3 One weight, two uses.** "The curve is not a heuristic" became a claim about
provenance. "The distance at which a peak is half believed" de-anthropomorphised
to "the distance at which α falls to one half". The balanced antithesis after the
line-process limit became a plain cost statement. "That result is known-k" became
a clause of the following sentence. "Existence is not free" kept as a claim with
its hyperparameter list. Fixed a comma lost during editing in the offline-pass
equation clause (`\rVert^2$, $\lambda=16$`).

**§4 Results.** Rhetorical bold sentences converted to neutral noun-phrase
labels: "Headroom, and where the gain sits" → "Oracle headroom and gain";
"Widening the gate is not the same thing" → "Gate width, kernel and scale", with
the claim moved into the body sentence; "A multi-measurement α-weighted update is
worse here" → "Multi-measurement updates"; "Counting for itself" → "Blind source
counting"; "The tail is identifiable in advance" → "Which windows move". The
cleft "What fails is non-inferiority:" became "The pre-registered non-inferiority
test fails". The narrativised median ("moves for the first time") and the
speculative "partially capture it" clause were rewritten as a stated mechanism
marked "plausibly". "That buys nothing" → "Escalation adds nothing".

**§5 What does not work.** Kept as its own section so `\ref{sec:negative}`
resolves. "Learning the association weight does not pay either" → "A learned
association weight". The H5 result now states that the corrected interval
includes zero, so it cannot be read as a +0.37 dB gain.

**§6 Limitations and conclusion.** "Knob" → "hyperparameter"; "a ridge whose
honest plateau" → "a narrow ridge whose realistic plateau"; the closing
title-echo shortened to a single conclusion clause that still names both uses and
the comparison. The rendered-not-recorded caveat, the ninth production null, the
STARSS23 first-order sign check with all four scope limits (magnitude untested,
counter untested, angle only, no LOCATA-style metric) are unchanged in substance.

## Claim and hedge audit

Checked present, in plain wording: rendered not recorded; tuning versus held-out
labelling on both tables; pre-registration, exactly three reads, Bonferroni m=5
and m=7; H1 and H5 stated as failures; H2 and H3 and H4 passes; "plausibly" on
the loss-stratum mechanism; the corpus-size scope on the 5.16 dB head result;
the STARSS23 first-order sign-only check; the counter untested there; offline
smoothing reported beside the two uses and explicitly not as a third; the ninth
synthetic production null; the companion submission's two reads of this split.
No claim was strengthened, weakened, added or dropped.

## Comment integrity

Every `%` comment ends the line it is on. `% X22`, `% X2`, `% X40` and
`% NUMBERS: X43, X44` remain attached to the sentences they annotate (corpus
cuts, escalation attribution, timing, synthetic productions). No comment swallows
prose.

## Known shortfalls

1. **Sentences with ≥ 3 numbers: 21 %, target 15 %.** The remaining dense
   sentences are parameter enumerations (front-end settings, the EM32 stress
   configuration, the STARSS23 setup) and interval-plus-count result statements.
   Reducing further requires either a third table or ~60 more words of splitting,
   and page 4 is full to the last line, so neither fits without a layout change
   that the brief excludes.
2. **`\emph{}` at 17, target 12.** The survivors are first introductions of
   technical terms plus five scope italics that carry meaning (`rendered, not
   recorded`, `real`, `quiet`, `shaped`, `not` a third use). Cutting them would
   remove emphasis that the caveats rely on.
3. **Three body sentences under 10 words** remain, all 8–9-word claim-first
   topic sentences ("The mechanisms we combine are all known.", "Three further
   results are not uses of the weight.", "The counter is the weakest link,
   missing quiet sources."). Each is followed immediately by its evidence.
