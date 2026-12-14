# Before submitting the capstone paper

Files:
- `paper.md` is the long version.
- `latex/main.tex` → `latex/main.pdf` is the NeurIPS-format version. Its main text runs to page 6, under the 9-page limit; references and appendices follow.
- `slides/` holds the 15-minute talk: `capstone_talk.pptx`, plus `script.md`, which is also the deck's speaker notes. To rebuild the deck, run `python capstone/slides/build_slides.py`.

## Format
- [x] Ported to the NeurIPS template. The 2026 style file was not yet published, so `neurips_2025.sty` is used with the `[preprint]` option.
- [ ] Swap in the 2026 style file when it is released, and recompile with `tectonic latex/main.tex`.
- [ ] **Anonymity.** The author block now names Preethi Shyamsundar, Northeastern University. For a double-blind submission:
  - switch `\usepackage[preprint]{neurips_2025}` to `\usepackage{neurips_2025}`, which hides the authors;
  - remove the name from `paper.md` too;
  - keep the repository link out.
- [ ] Fill in the NeurIPS paper checklist: claims, limitations, reproducibility, compute and licences.

## References
- [x] All 24 entries were checked against their sources, and the corrections are applied:
  - [22] is C-Pack, SIGIR 2024;
  - [16] has the title "Plans Fade Fast";
  - [14] is qualified;
  - [17] is cited as v1;
  - [8] has its ICLR title fixed;
  - [21] (vLLM) is cited;
  - [24] gives ICLR 2025;
  - the Efron reference was removed.
- [ ] Before submission, re-check the 2026 arXiv entries for published venues.

## Numbers
- [x] Every number in `paper.md` (325 distinct) and `latex/main.tex` (229 distinct) was matched by script against the raw reports and logs. Two remain, both with sources: 13,400 is the measured 13,377 rounded, and 63.55 comes from the bge model card.
- [x] E11 and E12 tables match the raw reports. E13 and E14 match `~/jlens-local/`.
- [x] Corrections made in the final pass:
  - E12 logit lens: it first reaches 0.92 at layer 34. The earlier text said it "trails by 2–4 layers".
  - E12: the early 0.69 values are now explained as label shares.
  - E12 z-scores: their scope is stated as the 200 hand-written rules with the answer-position lens.
  - Abstract survival range: changed from 9–12 to 8–12 points, since the real-object fact contrast is +0.085.
  - The generation-cap claim is now measured: 11% of candidates hit the cap. Qwen averages 1.65 tokens per word, not 1.26.
- [x] Figure 1b, Figure 5 and Appendix C are computed from the saved E11 files (`analysis/`).
