# Report

The report source is `main.tex`; its bibliography is in `lit.bib`, its score-comparison figure is in `figures/phase1_scores.pdf`, and the generated PDF is `KazSAnDRA_report.pdf`.

The section structure follows the course template (Introduction, Team, Related Work, Model Description, Dataset, Experiments, Results, Conclusion). The typography is a clean editorial layout on top of that structure. Compile with **XeLaTeX** (for example, `latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex`). In Overleaf, set Menu → Compiler → XeLaTeX.

The repository snapshot PDF is not automatically overwritten by the CI workflow. The current source is compiled in GitHub Actions, and the resulting PDF is published as the `KazSAnDRA-report-pdf` workflow artifact on the reviewer-fixes branch. Download that artifact for the updated submission copy. If the instructor supplies an exact Overleaf project, port the source into that project and keep the section order.
