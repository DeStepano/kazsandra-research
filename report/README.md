# Report

The report source is `main.tex` and its bibliography is in `lit.bib`. The final
PDF is `KazSAnDRA_report.pdf`. Recompile the source after any content edit.
Score comparisons are presented in the tables, so there is no generated figure
that can drift out of date.

The section structure follows the course template (Introduction, Team, Related Work, Model Description, Dataset, Experiments, Results, Conclusion), with additional Error Analysis and Limitations sections. Compile with **pdfLaTeX and BibTeX**. From the `report/` directory:

```bash
pdflatex main
bibtex main
pdflatex main
pdflatex main
pdflatex main
cp main.pdf KazSAnDRA_report.pdf
```

In Overleaf, set Menu → Compiler → pdfLaTeX and use the same sequence. If citations appear as `[?]`, the BibTeX pass was skipped.

The generated PDF is committed at `report/KazSAnDRA_report.pdf` and was compiled from this exact source with pdfLaTeX and BibTeX; the T2A/inputenc lines remain in the source. The current build has 27 pages, 30 resolved bibliography entries, no undefined references, and no overfull boxes.
