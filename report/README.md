# Report

The report source is `main.tex` and its bibliography is in `lit.bib`. Compile
the current source with pdfLaTeX; the PDF is submitted separately. Score
comparisons are presented in the tables, so there is no generated figure that
can drift out of date.

The section structure follows the course template (Introduction, Team, Related Work, Model Description, Dataset, Experiments, Results, Conclusion), with additional Error Analysis and Limitations sections. Compile with **pdfLaTeX and BibTeX**. From the `report/` directory:

```bash
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

In Overleaf, set Menu → Compiler → pdfLaTeX and use the same four-pass sequence. If citations appear as `[?]`, the BibTeX pass was skipped.

The generated PDF is submitted separately and is not committed to the repository. If the instructor supplies an exact Overleaf project, port the source into that project and keep the section order.
