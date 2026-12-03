# Report draft

This directory holds the LaTeX draft of the KazSAnDRA report. The official
Overleaf template for the course is not yet available, so `main.tex` uses a
clean generic article layout. Once the template is available, replace only the
preamble and keep the section structure and content.

Build:

```bash
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

The draft is intentionally written in English; the course template can be
switched to Russian later without changing the technical content.
