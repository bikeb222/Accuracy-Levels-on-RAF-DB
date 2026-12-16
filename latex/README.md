# RAF-DB course report

Guowei Zhao · Professor Erik K. Grimmelmann

Compile the entry points below with Tectonic from this directory. The prebuilt tables and vector figures are included. No dataset or model checkpoints are required.

| Entry point | Output |
| --- | --- |
| `report.tex` | The original signed report with all 20 figures and 30 tables |
| `report-separate.tex` | Report and tables with numbered captions and a figure index |
| `figures.tex` | Companion volume with one figure per page |

```sh
tectonic report.tex
tectonic report-separate.tex
tectonic figures.tex
```

The two report entry points share the bibliography, table sources and layout. The separate copy retains the same prose, equations, citations and captions. It combines two short appendix sections with the preceding pages. In the companion volume, the cross-references to Equation (1), Table B4 and Figure B1 are written out for independent reading.
