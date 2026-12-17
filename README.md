# Accuracy levels on RAF-DB

**Facial expression recognition when the system must locate the target face**

Guowei Zhao · Course report for Professor Erik K. Grimmelmann

[Training code](scripts/README.md) · [Training histories and results](results/README.md) · [Run register](results/runs.csv) · [Evaluation scores](results/evaluations.csv)

Run `python scripts/verify_results.py` to check the published metrics with Python alone.

[Full report](docs/Report.pdf) · [Report and tables](docs/Report-and-Tables.pdf) · [Figures](docs/Figures.pdf) · [Evaluation guide](docs/Evaluation.md) · [LaTeX source](latex/README.md) · [中文说明](README.zh-CN.md)

Two people in a photograph may both be smiling. A system can predict the right label while selecting the wrong face. How often does checking the selected face change which system wins?

Across **104 comparisons** on **3,068 RAF-DB test photographs**, the ordering reversed in **43** when a hit also required the selected box to overlap the annotated face. The comparison pairs used eight one-step detectors and thirteen two-stage systems. They share models and images.

## Where the ranking changes

| System on original photographs | Correct labels | Correct labels with a qualifying box | Labels lost to localization |
| --- | ---: | ---: | ---: |
| One-step YOLOv8n, full initialization | 2,613 (85.17%) | 2,608 (85.01%) | 5 |
| WIDER FACE detector with YOLO11s | 2,658 (86.64%) | 2,569 (83.74%) | 89 |
| WIDER FACE detector with distilled CLIP | 2,812 (91.66%) | 2,711 (88.36%) | 101 |

YOLO11s had **45 more correct labels** than one-step YOLOv8n. The overlap check cost it 84 additional predictions relative to YOLOv8n, leaving **39 fewer joint hits**. Distilled CLIP retained the lead on both measures. See [Table 7 and Figure 3](docs/Report.pdf#page=11).

## Three scores for one CLIP student

| Evaluation | What the system receives or must do | Test accuracy |
| --- | --- | ---: |
| Matched crop | Classify a crop prepared with the target annotation | 2,825 / 3,068 (92.08%) |
| Automatic label | Select the input automatically and predict the expression | 2,812 / 3,068 (91.66%) |
| Automatic joint hit | Also locate the designated face at IoU ≥ 0.50 | 2,711 / 3,068 (88.36%) |

The first change altered the model input. The second change applied a stricter scoring rule to the same automatic predictions. The [evaluation guide](docs/Evaluation.md) traces both changes and the teacher comparison.

## Reading the report

- [Study design, pages 1–3](docs/Report.pdf#page=1) describes the split, the two scores and the role of target annotations.
- [Seven experiments, pages 4–10](docs/Report.pdf#page=4) cover input size, detection, crop selection, training recipes, transfer learning, rare classes and distillation.
- [Results and limitations, pages 11–15](docs/Report.pdf#page=11) cover ranking changes, paired differences and timing.
- [Appendices A–C](docs/Report.pdf#page=19) document 77 training records and 397 evaluations. The [figure volume](docs/Figures.pdf) provides all 20 figures at one per page.

## Scope and data access

This retrospective study measures agreement with annotated expressions. Earlier test sweeps and error inspection informed later experiments. The observed rankings require confirmation on independent photographs.

This repository contains training and evaluation code, experiment configurations, aggregate results, epoch histories and the report with its LaTeX sources. It excludes face photographs, datasets, checkpoints, per-image predictions and the classroom demonstration. Access to RAF-DB and WIDER FACE remains subject to each provider’s terms.

[Build the PDFs from the included sources](latex/README.md). The tables and vector figures are ready for typesetting. Rebuilding the documents does not run model training or inference.
