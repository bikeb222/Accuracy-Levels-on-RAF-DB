# How to read the RAF-DB results

[Project overview](../README.md) · [Report](Report.pdf) · [Figures](Figures.pdf)

## Which face reaches the classifier?

The training split contains 11,045 images. A stratified holdout of 1,226 images came from the official training set. The official test set contains 3,068 photographs. The experiment used one annotated target per photograph. See [Tables A1–A3](Report.pdf#page=19).

| Input | How the system obtains the input | What happens if detection fails |
| --- | --- | --- |
| Whole photograph | The classifier receives the original image. | The classifier returns a label without a box. |
| Matched crop | During preparation, select the box with the greatest overlap with the annotated target, subject to IoU ≥ 0.40. | Use the annotated target box. |
| One-step detector | A single model predicts a box and an expression. Keep the highest scoring detection above the cutoff. | Both outcomes count as misses. |
| Automatic two-stage system | A WIDER FACE detector proposes boxes. Rank them by confidence, area or their product before classification. | Classify the full photograph. A correct label can still earn label credit. |

The **0.40** threshold applies during matched-crop preparation. The **0.50** threshold measures localization on original photographs using the selected box before extending the crop margin. [Figure 2](Figures.pdf#page=2) shows where the rules enter the pipeline.

## How much does each error cost?

Label accuracy divides the number of correct expression labels by all 3,068 test images. Joint accuracy uses the same denominator and also requires the selected box to reach IoU 0.50. Unweighted average recall (UAR) gives each of the seven classes equal weight.

For the selected CLIP student the transition from prepared crops to automatic inputs was **2,825 − 26 + 13 = 2,812** correct labels. The localization check then yielded **2,812 − 93 − 8 = 2,711** joint hits. The second calculation keeps every prediction fixed. See [Table 7](Report.pdf#page=11) and [Figure 3](Figures.pdf#page=3).

## Can a student replace three teachers?

On matched crops, eight of the nine student runs improved on their paired controls. The exception was ConvNeXt-T at seed 1, with four fewer correct labels. [Table A9](Report.pdf#page=26) lists all pairs.

| Automatic system | Joint hits on validation | Joint hits on test | One face | Three faces |
| --- | ---: | ---: | ---: | ---: |
| Three Gray20 CLIP teachers | 1,070 / 1,226 | 2,694 / 3,068 | 72 ms | 155 ms |
| One distilled CLIP student | 1,066 / 1,226 | 2,711 / 3,068 | 33 ms | 65 ms |

The student had four fewer joint hits on validation and 17 more on test. The test difference was **+0.55 percentage points**. Its 95% paired interval ran from **−0.07 to +1.17 points** and included zero. The systems used different box-selection rules, so the automatic comparison cannot isolate the effect of distillation. See [Table 8](Report.pdf#page=13) and [Table B3](Report.pdf#page=31).

The frame times are means over 30 repetitions per fixed input on a GTX 1660 SUPER. The three-face input was a mosaic. A single undistilled CLIP model took 66 ms on that mosaic, which suggests that running fewer models accounted for much of the speed gain. The two inputs differ in content and face count. These timings do not estimate throughput on a representative video stream. See [Table 9](Report.pdf#page=14) and [Table A12](Report.pdf#page=29).

## How far do the findings generalize?

The archive includes early test-only size comparisons. The test set also informed error analysis, so the study is retrospective. Paired intervals describe image sampling with the fitted systems held fixed. They do not include retraining or selection uncertainty. Several images may share people or source events. A confirmatory study would set the selection rules in advance and evaluate on independent photographs grouped by source.
