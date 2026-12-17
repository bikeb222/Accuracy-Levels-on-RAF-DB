# Facial expression recognition on RAF-DB

**Requiring the system to locate the correct face reversed the ranking in 43 of 104 comparisons.** On 3,068 test photographs, a distilled CLIP ViT-B/16 student achieved the highest recorded joint accuracy, **88.36%**. It classified 2,812 expressions correctly (91.66%). In 2,711 of those cases, the predicted box also met the localization threshold of 0.50 intersection over union (IoU) with the target box.

| System on original photos | Correct labels | Lost to localization | Joint hits |
| --- | ---: | ---: | ---: |
| One-step YOLOv8n | 2,613 (85.17%) | 5 | 2,608 (85.01%) |
| YOLOv8n + YOLO11s classifier | 2,658 (86.64%) | 89 | 2,569 (83.74%) |
| YOLOv8n + three CLIP teachers | 2,800 (91.26%) | 106 | 2,694 (87.81%) |
| YOLOv8n + distilled CLIP | 2,812 (91.66%) | 101 | 2,711 (88.36%) |

The YOLO11s pipeline predicted **45 more labels correctly** than one-step YOLOv8n. The localization check ruled out 89 correct labels for YOLO11s and five for YOLOv8n. Those 84 additional losses turned the lead into a **39-hit deficit**. Of the 84, 77 came from images with multiple face candidates. [Paired counts](results/T11.csv) · [Breakdown by candidate count](latex/tables/candidates.tex)

- **Crop classification.** The selected CLIP student scored **92.08%** on crops prepared with annotations. The highest observed crop score, **92.50%**, came from a three-model ensemble whose training recipe failed the validation rule.
- **Distillation.** Students improved on their matched controls in **8 of 9** test runs. On a fixed three-face mosaic, one CLIP student reduced mean frame time from **155 to 65 ms**. Its joint advantage over the teachers was +0.55 percentage points (95% paired interval −0.07 to +1.17). The interval includes zero.
- **Scope.** These are retrospective results. Early input-size experiments and error analysis reused the test set. The comparisons share models and photographs.

Guowei Zhao · Course report for Professor Erik K. Grimmelmann · [中文说明](README.zh-CN.md)

[Full report](docs/Report.pdf) · [Text and tables](docs/Report-and-Tables.pdf) · [Figure volume](docs/Figures.pdf) · [Run register](results/runs.csv) · [All evaluations](results/evaluations.csv) · [Verify results](#verify-the-results)

[Repository guide](#repository-guide) · [Code and setup](scripts/README.md) · [Data and scoring](#data-and-scoring) · [Seven experiments](#seven-experiments) · [Localization and timing](#localization-and-timing)

## Experiment index

The [77 training records](results/README.md) cover **7,460 logged epochs**. They include 65 primary runs, seven face detectors, four exploratory records and one excluded run. The [397 evaluations](results/evaluations.csv) comprise 190 validation and 207 test records, each with seven [class-level rows](results/classes.csv). Reusing a checkpoint at a different resolution or in an ensemble adds an evaluation without adding a training run.

| Experiment | Run logs | Epochs | Results |
| --- | ---: | ---: | --- |
| [D1 Whole photographs and early crops](#d1-whole-photographs-and-early-crops) | [4](results/logs/D1/) | 484 | [T04](results/T04.csv) |
| [D2 One-step expression detection](#d2-one-step-expression-detection) | [9](results/logs/D2/) | 1,035 | [T05](results/T05.csv) |
| [D3 WIDER FACE detection and crop selection](#d3-wider-face-detection-and-crop-selection) | [19](results/logs/D3/) | 3,188 | [T06](results/T06.csv) |
| [D4 Training recipes and model size](#d4-training-recipes-and-model-size) | [24](results/logs/D4/) | 1,797 | [T07](results/T07.csv) |
| [D5 CLIP transfer and averaging](#d5-clip-transfer-and-averaging) | [3](results/logs/D5/) | 86 | [T10](results/T10.csv) |
| [D6 Fear and disgust](#d6-fear-and-disgust) | [9](results/logs/D6/) | 293 | [T08](results/T08.csv) |
| [D7 Distillation and ensemble selection](#d7-distillation-and-ensemble-selection) | [9](results/logs/D7/) | 577 | [T09](results/T09.csv) |

<details>
<summary>Compare 13 representative approaches by parameter count, validation accuracy and test performance</summary>

| Group | System | Input | Parameters (M) | Validation | Test | Test UAR |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| D1 | YOLOv8n-cls 640 | Whole image | 1.45 | — | 86.99% | 79.18% |
| D2 | YOLOv8n full init. | One-step | 3.01 | 84.09% | 85.17% | 75.42% |
| D3 | YOLO11s-cls s0 | Matched crop | 5.45 | 84.91% | 86.02% | 77.22% |
| D4 | MobileNetV3-L enhanced s0 | Matched crop | 4.21 | 84.34% | 84.88% | 74.06% |
| D4 | ConvNeXt-B 22k s0 | Matched crop | 87.57 | 88.01% | 89.21% | 82.53% |
| D5 | CLIP s2 | Matched crop | 86.20 | 89.15% | 90.87% | 83.43% |
| D5 | Plain CLIP ×3 | Matched crop | 258.59 | 90.21% | 91.92% | 84.48% |
| D6 | Gray20 CLIP ×3 | Matched crop | 258.59 | 90.62% | 91.75% | 84.81% |
| D6 | Prior-adjusted CLIP ×3 | Matched crop | 258.59 | 90.05% | 91.20% | 86.05% |
| D7 | MobileNetV3-L KD s2 | Matched crop | 4.21 | 84.83% | 86.18% | 74.91% |
| D7 | ConvNeXt-T KD s2 | Matched crop | 27.83 | 88.17% | 90.25% | 82.41% |
| D7 | CLIP KD s0 | Matched crop | 86.20 | 90.54% | 92.08% | 84.96% |
| D7 | Greedy ensemble ×4 | Matched crop | 286.41 | 91.52% | 91.95% | 84.93% |

The input conditions differ across rows. Matched rows count classifier parameters only. The suffix s identifies the seed. KD means knowledge distillation. The exploratory whole-image sweep has no corresponding validation result. [Source table](results/T10.csv)

</details>

## Repository guide

| Location | What to open |
| --- | --- |
| [`scripts/common/`](scripts/common/) | [Label order and paths](scripts/common/rafdb_protocol.py), [split generation](scripts/common/build_and_verify_rafdb_split.py) and [class checks](scripts/common/check_class_order.py). |
| [`scripts/RAF-DB/`](scripts/RAF-DB/) | Data preparation, expression models, training, ensembles and analysis. The [Colab directory](scripts/RAF-DB/cnn_baselines/colab/) includes the later training rounds. |
| [`scripts/WiderFace/`](scripts/WiderFace/) | Convert WIDER FACE annotations, train or resume the face detector and benchmark detection. |
| [`configs/`](configs/) | [Shared paths](configs/paths.yaml), [RAF-DB settings](configs/RAF-DB/) and [WIDER FACE settings](configs/WiderFace/). Exact run settings are beside each history. |
| [`results/`](results/README.md) | Per-run configurations and histories, aggregate CSVs, paired comparisons and the display rows for Appendix A. |
| [`benchmark_results/RAF-DB/`](benchmark_results/RAF-DB/) | Experiment-specific Markdown tables, [ONNX checks](benchmark_results/RAF-DB/deploy/onnx_classifiers.md) and the [legacy comparison](benchmark_results/RAF-DB/legacy_scheme_comparison/). |
| [`docs/`](docs/) and [`latex/`](latex/README.md) | Report PDFs, [evaluation guide](docs/Evaluation.md), manuscript, bibliography, table sources and individual vector figures. |
| [`requirements.txt`](requirements.txt) | Dependencies for training and inference. The [setup guide](scripts/README.md) explains the two Ultralytics environments. |

**Trace one result.** Search for `clipb16_kd_s0` in [runs.csv](results/runs.csv). Open its [configuration](results/logs/D7/clipb16_kd_s0/config.json) and [epoch history](results/logs/D7/clipb16_kd_s0/history.csv). In [evaluations.csv](results/evaluations.csv), filter `model` to the same name and `split` to `test`. Compare `matched` with `automatic`. Join [classes.csv](results/classes.csv) on `split`, `protocol` and `model` to see the seven confusion-matrix rows for each result.

## Data and scoring

RAF-DB supplies the target face and expression. WIDER FACE supplies detection boxes for the shared two-stage detector. We held out roughly 10% of each class in the official RAF-DB training set using seed 42. This left 11,045 training and 1,226 validation images. The 3,068 official test images bring the total to 15,339. [Split counts](results/T01.csv) · [Scoring protocols](results/T02.csv)

| Split | Surprise | Fear | Disgust | Happiness | Sadness | Anger | Neutral | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 1,161 | 253 | 645 | 4,295 | 1,784 | 635 | 2,272 | 11,045 |
| Validation | 129 | 28 | 72 | 477 | 198 | 70 | 252 | 1,226 |
| Test | 329 | 74 | 160 | 1,185 | 478 | 162 | 680 | 3,068 |

- **Label accuracy** counts photographs with the correct expression. **Joint accuracy** also requires the selected face box to reach IoU ≥ 0.50 against the target before adding any crop margin. Both test scores divide by 3,068, including misses.
- **Unweighted average recall (UAR)** gives each expression equal weight. One additional correct fear prediction changes UAR about 16 times as much as one additional correct happiness prediction. Differences marked **pp** are percentage points.
- **Matched crops** use the target annotation during preparation. **Automatic selection** uses detector outputs alone to choose a face. If no box qualifies, the two-stage system classifies the whole photograph. It can still earn label credit. A one-step miss receives neither credit.

## Seven experiments

### D1 Whole photographs and early crops

**How much does input size matter with the weights held fixed?** A YOLOv8n classifier trained at 640 pixels correctly labeled 723 test photos at 224 pixels and 2,669 at 640 pixels. The sweep measures a change in inference size with one trained model.

| Input (px) | 224 | 256 | 320 | 384 | 448 | 512 | 640 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accuracy | 23.57% | 29.76% | 51.53% | 71.77% | 79.60% | 84.65% | 86.99% |
| UAR | 25.89% | 32.17% | 49.18% | 63.53% | 71.11% | 76.63% | 79.18% |

The early classifier trained on annotated crops reached 84.52% when we requested 160-pixel inputs at inference. Six crop requests produced just two distinct prediction files. Without flips, continuing EfficientFace training raised accuracy from 67.01% to 68.94% while UAR fell from 61.45% to 58.93%. Averaging the continued model’s logits over both orientations gave 71.45% accuracy. All 17 early tests were exploratory.

[Whole-image training](scripts/RAF-DB/yolov8n_cls_original_l4/) · [EfficientFace](scripts/RAF-DB/EfficientFace/) · [17 requests](results/T04.csv)

### D2 One-step expression detection

**Does a finer detection grid help?** One-step YOLOv8n predicts a face box and an expression together. We paired three standard YOLOv8n runs with three runs that added a stride-four P2 level. Each pair shared 162 initial backbone tensors. Computation rose from 8.09 to 14.98 GFLOPs. Validation accuracy fell in all three pairs (mean −1.41 pp). Test changes averaged +0.23 pp with a sample standard deviation of 0.79 pp.

The strongest one-step result used the standard grid and all compatible pretrained weights. It achieved **85.17% label accuracy** and **85.01% joint accuracy**. Eight scored runs include the six paired runs, this full initialization and an earlier run with corrected class names. A ninth run used oversized target boxes and remains in the logs only.

<details>
<summary>Compare all eight scored detectors on the test set</summary>

| Initialization | Strides | Seed | Misses | Label accuracy | Joint accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| Backbone | 8/16/32 | 0 | 4 | 83.60% | 83.31% |
| Backbone | 8/16/32 | 1 | 7 | 84.62% | 84.42% |
| Backbone | 8/16/32 | 2 | 6 | 84.45% | 84.26% |
| Backbone | 4/8/16/32 | 0 | 10 | 84.35% | 84.16% |
| Backbone | 4/8/16/32 | 1 | 6 | 83.93% | 83.67% |
| Backbone | 4/8/16/32 | 2 | 4 | 85.07% | 84.88% |
| All compatible weights | 8/16/32 | 0 | 3 | 85.17% | 85.01% |
| Corrected legacy run | 8/16/32 | 0 | 2 | 82.99% | 82.63% |

</details>

[P2 code](scripts/RAF-DB/onestep_p2/) · [Per-seed scores](results/T05.csv) · [Excluded run](results/logs/D2/invalid_box_run/)

### D3 WIDER FACE detection and crop selection

**Which face reaches the classifier?** Seven WIDER FACE detector logs and twelve RAF-DB crop classifiers document the two stages. YOLO11m peaked at 0.77470 validation mAP50 on WIDER FACE. The recognition runs used YOLOv8n at epoch 207 (mAP50 0.69746). No downstream comparison establishes how YOLO11m would have changed expression accuracy.

1. **Matched crops.** Keep up to 20 boxes at confidence 0.05. Choose the highest target overlap if IoU reaches 0.40, otherwise use the annotation. This substituted the target box on 67 training, nine validation and 15 test images. Add 20% on each side and save a 224-pixel square.
2. **Automatic inputs.** Compare three rankings (confidence, area, their product), three confidence cutoffs (0.05, 0.10, 0.25) and three margins (10%, 20%, 30%). The 13 systems each had 27 settings. Validation label accuracy determined the choice, with UAR breaking ties.

YOLO11s seed 0 led the twelve crop classifiers on validation at 84.91%. It scored 86.02% on matched test crops. YOLO11m reached 87.19% on test despite lower validation accuracy. The 0.40 crop threshold and 0.50 scoring threshold serve different purposes.

[Detector training](scripts/WiderFace/) · [Crop pipeline](scripts/RAF-DB/two_stage/) · [Detector and classifier scores](results/T06.csv) · [351 settings](results/box-grid.csv)

### D4 Training recipes and model size

**What helped more, training changes or a larger network?** On identical saved crops at seed 0, the enhanced recipe raised EfficientFace from 78.55% to 83.02%, MobileNetV3-S from 79.47% to 81.65% and MobileNetV3-L from 81.98% to 84.88%. Augmentation, mixup, CutMix, batch size, schedule and weight averaging changed together.

Here, 1k denotes ImageNet-1k weights and 22k to 1k denotes pretraining on ImageNet-22k followed by fine-tuning on 1k. The table averages all available seeds for each configuration. The enhanced MobileNetV3-L mean therefore differs from the seed-0 comparison above.

| Classifier | Initialization | Pixels | Seeds | Accuracy | UAR |
| --- | --- | ---: | ---: | ---: | ---: |
| MobileNetV3-L | 1k | 224 | 3 | 85.00% | 75.15% |
| EfficientNet-B0 | 1k | 224 | 1 | 84.71% | 73.50% |
| ResNet-50 | 1k | 224 | 3 | 86.54% | 77.58% |
| ConvNeXt-T | 1k | 224 | 3 | 87.55% | 78.77% |
| ConvNeXt-T | 22k to 1k | 224 | 3 | 88.79% | 80.91% |
| ConvNeXt-S | 1k | 224 | 1 | 88.43% | 79.70% |
| ConvNeXt-S | 22k to 1k | 224 | 3 | 88.66% | 81.34% |
| ConvNeXt-B | 22k to 1k | 224 | 3 | 89.45% | 82.83% |
| ConvNeXt-T | 22k to 1k | 320 | 2 | 88.93% | 81.96% |

For ConvNeXt-T, switching from ImageNet-1k to ImageNet-22k weights fine-tuned on 1k gained **1.24 pp**. With that initialization, moving from Tiny to Small changed mean accuracy by −0.13 pp and moving to Base gained 0.66 pp. Enlarging saved 224-pixel crops to 320 pixels gained zero and six correct labels in the two paired runs.

[Training recipes](scripts/RAF-DB/cnn_baselines/colab/colab_train_cnn_baselines.py) · [Backbone comparisons](results/T07.csv) · [Paired differences](results/seed-summary.csv)

### D5 CLIP transfer and averaging

**How much did averaging predictions add?** We fine-tuned the CLIP ViT-B/16 image encoder and a seven-class linear head. Inference used images only. With similar parameter counts (86.20M for CLIP and 87.57M for ConvNeXt-B), CLIP led in mean accuracy, 90.15% versus 89.45%, and trailed in mean UAR, 82.56% versus 82.83%. Architecture, pretraining and optimization all differed.

| Plain CLIP | Validation | Correct on test | Test accuracy | Test UAR |
| --- | ---: | ---: | ---: | ---: |
| Seed 0 | 88.58% | 2,744 | 89.44% | 82.20% |
| Seed 1 | 88.91% | 2,765 | 90.12% | 82.05% |
| Seed 2 | 89.15% | 2,788 | 90.87% | 83.43% |
| Probability average | 90.21% | 2,820 | 91.92% | 84.48% |

Seed 2 led on validation. Averaging the probability vectors for each image added **32 correct labels** over that single model. Fear and disgust accounted for 77 of the ensemble’s 248 errors, although they represented just 234 of 3,068 test images.

[Model definitions](scripts/RAF-DB/cnn_baselines/cnn_models.py) · [Ensemble evaluation](scripts/RAF-DB/cnn_baselines/ensemble_eval.py) · [CLIP results](latex/tables/clip.tex)

### D6 Fear and disgust

**Can the system recognize more fear and disgust without raising false alarms?** Of 253 training photographs labeled fear, 126 were grayscale. For happiness the count was 383 of 4,295. On matched test crops the plain ensemble recognized 31 of 34 grayscale fear targets and 13 of 40 color targets. Consecutive filenames among 28 grayscale examples suggest possible source clustering.

**Same-image test.** Converting the same 2,621 color crops to grayscale raised correct fear calls from 13 to 19 for the plain ensemble. False fear calls rose from 3 to 11 and correct disgust calls fell from 98 to 81. Four training recipes responded differently. [Conversion results](results/conversion.csv)

**Training changes.** Each row below averages the predictions of three CLIP models on matched crops. Gray20 converts training images to grayscale with probability 0.20. The class-dependent recipe varies that probability by expression. The prior adjustment changes the training loss.

| Training recipe | Accuracy | UAR | Fear recall | Disgust recall |
| --- | ---: | ---: | ---: | ---: |
| Plain | 91.92% | 84.48% | 59.46% | 70.62% |
| Gray20 | 91.75% | 84.81% | 62.16% | 69.38% |
| Class-dependent grayscale | 92.50% | 85.24% | 62.16% | 71.25% |
| Class prior | 91.20% | 86.05% | 70.27% | 71.88% |

The grayscale selection rule required higher mean validation UAR with at most 0.30 pp loss in accuracy. Gray20 gained 0.95 pp in UAR. Class-dependent grayscale lost 0.14 pp, so its 92.50% ensemble test score is a retrospective maximum.

**Changing only the final decision.** In a separate automatic-selection experiment, 43 of 169 pairs of offsets preserved or improved validation accuracy. Adding 2.25 to the fear log probability and 0.75 to disgust raised test UAR from 83.69% to **86.98%**. Fear recall rose from 59.46% to 83.78%, but precision fell from 91.67% to 57.41%. The two target classes gained 34 hits while the other five lost 42. Overall accuracy fell from 91.26% to 91.00%.

[Error analysis](scripts/RAF-DB/analysis/) · [Offset search](results/bias-grid.csv) · [Class errors](results/T08.csv) · [Round 8](benchmark_results/RAF-DB/cnn_baselines/round8/round8_tables.md)

### D7 Distillation and ensemble selection

**Can a single model learn from three CLIP teachers?** Three frozen Gray20 models supplied soft targets. We averaged their probabilities at temperature 2 and assigned the distillation term a weight of 0.70. Each student and control shared the same architecture, initialization source, training recipe and random seed. All nine pairs improved on validation.

The seed columns show the change in the number of correctly labeled test crops. The last column gives the mean accuracy change across seeds in percentage points.

| Student | Seed 0 | Seed 1 | Seed 2 | Mean (pp) |
| --- | ---: | ---: | ---: | ---: |
| CLIP | +54 | +55 | +23 | +1.43 |
| ConvNeXt-T | +8 | −4 | +48 | +0.56 |
| MobileNetV3-L | +59 | +28 | +25 | +1.22 |

ConvNeXt-T seed 1 was the only test decline. The selected CLIP student (seed 0) correctly labeled 2,825 test crops, 54 more than its own control and 10 more than the three teachers together.

**Ensembles and horizontal flips.** We evaluated 57 single classifiers, 26 fixed combinations and one greedy ensemble twice, once on each crop alone and once with predictions averaged across the crop and its horizontal flip. Greedy selection added votes using validation accuracy and UAR. Without flips it chose four models (91.52% validation, 91.95% test). With flips it chose two (90.78% validation, 91.59% test). The four-model ensemble has no automatic-selection result.

[Round 9 notebook](scripts/RAF-DB/cnn_baselines/colab/colab_round9.ipynb) · [Nine pairs](results/T09.csv) · [Greedy search](results/greedy.csv) · [13 representative approaches](results/T10.csv)

## Localization and timing

**Where did the student lose credit?** Changing from matched crops to automatic inputs cost 26 correct labels and recovered 13 others. That took the student from 2,825 to 2,812 correct labels. Keeping the predictions fixed and applying the IoU rule removed another 93 low-overlap detections and eight whole-image fallbacks. The result was **2,711 joint hits**. [Input transitions](latex/tables/transitions.tex)

For each split, eight one-step detectors and thirteen two-stage systems yielded 104 comparisons. Rankings reversed in 37 validation pairs and 43 test pairs, with 30 reversals common to both. In every test reversal, the two-stage system led on labels and trailed on joint hits. The five CLIP systems and the ConvNeXt-T student stayed ahead of all eight one-step models on both scores. [All pairwise counts](results/endpoint-pairs.csv)

<details>
<summary>Show all 13 automatic systems and their selected settings</summary>

| Classifier | Box ranking | Cutoff | Margin | Label | UAR | Joint |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n s0 | Product | 0.05 | 10% | 83.96% | 73.79% | 81.16% |
| YOLOv8n s1 | Area | 0.05 | 10% | 84.75% | 75.55% | 81.84% |
| YOLOv8n s2 | Product | 0.05 | 10% | 85.76% | 77.07% | 82.82% |
| YOLOv8s s0 | Area | 0.25 | 10% | 85.33% | 76.79% | 82.33% |
| YOLO11n s0 | Product | 0.05 | 10% | 85.92% | 76.95% | 82.99% |
| YOLO11s s0 | Product | 0.05 | 10% | 86.64% | 78.07% | 83.74% |
| Plain CLIP s2 | Area | 0.05 | 20% | 90.38% | 82.87% | 87.03% |
| Plain CLIP ×3 | Area | 0.25 | 20% | 91.26% | 83.69% | 87.71% |
| Gray20 CLIP ×3 | Area | 0.25 | 20% | 91.26% | 84.24% | 87.81% |
| Prior CLIP ×3 | Product | 0.05 | 20% | 90.71% | 85.30% | 87.55% |
| MobileNetV3-L KD s2 | Product | 0.05 | 10% | 86.18% | 74.92% | 83.28% |
| ConvNeXt-T KD s2 | Product | 0.05 | 10% | 89.90% | 82.35% | 86.96% |
| CLIP KD s0 | Product | 0.05 | 20% | 91.66% | 84.67% | 88.36% |

All rows use the shared YOLOv8n face detector. `s0`–`s2` identify seeds. KD means knowledge distillation. Product ranks boxes by area times confidence. The [offset experiment](results/T08.csv) is separate.

</details>

**Can one student replace the teachers?** The student had four fewer joint hits on validation and 17 more on test. The student ranked boxes by area times confidence at a cutoff of 0.05. The teachers ranked by area at 0.25. Twelve of the 17 additional hits came from the net difference on images where only one system’s box qualified. The automatic comparison cannot isolate the effect of distillation. [Overlap groups](latex/tables/strata.tex) · [Paired intervals](results/intervals.csv)

We timed six systems. KD means knowledge distillation. The suffixes s0 and s2 identify training seeds 0 and 2.

| Automatic system | Label | Joint | One face | Three faces |
| --- | ---: | ---: | ---: | ---: |
| Gray20 CLIP ×3 | 91.26% | 87.81% | 72 ms | 155 ms |
| CLIP KD s0 | 91.66% | 88.36% | 33 ms | 65 ms |
| Plain CLIP s2 | 90.38% | 87.03% | 33 ms | 66 ms |
| ConvNeXt-T KD s2 | 89.90% | 86.96% | 23 ms | 38 ms |
| MobileNetV3-L KD s2 | 86.18% | 83.28% | 24 ms | 34 ms |
| YOLO11s s0 | 86.64% | 83.74% | 21 ms | 30 ms |

The GTX 1660 SUPER benchmark averaged 30 repetitions after three warm-ups per fixed input. It covered detection, cropping, classification of every detected face and drawing. It excluded capture and decoding. A plain single CLIP took 66 ms on the mosaic, close to the student’s 65 ms. Running one classifier instead of three explains much of the observed saving. Two fixed images cannot characterize a video stream.

**ONNX export.** The three exported students matched PyTorch’s top-1 predictions on all evaluated validation and test crops. Classifier-only measurements used random tensors. For a batch of three, median CLIP times were 38.75 ms in ONNX Runtime CUDA and 42.67 ms in PyTorch CUDA. These medians and the full-frame means measure different workloads.

[Timing data](results/T12.csv) · [Export code](scripts/RAF-DB/deploy/export_classifier_onnx.py) · [ONNX benchmarks](benchmark_results/RAF-DB/deploy/onnx_classifiers.md) · [Camera scripts](scripts/RAF-DB/demo/)

## Verify the results

Use Python 3.10 or later. The checker uses only the standard library and the committed aggregate files. No GPU, dataset or weights are required.

```sh
git clone https://github.com/bikeb222/Accuracy-Levels-on-RAF-DB.git
cd Accuracy-Levels-on-RAF-DB
python scripts/verify_results.py
```

The [checker](scripts/verify_results.py) counts epochs, checks the 397 evaluations against 2,779 class rows, recomputes ranking reversals and counts successful distillation pairs. Expect 37/104 reversals on validation, 43/104 on test and 8/9 improved student runs. This checks consistency of the archive. Repeating inference requires the original images and weights.

**Rebuild the paper.** From the repository root, `python scripts/rebuild_tables.py` rewrites Tables 3, 4, 8, 9 and A1–A12. The [LaTeX instructions](latex/README.md) give the Tectonic commands for the integrated report, separate text and figure volume.

**Train locally.** Follow the [setup guide](scripts/README.md) to obtain data under the providers’ terms, configure paths and regenerate the split. The reference RAF-DB benchmark used Ultralytics 8.4.13. WIDER FACE training used a separate 8.3.241 checkout. To inspect the available jobs without starting training, run the following commands.

```sh
python scripts/RAF-DB/onestep_p2/colab/colab_train_onestep_p2.py --list
python scripts/RAF-DB/two_stage/colab/colab_train_detcrop.py --list
python scripts/RAF-DB/cnn_baselines/colab/colab_train_cnn_baselines.py --list
```

## Limits and data access

- RAF-DB measures agreement with expression annotations. Facial appearance alone cannot establish a person’s internal emotional state.
- Paired 95% intervals use 50,000 image resamples with the fitted systems fixed. They omit training and selection uncertainty, multiple comparisons and possible clustering of people or source events.
- For 12 of 48 matched classifiers outside the YOLO family, local validation counts differed from the training-log maximum by one or two images. The report uses local predictions. The discrepancy remains unresolved. See [Appendix C](latex/appendix.tex) and the [run register](results/runs.csv).
- The public repository excludes dataset images, individual annotations, split manifests, per-image predictions, checkpoints and classroom recordings. Obtain RAF-DB and WIDER FACE from their providers under the applicable terms.
