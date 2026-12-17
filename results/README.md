# Training records and benchmark results

[Run register](runs.csv) · [Evaluation scores](evaluations.csv) · [Per-class results](classes.csv) · [Offline checks](../scripts/README.md)

The archive contains **77 training records and 7,460 logged epochs**. It includes 65 primary training runs, seven face detectors, four exploratory records and one excluded detector run with incorrect boxes. The two EfficientFace stages are successive runs. The 397 evaluations include repeated settings and ensembles.

| Direction | Experiment | Records | Logged epochs | Benchmark |
| --- | --- | ---: | ---: | --- |
| D1 | [Direct classification](logs/D1/) | 4 | 484 | [Results](T04.csv) |
| D2 | [One-step detectors](logs/D2/) | 9 | 1,035 | [Results](../benchmark_results/RAF-DB/onestep_p2/summary_table.md) |
| D3 | [Face detection and crop classification](logs/D3/) | 19 | 3,188 | [Results](../benchmark_results/RAF-DB/two_stage_detcrop/summary_table.md) |
| D4 | [Training recipes and model size](logs/D4/) | 24 | 1,797 | [Results](../benchmark_results/RAF-DB/cnn_baselines/summary_table.md) |
| D5 | [CLIP transfer](logs/D5/) | 3 | 86 | [Results](../benchmark_results/RAF-DB/cnn_baselines/ensemble/summary_table.md) |
| D6 | [Class balance](logs/D6/) | 9 | 293 | [Results](../benchmark_results/RAF-DB/cnn_baselines/round8/round8_tables.md) |
| D7 | [Knowledge distillation](logs/D7/) | 9 | 577 | [Results](../benchmark_results/RAF-DB/cnn_baselines/round9/round9_tables.md) |

## Interpreting the scores

The selected CLIP student scored **92.08%** on matched crops, **91.66%** on automatically selected inputs and **88.36%** when localization was also required. The [evaluation guide](../docs/Evaluation.md) explains the different input and scoring rules.

- [Accuracy and UAR](evaluations.csv) cover 190 validation and 207 test evaluations. [Class counts](classes.csv) contain 2,779 rows. Join on split, protocol and model.
- [Endpoint pairs](endpoint-pairs.csv) compare 104 system pairs per split. [Paired intervals](intervals.csv) quantify uncertainty for selected contrasts.
- [Seed pairs](seed-pairs.csv), [seed summaries](seed-summary.csv) and [distillation intervals](kd-image-intervals.csv) describe training comparisons.
- [Box selection](box-grid.csv), [decision offsets](bias-grid.csv), [grayscale conversions](conversion.csv) and [ensemble selection](greedy.csv) record the parameter searches and error analyses.
- [Full-pipeline frame times](frame-times.csv) and [ONNX classifier timings](../benchmark_results/RAF-DB/deploy/onnx_classifiers.md) use different inputs and timing procedures.
- T01–T12 contain the display rows for Appendix A. The [one-step](../latex/figures/S03.pdf) and [WIDER FACE](../latex/figures/S04.pdf) training curves show detector performance by epoch.

## Individual histories

Select a run to see its original metric columns. The configuration files retain historical hyperparameters with personal paths removed. An epoch index in a log may start at zero or one. A saved checkpoint can differ from the first peak. The run register preserves both fields where available.

| Group | Run | Status | Epochs | Files |
| --- | --- | --- | ---: | --- |
| D1 | v8n_640 | exploratory | 208 | [Config](logs/D1/v8n_640/config.yaml) · [History](logs/D1/v8n_640/history.csv) |
| D1 | v8n_official_160 | exploratory | 217 | [Config](logs/D1/v8n_official_160/config.yaml) · [History](logs/D1/v8n_official_160/history.csv) |
| D1 | efficientface_continue30_20260409_094223 | exploratory | 29 | [Config](logs/D1/efficientface_continue30_20260409_094223/config.json) · [History](logs/D1/efficientface_continue30_20260409_094223/history.json) |
| D1 | efficientface_local_20260409_004954 | exploratory | 30 | [Config](logs/D1/efficientface_local_20260409_004954/config.json) · [History](logs/D1/efficientface_local_20260409_004954/history.json) |
| D2 | invalid_box_run | excluded | 234 | [Config](logs/D2/invalid_box_run/config.yaml) · [History](logs/D2/invalid_box_run/history.csv) |
| D2 | v8n_bb_s0 | included | 87 | [Config](logs/D2/v8n_bb_s0/config.yaml) · [History](logs/D2/v8n_bb_s0/history.csv) |
| D2 | v8n_bb_s1 | included | 87 | [Config](logs/D2/v8n_bb_s1/config.yaml) · [History](logs/D2/v8n_bb_s1/history.csv) |
| D2 | v8n_bb_s2 | included | 99 | [Config](logs/D2/v8n_bb_s2/config.yaml) · [History](logs/D2/v8n_bb_s2/history.csv) |
| D2 | v8n_full_s0 | included | 81 | [Config](logs/D2/v8n_full_s0/config.yaml) · [History](logs/D2/v8n_full_s0/history.csv) |
| D2 | v8np2_bb_s0 | included | 95 | [Config](logs/D2/v8np2_bb_s0/config.yaml) · [History](logs/D2/v8np2_bb_s0/history.csv) |
| D2 | v8np2_bb_s1 | included | 90 | [Config](logs/D2/v8np2_bb_s1/config.yaml) · [History](logs/D2/v8np2_bb_s1/history.csv) |
| D2 | v8np2_bb_s2 | included | 100 | [Config](logs/D2/v8np2_bb_s2/config.yaml) · [History](logs/D2/v8np2_bb_s2/history.csv) |
| D2 | ref_onestep_namesfixed | included | 162 | [Config](logs/D2/ref_onestep_namesfixed/config.yaml) · [History](logs/D2/ref_onestep_namesfixed/history.csv) |
| D3 | widerface_yolo11m | detector | 123 | [Config](logs/D3/widerface_yolo11m/config.yaml) · [History](logs/D3/widerface_yolo11m/history.csv) |
| D3 | widerface_yolo11n_report | detector | 66 | [Config](logs/D3/widerface_yolo11n_report/config.yaml) · [History](logs/D3/widerface_yolo11n_report/history.csv) |
| D3 | widerface_yolo11n | detector | 245 | [Config](logs/D3/widerface_yolo11n/config.yaml) · [History](logs/D3/widerface_yolo11n/history.csv) |
| D3 | widerface_yolo11s | detector | 300 | [Config](logs/D3/widerface_yolo11s/config.yaml) · [History](logs/D3/widerface_yolo11s/history.csv) |
| D3 | widerface_yolov8m | detector | 300 | [Config](logs/D3/widerface_yolov8m/config.yaml) · [History](logs/D3/widerface_yolov8m/history.csv) |
| D3 | widerface_yolov8n_300ep2_rafdb_detector | detector | 300 | [Config](logs/D3/widerface_yolov8n_300ep2_rafdb_detector/config.yaml) · [History](logs/D3/widerface_yolov8n_300ep2_rafdb_detector/history.csv) |
| D3 | widerface_yolov8s_300ep3 | detector | 300 | [Config](logs/D3/widerface_yolov8s_300ep3/config.yaml) · [History](logs/D3/widerface_yolov8s_300ep3/history.csv) |
| D3 | ef_in1k_s0 | included | 99 | [Config](logs/D3/ef_in1k_s0/config.json) · [History](logs/D3/ef_in1k_s0/history.csv) |
| D3 | mnv3l_s0 | included | 46 | [Config](logs/D3/mnv3l_s0/config.json) · [History](logs/D3/mnv3l_s0/history.csv) |
| D3 | mnv3s_s0 | included | 59 | [Config](logs/D3/mnv3s_s0/config.json) · [History](logs/D3/mnv3s_s0/history.csv) |
| D3 | v8n_s0 | included | 105 | [Config](logs/D3/v8n_s0/config.yaml) · [History](logs/D3/v8n_s0/history.csv) |
| D3 | v8n_s1 | included | 129 | [Config](logs/D3/v8n_s1/config.yaml) · [History](logs/D3/v8n_s1/history.csv) |
| D3 | v8n_s2 | included | 152 | [Config](logs/D3/v8n_s2/config.yaml) · [History](logs/D3/v8n_s2/history.csv) |
| D3 | v8s_s0 | included | 125 | [Config](logs/D3/v8s_s0/config.yaml) · [History](logs/D3/v8s_s0/history.csv) |
| D3 | y11m_s0 | included | 141 | [Config](logs/D3/y11m_s0/config.yaml) · [History](logs/D3/y11m_s0/history.csv) |
| D3 | y11n_s0 | included | 135 | [Config](logs/D3/y11n_s0/config.yaml) · [History](logs/D3/y11n_s0/history.csv) |
| D3 | y11s_s0 | included | 155 | [Config](logs/D3/y11s_s0/config.yaml) · [History](logs/D3/y11s_s0/history.csv) |
| D3 | y11s_s1 | included | 182 | [Config](logs/D3/y11s_s1/config.yaml) · [History](logs/D3/y11s_s1/history.csv) |
| D3 | y11s_s2 | included | 226 | [Config](logs/D3/y11s_s2/config.yaml) · [History](logs/D3/y11s_s2/history.csv) |
| D4 | cnxt22k_augft320_s0 | included | 70 | [Config](logs/D4/cnxt22k_augft320_s0/config.json) · [History](logs/D4/cnxt22k_augft320_s0/history.csv) |
| D4 | cnxt22k_augft320_s1 | included | 83 | [Config](logs/D4/cnxt22k_augft320_s1/config.json) · [History](logs/D4/cnxt22k_augft320_s1/history.csv) |
| D4 | cnxt22k_augft_s0 | included | 68 | [Config](logs/D4/cnxt22k_augft_s0/config.json) · [History](logs/D4/cnxt22k_augft_s0/history.csv) |
| D4 | cnxt22k_augft_s1 | included | 86 | [Config](logs/D4/cnxt22k_augft_s1/config.json) · [History](logs/D4/cnxt22k_augft_s1/history.csv) |
| D4 | cnxt22k_augft_s2 | included | 83 | [Config](logs/D4/cnxt22k_augft_s2/config.json) · [History](logs/D4/cnxt22k_augft_s2/history.csv) |
| D4 | cnxt_augft_s0 | included | 55 | [Config](logs/D4/cnxt_augft_s0/config.json) · [History](logs/D4/cnxt_augft_s0/history.csv) |
| D4 | cnxt_augft_s1 | included | 100 | [Config](logs/D4/cnxt_augft_s1/config.json) · [History](logs/D4/cnxt_augft_s1/history.csv) |
| D4 | cnxt_augft_s2 | included | 71 | [Config](logs/D4/cnxt_augft_s2/config.json) · [History](logs/D4/cnxt_augft_s2/history.csv) |
| D4 | cnxtb22k_augft_s0 | included | 91 | [Config](logs/D4/cnxtb22k_augft_s0/config.json) · [History](logs/D4/cnxtb22k_augft_s0/history.csv) |
| D4 | cnxtb22k_augft_s1 | included | 51 | [Config](logs/D4/cnxtb22k_augft_s1/config.json) · [History](logs/D4/cnxtb22k_augft_s1/history.csv) |
| D4 | cnxtb22k_augft_s2 | included | 87 | [Config](logs/D4/cnxtb22k_augft_s2/config.json) · [History](logs/D4/cnxtb22k_augft_s2/history.csv) |
| D4 | cnxts22k_augft_s0 | included | 67 | [Config](logs/D4/cnxts22k_augft_s0/config.json) · [History](logs/D4/cnxts22k_augft_s0/history.csv) |
| D4 | cnxts22k_augft_s1 | included | 52 | [Config](logs/D4/cnxts22k_augft_s1/config.json) · [History](logs/D4/cnxts22k_augft_s1/history.csv) |
| D4 | cnxts22k_augft_s2 | included | 59 | [Config](logs/D4/cnxts22k_augft_s2/config.json) · [History](logs/D4/cnxts22k_augft_s2/history.csv) |
| D4 | cnxts_augft_s0 | included | 65 | [Config](logs/D4/cnxts_augft_s0/config.json) · [History](logs/D4/cnxts_augft_s0/history.csv) |
| D4 | ef_in1k_aug_s0 | included | 123 | [Config](logs/D4/ef_in1k_aug_s0/config.json) · [History](logs/D4/ef_in1k_aug_s0/history.csv) |
| D4 | effb0_aug_s0 | included | 49 | [Config](logs/D4/effb0_aug_s0/config.json) · [History](logs/D4/effb0_aug_s0/history.csv) |
| D4 | mnv3l_aug_s0 | included | 66 | [Config](logs/D4/mnv3l_aug_s0/config.json) · [History](logs/D4/mnv3l_aug_s0/history.csv) |
| D4 | mnv3l_aug_s1 | included | 64 | [Config](logs/D4/mnv3l_aug_s1/config.json) · [History](logs/D4/mnv3l_aug_s1/history.csv) |
| D4 | mnv3l_aug_s2 | included | 106 | [Config](logs/D4/mnv3l_aug_s2/config.json) · [History](logs/D4/mnv3l_aug_s2/history.csv) |
| D4 | mnv3s_aug_s0 | included | 91 | [Config](logs/D4/mnv3s_aug_s0/config.json) · [History](logs/D4/mnv3s_aug_s0/history.csv) |
| D4 | r50_augft_s0 | included | 62 | [Config](logs/D4/r50_augft_s0/config.json) · [History](logs/D4/r50_augft_s0/history.csv) |
| D4 | r50_augft_s1 | included | 81 | [Config](logs/D4/r50_augft_s1/config.json) · [History](logs/D4/r50_augft_s1/history.csv) |
| D4 | r50_augft_s2 | included | 67 | [Config](logs/D4/r50_augft_s2/config.json) · [History](logs/D4/r50_augft_s2/history.csv) |
| D5 | clipb16_ft_s0 | included | 21 | [Config](logs/D5/clipb16_ft_s0/config.json) · [History](logs/D5/clipb16_ft_s0/history.csv) |
| D5 | clipb16_ft_s1 | included | 24 | [Config](logs/D5/clipb16_ft_s1/config.json) · [History](logs/D5/clipb16_ft_s1/history.csv) |
| D5 | clipb16_ft_s2 | included | 41 | [Config](logs/D5/clipb16_ft_s2/config.json) · [History](logs/D5/clipb16_ft_s2/history.csv) |
| D6 | clipb16_ftgray20_s0 | included | 30 | [Config](logs/D6/clipb16_ftgray20_s0/config.json) · [History](logs/D6/clipb16_ftgray20_s0/history.csv) |
| D6 | clipb16_ftgray20_s1 | included | 24 | [Config](logs/D6/clipb16_ftgray20_s1/config.json) · [History](logs/D6/clipb16_ftgray20_s1/history.csv) |
| D6 | clipb16_ftgray20_s2 | included | 34 | [Config](logs/D6/clipb16_ftgray20_s2/config.json) · [History](logs/D6/clipb16_ftgray20_s2/history.csv) |
| D6 | clipb16_ftgraybal_s0 | included | 24 | [Config](logs/D6/clipb16_ftgraybal_s0/config.json) · [History](logs/D6/clipb16_ftgraybal_s0/history.csv) |
| D6 | clipb16_ftgraybal_s1 | included | 27 | [Config](logs/D6/clipb16_ftgraybal_s1/config.json) · [History](logs/D6/clipb16_ftgraybal_s1/history.csv) |
| D6 | clipb16_ftgraybal_s2 | included | 25 | [Config](logs/D6/clipb16_ftgraybal_s2/config.json) · [History](logs/D6/clipb16_ftgraybal_s2/history.csv) |
| D6 | clipb16_ftla_s0 | included | 44 | [Config](logs/D6/clipb16_ftla_s0/config.json) · [History](logs/D6/clipb16_ftla_s0/history.csv) |
| D6 | clipb16_ftla_s1 | included | 45 | [Config](logs/D6/clipb16_ftla_s1/config.json) · [History](logs/D6/clipb16_ftla_s1/history.csv) |
| D6 | clipb16_ftla_s2 | included | 40 | [Config](logs/D6/clipb16_ftla_s2/config.json) · [History](logs/D6/clipb16_ftla_s2/history.csv) |
| D7 | clipb16_kd_s0 | included | 50 | [Config](logs/D7/clipb16_kd_s0/config.json) · [History](logs/D7/clipb16_kd_s0/history.csv) |
| D7 | clipb16_kd_s1 | included | 43 | [Config](logs/D7/clipb16_kd_s1/config.json) · [History](logs/D7/clipb16_kd_s1/history.csv) |
| D7 | clipb16_kd_s2 | included | 38 | [Config](logs/D7/clipb16_kd_s2/config.json) · [History](logs/D7/clipb16_kd_s2/history.csv) |
| D7 | cnxt22k_kd_s0 | included | 56 | [Config](logs/D7/cnxt22k_kd_s0/config.json) · [History](logs/D7/cnxt22k_kd_s0/history.csv) |
| D7 | cnxt22k_kd_s1 | included | 56 | [Config](logs/D7/cnxt22k_kd_s1/config.json) · [History](logs/D7/cnxt22k_kd_s1/history.csv) |
| D7 | cnxt22k_kd_s2 | included | 129 | [Config](logs/D7/cnxt22k_kd_s2/config.json) · [History](logs/D7/cnxt22k_kd_s2/history.csv) |
| D7 | mnv3l_kd_s0 | included | 82 | [Config](logs/D7/mnv3l_kd_s0/config.json) · [History](logs/D7/mnv3l_kd_s0/history.csv) |
| D7 | mnv3l_kd_s1 | included | 63 | [Config](logs/D7/mnv3l_kd_s1/config.json) · [History](logs/D7/mnv3l_kd_s1/history.csv) |
| D7 | mnv3l_kd_s2 | included | 60 | [Config](logs/D7/mnv3l_kd_s2/config.json) · [History](logs/D7/mnv3l_kd_s2/history.csv) |
