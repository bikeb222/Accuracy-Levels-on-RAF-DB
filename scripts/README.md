# Training and evaluation

[Results by experiment](../results/README.md) · [Scoring rules](../docs/Evaluation.md) · [Course report](../docs/Report.pdf)

Use Python 3.10 or later and run commands from the repository root. To check the published numbers without installing ML libraries or accessing either dataset, run

```sh
python scripts/verify_results.py
```

To rebuild Tables A1–A12 and main Tables 3, 4, 8 and 9 from the published CSV files, run `python scripts/rebuild_tables.py`. This rewrites the corresponding sources in `latex/tables/`. See the [PDF build instructions](../latex/README.md).

## Preparing a new experiment

1. Obtain the original data from the RAF-DB and WIDER FACE providers under their terms. The release excludes images, labels, split manifests, per-image predictions and weights.
2. In a separate Python environment, install the [RAF-DB dependencies](../requirements.txt) with `python -m pip install -r requirements.txt`. The reference two-stage benchmark used Ultralytics 8.4.13 and PyTorch 2.6.0 with CUDA 12.4. Detector outputs can change across versions. The historical WIDER FACE training scripts used a local Ultralytics 8.3.241 checkout. Use that version in a separate environment for those runs.
3. Edit [paths.yaml](../configs/paths.yaml). The default root is the repository. Set the original image directory, bounding boxes and official label file. Run `python scripts/common/build_and_verify_rafdb_split.py` to create the seed-42 split locally. Expect 11,045 training, 1,226 validation and 3,068 test images. The checker skips derived datasets that have not been prepared.
4. Review each experiment's paths and prerequisites. The older launchers have their own defaults. For WIDER FACE, set the dataset location in [setup_widerface.py](WiderFace/setup_widerface.py) and the absolute dataset path in [the detector YAML](../configs/WiderFace/wider_face_dataset_face.yaml). Supply the required initialization or resume weights locally. The default detector in [detcrop_common.py](RAF-DB/two_stage/detcrop_common.py) expects a trained YOLOv8n checkpoint.
5. Generate your own train/validation bundles with the preparation scripts. The Colab launchers check historical ZIP sizes. Verify your own bundle contents and adjust the corresponding expected sizes and checksums when repacking. Inspect notebook paths, runtime settings and disconnect options before starting a job. Distillation requires the three trained Gray20 teachers.

## Experiment entry points

| Stage | Code |
| --- | --- |
| Whole-image baseline and early crops | [L4 training](RAF-DB/yolov8n_cls_original_l4/), [crop preparation](RAF-DB/prepare_rafdb_yolov8_cls.py), [EfficientFace](RAF-DB/EfficientFace/), [MobileNetV3](RAF-DB/MobileNetV3/) |
| One-step detection | [P2 preparation, training and evaluation](RAF-DB/onestep_p2/) |
| Detection followed by classification | [WIDER FACE](WiderFace/), [matched crops and automatic selection](RAF-DB/two_stage/) |
| Recipes, transfer, grayscale and distillation | [Training recipes](RAF-DB/cnn_baselines/colab/colab_train_cnn_baselines.py), [model definitions](RAF-DB/cnn_baselines/cnn_models.py), [round 9 notebook](RAF-DB/cnn_baselines/colab/colab_round9.ipynb) |
| Evaluation | [CNN baselines](RAF-DB/cnn_baselines/eval_cnn_baselines.py), [ensembles](RAF-DB/cnn_baselines/ensemble_eval.py), [error analysis](RAF-DB/analysis/), [legacy comparison](../benchmark_results/RAF-DB/legacy_scheme_comparison/) |
| Deployment | [ONNX export](RAF-DB/deploy/), [camera demos](RAF-DB/demo/) |

List the available training jobs without starting training.

```sh
python scripts/RAF-DB/onestep_p2/colab/colab_train_onestep_p2.py --list
python scripts/RAF-DB/two_stage/colab/colab_train_detcrop.py --list
python scripts/RAF-DB/cnn_baselines/colab/colab_train_cnn_baselines.py --list
```

The subdirectory notes describe individual historical runs. Some refer to private exports, reference photos, machine-specific layouts or earlier evaluation plans. Generate predictions locally before running error analysis. For the final interpretation, use the [evaluation guide](../docs/Evaluation.md). The early size sweeps reused the test set.

The camera recorder works without a reference strip. To enable it, supply your own local images as `scripts/RAF-DB/demo/reference_inputs/<class>.jpg` and run the recorder with `--make-refs`.
