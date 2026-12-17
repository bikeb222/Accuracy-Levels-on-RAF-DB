# 真两阶段：WiderFace 检测 → 裁脸 → 表情分类

之前的"两阶段"benchmark 和 demo 其实是整图分类。这里做的是真正的两阶段：训练数据和推理用**同一个检测器、同一种裁法**（`detcrop_common.py`）。

## 文件

| 文件 | 作用 |
|---|---|
| `detcrop_common.py` | 共用函数：裁脸（以框长边为准取正方形，每边外扩 margin，缩放到 224）、选框规则、检测、类别名映射，以及 benchmark 和 demo 共用的 `Classifier`（YOLO 分类模型，或一个/多个导出的 CNN/CLIP 取平均） |
| `prepare_rafdb_detcrop_cls.py` | 从 `splits/rafdb_split_v1.csv` 生成裁脸分类数据（已生成，见下文） |
| `colab/colab_train_detcrop.py` + `colab/colab_train_detcrop.ipynb` | Colab 批量训练：自动续训，已完成的任务自动跳过 |
| `colab/make_colab_bundle.py` | 打包要上传的数据和脚本（已打包） |
| `train_detcrop_cls.py` | 本机训练单个模型（1660S 上较慢，备用） |
| `benchmark_two_stage_detcrop.py` | 两阶段评测：在 val 上扫参数，test 只用 val 选出的参数跑一次；`--save-probs` 另存每张图的 7 类概率 |
| `select_class_bias.py` | 在 val 概率上选 fear / disgust 的偏置，再在 test 上只用一次（见“按类偏置”一节） |
| `run_benchmarks_from_export.py` | Colab 结果下载回来后，一键评测所有模型并汇总成表 |
| `../demo/webcam_twostage_detcrop.py` | 摄像头 / 单张图片 demo，每张脸单独分类；`--classifier y11s / clip / clip3` 选分类器，`--class-bias` 可选按类偏置 |

## 数据（已生成，2026-11-04）

`dataset/RAF-DB/two_stage_detcrop/data/rafdb_detcrop_m20_224/`，共 15339 张，与统一划分逐张一致。

- 检测器：`models/WiderFace/widerface_yolov8n_300_for_rafdb_detector.pt`，imgsz 640，conf 0.05。
- 训练数据选哪个框：
  - 在所有检测框里，取与官方框 IoU 最大的那个；IoU 不低于 0.4 时用它来裁。这样训练标签对应的就是被标注的那张脸，裁出来的效果也和推理时一致。
  - 没有满足条件的框时，改用官方框。train 有 67 张，val 9 张，test 15 张。
- 裁法：margin 0.20，尺寸 224。margin 只能事先定一个，因为训练时改 margin 就得重新生成数据；推理时的 margin 会在 val 上扫 0.1、0.2、0.3。
- 多人脸：约 30% 的图有不止一张脸。约 7% 的图里，置信度最高的框不是被标注的那张脸，所以选框规则也放到 val 上选。在 val 上，按"面积×置信度"选框时，选中被标注那张脸的比例是 96.2%；按置信度选只有 92.7%。

## Colab 训练步骤

脚本的工作目录（ROOT）默认就是脚本所在的文件夹，**不需要挂载 Google Drive**（学生账号挂不上 Drive 也能跑）。

1. 在 Colab 左侧文件面板新建 `/content/rafdb_two_stage/`，上传 `dataset/RAF-DB/two_stage_detcrop/colab_upload/` 里的：
   - `rafdb_detcrop_m20_224.zip`（196 MB，205412523 字节，只有 train/val，不含 test）。等上传进度条走完。
   - `colab_train_detcrop.py`
2. 打开 `colab_train_detcrop.ipynb`，运行时类型选 GPU，然后全部运行。或者直接运行：`!python /content/rafdb_two_stage/colab_train_detcrop.py`
3. 断线后再次全部运行即可：已完成的任务会跳过，没跑完的从 `last.pt` 接着训练。**但如果虚拟机被回收，`/content` 会清空**，所以每跑完一个任务就下载一次 `export.zip`。
4. 下载 `/content/rafdb_two_stage/export.zip`，解压到整理包的 `runs/RAF-DB/colab_detcrop_export/`。

能挂 Drive 的话，把文件放在 `MyDrive/rafdb_two_stage/`，从那里运行脚本，结果就会存在 Drive 上。

默认任务（每个任务 300 epoch、patience 50，其余超参数和原图分类主线一样，ultralytics 版本固定为 8.4.13，和本机一致）：

| 任务 | 底座 | 目的 |
|---|---|---|
| v8n_s0 | yolov8n-cls | 主对照，和原图分类主线用同一个底座 |
| v8s_s0 / y11n_s0 / y11s_s0 | yolov8s / yolo11n / yolo11s-cls | 看更大的底座能提升多少 |
| v8n_s1 / v8n_s2 | yolov8n-cls | 再跑两个 seed，看随机波动有多大 |
| v8m_s0 / y11m_s0（可选） | m 号底座 | 需要用 `--runs` 指定 |

耗时只能粗估：A100 或 L4 上，单个 n 号模型大约 0.5–1.5 小时（早停通常在 150–250 epoch），6 个默认任务合计约 5–10 小时。

## 本机评测（训练完以后）

```bash
python scripts/RAF-DB/two_stage/run_benchmarks_from_export.py --export-dir runs/RAF-DB/colab_detcrop_export/export
```

对每个模型做两步：
1. 在 val 上扫 选框规则 × det_conf × margin，选出最好的参数。
2. 用这组参数在 test 上只跑一次。

结果在 `benchmark_results/RAF-DB/two_stage_detcrop/summary_table.md`。表里同时给出两个参照：
- 官方框裁脸：相当于检测器完全准确时能达到的上限。
- 原图分类主线：val 0.8613，test 0.8699。

## 结果（2026-11-05）

Colab 6 个任务都正常早停（105–155 epoch）。导出在 `runs/RAF-DB/colab_detcrop_export/export/`，评测结果在 `benchmark_results/RAF-DB/two_stage_detcrop/`（`summary_table.md`，以及每个模型的 val/test summary 和逐张预测）。每个模型都是先在 val 上选参数，再用这组参数在 test 上只跑一次。

| 模型 | val acc | val mean-class | test acc | test mean-class | test 官方框裁脸 | val 选出的参数 |
|---|---|---|---|---|---|---|
| v8n_s0 | 0.8246 | 0.7208 | 0.8396 | 0.7379 | 0.8507 | area_conf, conf 0.05, margin 0.1 |
| v8n_s1 | 0.8303 | 0.7134 | 0.8475 | 0.7555 | 0.8576 | area, conf 0.05, margin 0.1 |
| v8n_s2 | 0.8352 | 0.7492 | 0.8576 | 0.7707 | 0.8550 | area_conf, conf 0.05, margin 0.1 |
| v8s_s0 | 0.8499 | 0.7484 | 0.8533 | 0.7679 | 0.8582 | area, conf 0.25, margin 0.1 |
| y11n_s0 | 0.8475 | 0.7530 | 0.8592 | 0.7695 | 0.8598 | area_conf, conf 0.05, margin 0.1 |
| **y11s_s0（val 最好，选定）** | **0.8564** | 0.7660 | **0.8664** | 0.7807 | 0.8726 | area_conf, conf 0.05, margin 0.1 |
| 原图分类主线（v8n，整图 640） | 0.8613 | 0.7673 | 0.8699 | 0.7918 | — | — |

选定 y11s_s0 的 test 细节：未检出 10 张（这些图退回整图分类）；选中的框与官方框 IoU≥0.5 的比例为 96.0%；按类别看，surprise 0.848、fear 0.568、disgust 0.581、happiness 0.936、sadness 0.864、anger 0.796、neutral 0.872。

**结论**
1. **真两阶段略低于原图分类主线**：选定模型 test 0.8664 / mean-class 0.7807，主线 0.8699 / 0.7918。同为 v8n 底座时差得更多：三个 seed 的 test 在 0.840–0.858 之间，均值 0.848，比主线低约 2 个点。（2026-12-04：分类器换成 CLIP ×3 后，两阶段 test 0.9126，已超过主线，见"CLIP ×3 放进完整两阶段"一节。）
2. **seed 波动很大**：v8n 三个 seed 的 test 相差 1.8 个点，val 相差 1.1 个点。所以模型之间 1 个点以内的差距不能当真。
3. **检测器带来的损失很小**：把检测框换成官方框，只提高 0.1–1.1 个点（y11s 为 0.6 个点）。主要瓶颈在分类器，不在检测器。
4. **重新训练是值得的**：用官方框裁脸训练的旧分类器，换成检测器裁的脸以后 val 只有 0.795–0.799；重新训练后是 0.825–0.856。
5. 两阶段的价值在于**每张脸单独分类**，可以用于多人脸画面。整图分类做不到这一点。如果只看 RAF-DB 单人图的准确率，主线仍然最好。
6. 所有模型都选了 margin 0.1，这是网格里最小的值，说明更紧的裁剪可能更好。

**后续可做（未做）**
- val 上加扫 margin 0.0 / 0.05（不用重训）。
- 提高裁脸分辨率：主线整图输入是 640，这里只有 224。可以重新生成 320 或 448 的裁脸数据再训练。这是和主线差距最可能的原因，但还没验证。（2026-12-04 补：第七轮用 ConvNeXt-T 22k 试了 320 输入，没有可靠提升；和主线的差距其实来自分类器，换成 CLIP 后两阶段已超过主线，见下一节。）
- 跑可选的 y11m_s0 / v8m_s0。

## CLIP ×3 放进完整两阶段（2026-12-04）

分类器换成第七轮的 3 个 CLIP ViT-B/16（seed 0/1/2，`runs/RAF-DB/colab_cnn_export/export/rafdb_detcrop_m20_224_clipb16_ft_s{0,1,2}_best.pt`），3 个模型的 softmax 概率取平均。这个组合是在看两阶段结果之前就定好的（裁脸分类里最好的固定集成）。检测器、选框规则、参数网格和协议都和上一节一样：val 上扫 27 组参数，test 只跑一次。

```bash
# 必须用 yolo conda 环境（见下面的"环境"）
python scripts/RAF-DB/two_stage/benchmark_two_stage_detcrop.py --split val --classifier-kind cnn \
  --classifier <export>/rafdb_detcrop_m20_224_clipb16_ft_s0_best.pt <export>/..._s1_best.pt <export>/..._s2_best.pt \
  --no-baseline --output-dir benchmark_results/RAF-DB/two_stage_detcrop/rafdb_detcrop_m20_224_clipb16_ft_x3
# test：同样的 3 个 --classifier，加 --params-from <上面的输出目录>/val_summary.json
```

结果在 `benchmark_results/RAF-DB/two_stage_detcrop/rafdb_detcrop_m20_224_clipb16_ft_x3/`，并已加进 `summary_table.md`。

| 分类器 | val acc | val mean-class | test acc | test mean-class | test 官方框裁脸 | val 选出的参数 |
|---|---|---|---|---|---|---|
| **CLIP ViT-B/16 ×3（概率取平均）** | **0.9005** | 0.8158 | **0.9126** | **0.8369** | 0.9198 | area, conf 0.25, margin 0.2 |
| CLIP ViT-B/16 单个（s2，2026-12-05 补测，见下文） | 0.8980 | 0.8146 | 0.9038 | 0.8287 | 0.9107 | area, conf 0.05, margin 0.2 |
| y11s_s0（上一节选定） | 0.8564 | 0.7660 | 0.8664 | 0.7807 | 0.8726 | area_conf, conf 0.05, margin 0.1 |
| 原图分类主线（v8n，整图 640） | 0.8613 | 0.7673 | 0.8699 | 0.7918 | — | — |
| 参照：同一集成在裁脸数据上（选框正确时） | 0.9021 | — | 0.9192 | — | — | — |

test 细节：未检出 18 张（det_conf 0.25，退回整图分类）；选中的框与官方框 IoU≥0.5 的比例为 95.5%，这部分图的准确率是 0.918。按类别（括号里是 y11s 两阶段）：surprise 0.915（0.848）、fear 0.595（0.568）、disgust 0.700（0.581）、happiness 0.970（0.936）、sadness 0.908（0.864）、anger 0.858（0.796）、neutral 0.913（0.872）。

**结论**
1. **两阶段第一次超过原图分类主线**：test 0.9126 / mean-class 0.837，主线 0.8699 / 0.792，高 4.3 / 4.5 个点；val 也高 3.9 个点。比 y11s 两阶段高 4.6 个点（test）、4.4 个点（val）。
2. **检测器带来的损失仍然很小**：换成官方框裁脸是 0.9198，只差 0.7 个点；和"选框正确时"的裁脸分类 0.9192 也只差 0.7 个点。瓶颈仍然在分类器。
3. **7 个类别全部提高**，disgust（+11.9 个点）、surprise（+6.7）、anger（+6.2）提高最多。fear 仍然是最弱的一类（0.595，74 张里错 30 张，其中 16 张判成 surprise）。
4. **参数对结果影响很小**：val 上有 4 组参数并列第一（area 或 area_conf，margin 0.2），按脚本规则取第一组。margin 0.1 只差 2 张图（0.8989），margin 0.3 低 1.1 个点；只按置信度选框（conf 规则）低 0.6 个点。和 YOLO 分类器都选 margin 0.1 不同，CLIP 选的 margin 0.2 正好是训练数据的裁法。
5. **代价是推理量**：3 个 ViT-B/16（每个约 86M 参数，权重文件各 345 MB），而 y11s-cls 是一个小模型。单人图上要准确率就用这一套；要实时多人脸，需要在准确率和速度之间权衡。实测速度见第 6 条：CLIP ×3 在 1660S 上 3 张脸只有约 6 FPS，单个 CLIP 约 15 FPS，YOLO11s 约 32 FPS。单个 CLIP 的两阶段结果见下面一节；把集成蒸馏成一个模型见“第九轮蒸馏学生”一节。
6. **demo 已能加载 CLIP（2026-12-04）**：`webcam_twostage_detcrop.py --classifier clip3`（3 个 CLIP 取平均）或 `clip`（单个，s2），默认仍是 `y11s`；也可以用 `--cls-weights` + `--cls-kind cnn` 指定其他导出模型。margin 默认用 val 上选出的值（y11s 0.1，CLIP 0.2）。`--image <图> --out <图>` 处理单张图片，`--bench N` 测每帧耗时。benchmark 和 demo 现在共用 `detcrop_common.Classifier`，改动后 y11s 两阶段 test 的 3068 行预测和原来逐行相同，CLIP ×3 的概率和存档相差小于 1e-6。GTX 1660 SUPER 上每帧（含检测、裁脸、分类、画框）：YOLO11s 1 张脸 21 ms / 3 张脸 31 ms，单个 CLIP 34 / 66 ms，CLIP ×3 73 / 157 ms（约 14 / 6 FPS）。

### 单个 CLIP（2026-12-05）

用 `clipb16_ft_s2`（37 个裁脸分类器里按 val 选出的单模型最佳，也是 demo `--classifier clip` 用的那个）单独跑一遍，协议不变。结果在 `benchmark_results/RAF-DB/two_stage_detcrop/rafdb_detcrop_m20_224_clipb16_ft_s2/`，已加进 `summary_table.md`。

- **test 0.9038，mean-class 0.8287**（val 0.8980）。比 CLIP ×3 低 0.9 个点（3068 张里差 27 张），mean-class 低 0.8 个点；val 上只差 3 张图。比原图分类主线高 3.4 个点，比 y11s 两阶段高 3.7 个点。
- 检测器的损失同样约 0.7 个点（官方框裁脸 0.9107）。裁脸数据上（选框正确时）这个模型是 test 0.9087。
- val 选出 area、det_conf 0.05、margin 0.2（和 area_conf 并列，取第一组）。单个模型对 margin 更敏感：margin 0.1 低 1.1 个点，0.3 低 1.6 个点（CLIP ×3 分别只低 0.2 和 1.1）。
- test 未检出 10 张；选中的框与官方框 IoU≥0.5 的比例是 95.7%。按类别：surprise 0.918、fear 0.608、disgust 0.681、happiness 0.969、sadness 0.895、anger 0.840、neutral 0.890。fear 比 CLIP ×3 多对 1 张，disgust、anger、neutral 各低约 2 个点。
- **速度和准确率的取舍**：1660S 上 3 张脸每帧 66 ms（约 15 FPS），CLIP ×3 是 157 ms（约 6 FPS），YOLO11s 是 31 ms（约 32 FPS）。单个 CLIP 用不到一半的时间，拿到了 CLIP ×3 相对 YOLO11s 提升（4.6 个点）里的约 80%，是实时多人脸更均衡的选择；只看准确率仍是 CLIP ×3。

### fear / disgust 按类偏置（2026-12-05，CLIP ×3）

起因是 fear / disgust 错误分析（`benchmark_results/RAF-DB/error_analysis/fear_disgust/README.md`）：两类都是 precision 高、recall 低。做法是预测改成 `argmax(log p + b)`，b 只在 fear 和 disgust 上非零，两阶段流程和参数都不变（area、conf 0.25、margin 0.2）。

```
# 1. val 存概率（--save-probs），test 先不跑
python benchmark_two_stage_detcrop.py --split val --classifier-kind cnn --classifier <3 个 CLIP> \
    --params-from <run>/val_summary.json --no-baseline --save-probs --output-dir <run>/class_bias
# 2. 只在 val 上选偏置，写出 val_selection.json
python select_class_bias.py select --probs <run>/class_bias/val_area_conf0.25_m0.20_probs.npz --out <run>/class_bias
# 3. test 存概率，再用选好的偏置算一次（test_result.json 已存在就拒绝再跑）
python benchmark_two_stage_detcrop.py --split test ...（同上）
python select_class_bias.py test --probs <run>/class_bias/test_area_conf0.25_m0.20_probs.npz --out <run>/class_bias
```

- **选择规则（先定好再看 val）**：fear、disgust 各取 0–3、步长 0.25；只保留 val accuracy 不低于不加偏置的组合，取 val mean-class 最高的。选出 **fear +2.25、disgust +0.75**。
- **val**：accuracy 0.9005 → 0.9013，mean-class 0.8158 → 0.8497；fear recall 0.43 → 0.64（precision 0.86 → 0.58），disgust recall 0.71 → 0.82。
- **test（只跑一次）**：

  | | accuracy | mean-class | fear recall / precision | disgust recall / precision |
  |---|---|---|---|---|
  | 不加偏置 | 0.9126 | 0.8369 | 0.595 / 0.917 | 0.700 / 0.778 |
  | 加偏置 | 0.9100 | 0.8698 | 0.838 / 0.574 | 0.800 / 0.703 |

  - 100 张图的预测变了：改对 36 张（fear 18、disgust 18），改错 44 张。改错的大多是别的类被判成 fear（anger 7、sadness 7、surprise 6）。其他类的准确率都略降，anger 降得最多（0.858 → 0.809）。
  - 彩色 fear 的 recall 从 0.325 升到 0.75（40 张），黑白 fear 0.91 → 0.94（34 张）。偏置补的主要是彩色 fear。
- **稳定性**：在 val 上 bootstrap 1000 次、每次按同样规则重选，选到 (2.25, 0.75) 的只有 9%。最常选到的是 (1.5, 0.5)，占 16%。fear 偏置的四分位是 1.25 / 1.5 / 2.25，disgust 是 0.5 / 0.75 / 1.5。方向是稳定的，具体数值不稳：val 只有 28 张 fear。按协议 test 只看了选出的这一组。
- **结论**：mean-class 在 val、test 上都提高约 3.3 个点，fear recall 提高很多，代价是总准确率在 test 上降 0.26 个点（8 张图），而且被判成 fear 的里面有四成是错的。默认不加偏置，作为可选的“均衡模式”。demo 用 `--class-bias fear=2.25,disgust=0.75` 打开。这组值只对 CLIP ×3 选过；别的分类器要在自己的 val 概率上重选。
- 结果在 `benchmark_results/RAF-DB/two_stage_detcrop/rafdb_detcrop_m20_224_clipb16_ft_x3/class_bias/`：`val_selection.json`、`val_grid.csv`（169 组的 val 指标）、`test_result.json`、`test_predictions_with_bias.csv`，以及 val / test 的概率 `*_probs.npz`。重新存概率时预测和原来逐张相同；y11s 也核对过，改动后 val 预测和置信度都不变。

### 第八轮配方放进完整两阶段（2026-12-05）

第八轮训练了 3 种针对 fear / disgust 的 CLIP 配方，每种 3 个 seed（见 `scripts/RAF-DB/cnn_baselines/README.md` 的“第八轮”）。按事先定好的规则，被采用的是 gray20（训练时所有类 20% 随机转灰度）和 logit adjustment（训练时按类别先验调整 logits）。两者各用 3 个 seed 取平均放进两阶段，检测器、选框规则、参数网格和协议都和上面一样：val 上扫 27 组参数，test 只跑一次。

| 分类器 | val acc | val mean-class | test acc | test mean-class | test fear（recall / precision） | test disgust（recall / precision） | test 官方框裁脸 | val 选出的参数 |
|---|---|---|---|---|---|---|---|---|
| CLIP ×3（对照） | 0.9005 | 0.8158 | 0.9126 | 0.8369 | 0.595 / 0.917 | 0.700 / 0.778 | 0.9198 | area, conf 0.25, margin 0.2 |
| **CLIP gray20 ×3** | **0.9070** | 0.8312 | **0.9126** | 0.8424 | 0.622 / 0.868 | 0.694 / 0.828 | 0.9185 | area, conf 0.25, margin 0.2 |
| CLIP logit adjustment ×3 | 0.9013 | 0.8395 | 0.9071 | 0.8530 | 0.689 / 0.750 | 0.706 / 0.724 | 0.9120 | area_conf, conf 0.05, margin 0.2 |
| CLIP ×3 + 按类偏置（上一节） | — | — | 0.9100 | 0.8698 | 0.838 / 0.574 | 0.800 / 0.703 | — | fear +2.25, disgust +0.75 |

- **gray20 ×3 是 val 上最好的两阶段方案**，按协议成为推荐方案：val 比 CLIP ×3 高 0.65 个点；test accuracy 相同（0.9126），mean-class +0.55 个点，fear recall +2.7 个点，disgust precision +5 个点。推理量和 CLIP ×3 一样。val 上有 4 组参数并列 0.9070，按脚本规则取第一组。
- **logit adjustment ×3 更均衡，但不如推理时加偏置**：mean-class 0.8530，accuracy 低 0.55 个点。CLIP ×3 加按类偏置是 mean-class 0.8698 / accuracy 0.9100，两项都更好，而且不用重新训练。所以“均衡模式”仍用偏置；logit adjustment 的模型只作记录。
- demo 新增 `--classifier clip3gray`（gray20 的 3 个 CLIP）。按类偏置的数值只在 CLIP ×3 上选过，gray20 ×3 没有选过。
- 结果在 `benchmark_results/RAF-DB/two_stage_detcrop/rafdb_detcrop_m20_224_clipb16_ftgray20_x3/` 和 `..._clipb16_ftla_x3/`，已加进 `summary_table.md`。命令和 CLIP ×3 相同，只是 `--classifier` 换成 `rafdb_detcrop_m20_224_clipb16_ftgray20_s{0,1,2}_best.pt`（或 `ftla`）。

### 第九轮蒸馏学生放进完整两阶段（2026-12-06）

第九轮把 gray20 ×3 当老师，蒸馏成 3 种单个模型，每种 3 个 seed（见 `scripts/RAF-DB/cnn_baselines/README.md` 的“第九轮”）。三种学生在裁脸 val 上都高于各自的非蒸馏基线，按事先定的方式，每种按裁脸 val 选 1 个放进两阶段：`clipb16_kd_s0`、`cnxt22k_kd_s2`、`mnv3l_kd_s2`。检测器、选框规则、27 组参数网格和协议都不变：val 选参数，test 只跑一次。

| 分类器 | val acc | val mean-class | test acc | test mean-class | test fear（recall / precision） | test disgust（recall / precision） | test 官方框裁脸 | 1660S 每帧：1 / 3 张脸 |
|---|---|---|---|---|---|---|---|---|
| CLIP gray20 ×3（推荐，老师） | **0.9070** | 0.8312 | 0.9126 | 0.8424 | 0.622 / 0.868 | 0.694 / 0.828 | 0.9185 | 72 / 155 ms |
| **CLIP 蒸馏学生** | 0.8997 | 0.8157 | **0.9166** | **0.8467** | 0.635 / 0.855 | 0.706 / 0.813 | 0.9195 | 33 / 65 ms |
| 单个 CLIP（`clipb16_ft_s2`，之前的单模型方案） | 0.8980 | 0.8146 | 0.9038 | 0.8287 | 0.608 / 0.900 | 0.681 / 0.747 | 0.9107 | 33 / 66 ms |
| **ConvNeXt-T 22k 蒸馏学生** | 0.8915 | 0.8100 | 0.8990 | 0.8235 | 0.595 / 0.772 | 0.694 / 0.760 | 0.9048 | 23 / 38 ms |
| MobileNetV3-L 蒸馏学生 | 0.8507 | 0.7374 | 0.8618 | 0.7492 | 0.446 / 0.892 | 0.537 / 0.705 | 0.8628 | 24 / 34 ms |
| YOLO11s（默认） | 0.8564 | 0.7660 | 0.8664 | 0.7807 | 0.568 / 0.808 | 0.581 / 0.715 | 0.8726 | 21 / 30 ms |

每帧耗时是 demo `--bench 30` 在同一次会话里测的（含检测、裁脸、分类、画框；`single1.jpg` 1 张脸、`mosaic4.jpg` 3 张脸）。

- **推荐方案不变，仍是 gray20 ×3**：CLIP 学生的两阶段 val 低 0.73 个点（9 张图）。它的 test 比老师高 0.4 个点（3068 张里多对 12 张），但按协议不能用 test 推翻 val 的选择。
- **单模型方案换成 CLIP 学生**：推理量和单个 CLIP 完全一样，val 高 0.17 个点、test 高 1.3 个点、mean-class 高 1.8 个点，fear / disgust 的 recall 和 precision 都不差。3 张脸每帧 65 ms（约 15 FPS），不到 gray20 ×3 的一半时间。demo 用 `--classifier clipkd`。
- **ConvNeXt-T 学生是新的中间档**：test 0.899，比 YOLO11s 高 3.3 个点（val 高 3.5 个点）；3 张脸每帧 38 ms（约 26 FPS），比 YOLO11s 只慢约 8 ms。要实时又想要准确率时用它，demo 用 `--classifier cnxtkd`。
- **MobileNetV3-L 学生不如 YOLO11s**：val、test 都低约 0.5 个点，速度也不更快。蒸馏让它提高了，但起点太低。demo 保留 `--classifier mnv3kd` 只作对照。
- ConvNeXt-T、MobileNetV3-L 学生在 val 上选出 margin 0.1（和 YOLO 分类器一样），CLIP 学生选 0.2（和其他 CLIP 一样）。ConvNeXt-T 有 2 组参数并列、MobileNetV3-L 有 3 组，按脚本规则取第一组。
- 结果在 `benchmark_results/RAF-DB/two_stage_detcrop/rafdb_detcrop_m20_224_{clipb16_kd_s0,cnxt22k_kd_s2,mnv3l_kd_s2}/`，已加进 `summary_table.md` 和 `summary_table.json`（这次也补上了第八轮的两行）。命令和单个 CLIP 相同，只是 `--classifier` 换成对应的 best.pt。

**环境**：两阶段评测要用 `yolo`（ultralytics 8.4.13、torch 2.6.0+cu124），它能逐张复现 2026-11-05 的结果。base 环境（ultralytics 8.4.31、torch 2.9.1）给出的检测框有细微差别，同一个 y11s 的 val 会从 0.8564 变成 0.8622，跨环境的数字不能直接比较。

## 已知参照（val）

旧的裁脸分类器（训练时用官方框裁成 100px）换成检测器裁的脸以后，val 只有 0.795–0.799。用官方框按新裁法裁也只有 0.797。这说明：**训练时的裁法和推理时不一致，会直接损失 6 个点左右**。这也正是这次要重新生成数据、重新训练的原因。
