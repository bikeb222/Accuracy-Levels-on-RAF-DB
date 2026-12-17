# 非 YOLO 对照重跑：EfficientFace / MobileNetV3（2026-11-05）

## 为什么重跑

- **EfficientFace**：旧结果 0.714 是**从随机初始化开始训练 30 个 epoch** 得到的（旧配置里 `pretrained_checkpoint` 为空）。论文用 MS-Celeb-1M 预训练，RAF-DB 上约 88%。YOLO 分类器都用了 ImageNet 预训练，所以旧的对比不公平。
- **MobileNetV3**：本机只有 debug checkpoint（32 张图、2 个 epoch）；正式训练的权重丢了，日志里的 75.4% 无法用统一 benchmark 复核。

## 怎么保证公平

- **数据**：和 YOLO 裁脸分类器用**同一份数据** `rafdb_detcrop_m20_224`（WiderFace 检测器裁脸，224，统一划分 v1），Colab 上用的也是同一个 zip。和 YOLO 结果比较时，唯一的差别是模型和训练配方。
- **初始化**：所有模型都用预训练权重。
  - EfficientFace：从 ImageNet ShuffleNetV2 x1.0 按名字和形状加载，348 个张量里加载了 324 个。没加载的是 conv1（通道数 29 对 24）、stage2 第一个 block，以及 EfficientFace 独有的局部分支和 modulator。论文用的是 MS-Celeb-1M 预训练，但官方仓库只公开了 MS-Celeb 的 ResNet-18/50 和已在 RAF-DB 上训练好的 EfficientFace，没有公开 MS-Celeb 预训练的 EfficientFace，所以 `ef_msceleb_s0` 默认不跑。官方在 RAF-DB 上训练好的模型（88.36%）可以直接下载来评测。
  - MobileNetV3 large/small：用 torchvision 的 ImageNet 权重。
- **配方**：两种模型用同一套。batch 256，AdamW，lr 1e-3，wd 0.05，3 个 epoch warmup 后 cosine，label smoothing 0.1，最多 100 epoch，patience 20，按 val accuracy 选 best。数据增强是随机裁剪缩放、翻转、±10° 旋转、颜色抖动和 RandomErasing。
- **评测**：本机 `eval_cnn_baselines.py`。模型之间按 val 选；test 每个模型只跑一次，并和 6 个 YOLO 裁脸分类器放进同一张表。

## 文件

| 文件 | 作用 |
|---|---|
| `cnn_models.py` | EfficientFace（旧实现的单文件移植，旧 checkpoint 能 strict 加载，已验证）、MobileNetV3、EfficientNet-B0、ResNet-50、ConvNeXt-T/S（含 ImageNet-22k 权重）、各种初始化方式、导出权重的加载 |
| `colab/colab_train_cnn_baselines.py` + `.ipynb` | Colab 批量训练：自动续训，已完成的任务跳过，导出到 `export/` |
| `eval_cnn_baselines.py` | 本机评测 val/test，CNN 和 YOLO 放在一张表里 |
| `ensemble_eval.py` | 本机导出每个模型的 softmax 概率（原图 + 水平翻转），做集成和翻转 TTA，按 val 选方案 |

## Colab 步骤（L4）

1. 在 Colab 左侧文件面板新建 `/content/rafdb_cnn/`，上传以下文件，等上传进度条走完：
   - `dataset/RAF-DB/cnn_baselines/colab_upload/` 里的 `colab_train_cnn_baselines.py` 和 `cnn_models.py`；
   - `dataset/RAF-DB/two_stage_detcrop/colab_upload/rafdb_detcrop_m20_224.zip`，和 YOLO 用的是同一个文件，205412523 字节；
2. 运行：`!python /content/rafdb_cnn/colab_train_cnn_baselines.py`。也可以打开 notebook，选好运行时后全部运行。
3. 每跑完一个任务，就打包并下载 `export.zip`，解压到整理包的 `runs/RAF-DB/colab_cnn_export/`。
4. 在本机评测：
   ```bash
   python scripts/RAF-DB/cnn_baselines/eval_cnn_baselines.py --export-dir runs/RAF-DB/colab_cnn_export/export
   ```
   结果写在 `benchmark_results/RAF-DB/cnn_baselines/summary_table.md`。

默认任务：第一轮 `ef_in1k_s0`、`mnv3l_s0`、`mnv3s_s0`（base 配方），第二轮 `ef_in1k_aug_s0`、`mnv3l_aug_s0`、`mnv3s_aug_s0`（aug 配方）。可选任务：`mnv3l_aug_s1/s2`、`ef_in1k_s1/s2`、`mnv3l_s1/s2`、`ef_msceleb_s0`（需要自己拿到权重文件），用 `--runs` 指定。

**batch 的选择**：在 batch 256、开 AMP 时，本机实测的显存峰值是 EfficientFace 3.2 GB、MobileNetV3-L 5.6 GB、MobileNetV3-S 2.2 GB。L4 的 22 GB 远远够用，显存不是限制。batch 没有再加大，是因为 train 只有 11045 张，batch 256 时每个 epoch 只有 43 步；batch 再大，更新步数太少，泛化会变差。想试更大的 batch 可以加 `--batch 512`，lr 会按线性缩放自动调整。

耗时只能粗估：L4 上每个任务约 20–40 分钟，默认 3 个任务合计约 1.5–2.5 小时。

## 已在本机验证（1660S，小子集）

- 训练、跳过已完成任务、断线续训、导出都走通了；指定 `ef_msceleb_s0` 但没有权重文件时，会跳过并给出提示。
- `eval_cnn_baselines.py` 用这个评测流程重算 YOLO 的 val，结果和 Ultralytics 训练时记录的一致（y11s 0.8491 对 0.8499，v8n_s2 0.8287 对 0.8287）。
- 顺带算出的 YOLO **裁脸分类** test（选框正确时）：y11s 0.8602，v8n 三个 seed 0.823–0.847。

## 结果（2026-11-05，L4，默认配方，每个模型 1 个 seed）

导出在 `runs/RAF-DB/colab_cnn_export/export/`，评测结果在 `benchmark_results/RAF-DB/cnn_baselines/`（`summary_table.md`、`summary.json` 和逐张预测）。表里的数据全部相同，都是检测器裁脸、224、统一划分 v1；test 每个模型只跑一次。

| 模型 | 参数量 | val acc | val mean-class | test acc | test mean-class |
|---|---|---|---|---|---|
| YOLO y11s（参照，val 最好） | — | 0.8491 | 0.7583 | 0.8602 | 0.7722 |
| YOLO v8n 三个 seed（参照） | — | 0.825–0.829 | 0.716–0.723 | 0.823–0.847 | 0.726–0.753 |
| **MobileNetV3-L** | 4.2M | **0.8010** | 0.7075 | **0.8198** | 0.7380 |
| EfficientFace（ImageNet 初始化） | 1.3M | 0.7855 | 0.6682 | 0.7855 | 0.6732 |
| MobileNetV3-S | 1.5M | 0.7798 | 0.6557 | 0.7947 | 0.6723 |

本机重算的 val 和 Colab 训练时记录的值差 0.1–0.2 个点（例如 MobileNetV3-L：0.8010 对 0.8026），来自 AMP 和图片解码的细微差异。

**结论**
1. 补上预训练以后，两种模型都比旧结果好：EfficientFace 从 0.714 提高到 0.786，MobileNetV3 从旧日志里的 0.754 提高到 0.820。不过旧结果用的数据不同（官方框裁脸），这里只能看大致方向。
2. **两者仍然低于 YOLO 分类器**：MobileNetV3-L 比 y11s 低 4 个点；参数量和 v8n 相近的 MobileNetV3-S、EfficientFace，比 v8n 低 3–5 个点。
3. **过拟合严重**：训练集准确率约 0.99，val 只有 0.78–0.80，最好的 epoch 都出现得比较早（MobileNetV3-L 在第 25 个 epoch）。所以差距很可能主要来自训练配方，比如 Ultralytics 默认的增强更强，而不完全是模型结构的问题。这一点还没验证。
4. 每个模型只跑了 1 个 seed。v8n 不同 seed 之间就差 1–2 个点，所以 EfficientFace 和 MobileNetV3-S 之间的差距不能当真。

## 第二轮结果：加强配方 `aug`（2026-11-05，L4）

配方：batch 128，lr 7e-4，RandAugment(2, 9)，随机裁剪缩放范围 0.6–1.0，RandomErasing 0.4，每个 batch 以 0.5 的概率做 mixup(α=0.2) 或 cutmix(α=1.0)，权重 EMA（decay 0.999），最多 150 epoch，patience 30。改用 batch 128 不是因为显存，而是为了让每个 epoch 的更新步数翻倍（43 → 86）。L4 上每个任务实际用时 14–23 分钟。

导出和第一轮放在同一个 `export/` 文件夹（第二轮的原始 zip 核对后已于 2026-12-04 移到回收站），`summary.json` 已合并 6 个任务。评测表是 `benchmark_results/RAF-DB/cnn_baselines/summary_table.md`，含全部 6 个 CNN 和 6 个 YOLO。

| 模型 | 配方 | best epoch | 该 epoch 的 train acc | val acc | val mean-class | test acc | test mean-class |
|---|---|---|---|---|---|---|---|
| YOLO y11s（参照） | Ultralytics 默认 | — | — | 0.8491 | 0.7583 | 0.8602 | 0.7722 |
| YOLO y11n / v8s（参照） | Ultralytics 默认 | — | — | 0.8336 / 0.8385 | 0.746 / 0.742 | 0.8488 / 0.8413 | 0.762 / 0.749 |
| **MobileNetV3-L** | aug | 35 | 0.832 | **0.8434** | 0.7350 | **0.8488** | 0.7406 |
| MobileNetV3-L | base | 25 | 0.977 | 0.8010 | 0.7075 | 0.8198 | 0.7380 |
| EfficientFace | aug | 92 | 0.787 | 0.8091 | 0.6953 | 0.8302 | 0.7342 |
| EfficientFace | base | 78 | 0.966 | 0.7855 | 0.6682 | 0.7855 | 0.6732 |
| MobileNetV3-S | aug | 60 | 0.803 | 0.8010 | 0.6938 | 0.8165 | 0.7058 |
| MobileNetV3-S | base | 38 | 0.984 | 0.7798 | 0.6557 | 0.7947 | 0.6723 |

（aug 的 train acc 是在增强和 mixup/cutmix 之后的训练图上算的，本来就会偏低，只用来看过拟合有没有缓解。）

**结论**
1. **配方确实是第一轮差距的主要原因**：三个模型 val 提高 2.1–4.2 个点，test 提高 2.2–4.5 个点；train 和 val 的差距从 18–20 个点缩小到 0–2 个点。
2. **MobileNetV3-L（aug）追上了大部分 YOLO**：val 0.8434 排在所有裁脸分类器的第 2，test 0.8488 和 y11n 持平、高于 v8s。和 y11s 比仍低 0.6 个点（val）、1.1 个点（test）。差距主要在 anger（0.70 对 0.81）和 fear/disgust，所以 mean-class 差得更多（test 0.741 对 0.772）。
3. EfficientFace（aug）test 0.830，落在 v8n 三个 seed 的范围内（0.823–0.847）；MobileNetV3-S 略低。
4. 仍然是每个模型 1 个 seed，1 个点以内的差别不能当真。按 val 选，**裁脸分类最好的仍是 YOLO y11s**。

## 第三轮：通宵无人值守（`colab/colab_overnight_seeds.py`）

**推荐放在 Google Drive 上跑**：
1. 把 `dataset/RAF-DB/cnn_baselines/drive_upload_RAF-DB/` 里的 6 个文件上传到 `MyDrive/RAF-DB/`：4 个 `.py`、数据 zip 和 `colab_overnight_seeds.ipynb`。
2. 打开这个 notebook，挂载 Drive 后运行 `%run /content/drive/MyDrive/RAF-DB/colab_overnight_seeds.py`。

数据会解压到 VM 本地盘，训练过程和结果都写在 Drive 上：CNN 在 `RAF-DB/cnn/`，YOLO 在 `RAF-DB/yolo_detcrop/`。断线后再运行同一条命令就会续训，已完成的任务会跳过。不挂 Drive 时，文件放在 `/content/rafdb_cnn/`，每组跑完会自动打包，并通过浏览器下载 export/。

| 组 | 任务 | 目的 | 下载的 zip |
|---|---|---|---|
| 1 | `mnv3l_aug_s1`、`mnv3l_aug_s2` | MobileNetV3-L 的 seed 波动 | `export_1_cnn_seeds.zip` |
| 2 | `y11s_s1`、`y11s_s2`（YOLO 裁脸分类） | y11s 的 seed 波动；和第 1 组一起看两者的差距是否稳定 | `export_2_yolo_seeds.zip` |
| 3 | `effb0_aug_s0`、`cnxt_augft_s0`、`r50_augft_s0` | 更大的 CNN：EfficientNet-B0、ConvNeXt-Tiny、ResNet-50（ImageNet 预训练） | `export_3_cnn_big.zip` |
| 4 | `y11m_s0`（YOLO 裁脸分类） | 更大的 YOLO | `export_4_yolo_m.zip` |

- ResNet-50 和 ConvNeXt 用 `aug_ft` 配方：和 aug 相同，只是 lr 改成 2e-4。参数多的模型微调时 lr 要小一些；这个值没有经过搜索。
- **NaN 自动回退**：AMP fp16 下训练 loss 一出现 NaN，就停止当前 epoch，不覆盖 last.pt，然后从上一个 last.pt 改用 fp32 续训。任务文件夹里会留下 `AMP_DISABLED` 标记，之后断线续训也一直用 fp32；导出的 config.json 会记录 `amp_fallback_fp32: true`。如果 fp32 下仍然出现 NaN，就停止这个任务。
  - 起因：本机 GTX 1660S 跑 ResNet-50 和 EfficientNet-B0 时间歇性出现 NaN。查到是 cuDNN 的 fp16 1×1 stride-2 卷积输出了 NaN；同一层用 fp32 算，最大绝对值只有 94，不是溢出，关掉 cuDNN 或改用 channels_last 都正常。
  - 前两轮在 L4 上没遇到过这个问题。加上回退是为了防止通宵白跑。
- 本机测试过（1660S，每个任务 1–3 个 epoch、128 张图），以下都正常：
  - 4 组依次运行；
  - 从 zip 解压到本地盘并核对张数；
  - 重新运行时跳过已完成的任务；
  - 注入 NaN 后回退到 fp32 续训，history 保持连续；
  - 评测脚本能加载 3 种新模型。
- 自动下载（不挂 Drive 的模式）至今没有在 Colab 上验证过；Drive 模式已经实际跑通（见下）。

## 第三轮结果（2026-11-06 通宵，L4，Drive 模式）

9 个任务全部完成，没有一个触发 NaN 回退（5 个 CNN 的 config.json 都是 `amp_used: true`、`amp_fallback_fp32: false`）。从 00:32 跑到 06:37，共约 6 小时 5 分钟：CNN 5 个任务共 1.9 小时，YOLO 3 个任务共 4.2 小时。

- 导出文件已合并进 `runs/RAF-DB/colab_cnn_export/export/`（`summary.json` 共 11 个任务）和 `runs/RAF-DB/colab_detcrop_export/export/`（9 个任务）。新任务在 summary 里带 `"round": "overnight_r3"`。
- Drive 上的原始文件夹整体移到 `runs/RAF-DB/colab_cnn_export/drive_round3_overnight/` 和 `runs/RAF-DB/colab_detcrop_export/drive_round3_overnight/`。2026-12-04 清理：`runs/*/last.pt`（只用于续训）和与 export 重复的 `best.pt` 已移到回收站，文件夹里只留 config、history、DONE.json 和训练曲线；best.pt 在 export 里。
- 评测表已重跑：`benchmark_results/RAF-DB/cnn_baselines/summary_table.md`，共 11 个 CNN 和 9 个 YOLO。

| 模型 | 配方 | seed | best epoch / 共跑 | val acc | val mean-class | test acc | test mean-class |
|---|---|---|---|---|---|---|---|
| **ResNet-50** | aug_ft | 0 | 31 / 62 | **0.8581** | **0.7794** | **0.8726** | 0.7857 |
| ConvNeXt-Tiny | aug_ft | 0 | 24 / 55 | 0.8573 | 0.7645 | 0.8680 | 0.7782 |
| YOLO y11s | 默认 | 0 / 1 / 2 | 91 / 132 / 176 | 0.8491 / 0.8475 / 0.8450 | 0.758 / 0.767 / 0.747 | 0.8602 / 0.8696 / 0.8696 | 0.772 / 0.792 / 0.784 |
| YOLO y11s **3 seed 均值** | | | | **0.8472**（±0.002） | 0.757 | **0.8665**（±0.005） | 0.783 |
| YOLO y11m | 默认 | 0 | 91 / 141 | 0.8458 | 0.7578 | 0.8719 | 0.7906 |
| MobileNetV3-L | aug | 0 / 1 / 2 | 35 / 33 / 75 | 0.8434 / 0.8393 / 0.8377 | 0.735 / 0.740 / 0.735 | 0.8488 / 0.8475 / 0.8537 | 0.741 / 0.754 / 0.760 |
| MobileNetV3-L **3 seed 均值** | | | | **0.8401**（±0.003） | 0.737 | **0.8500**（±0.003） | 0.752 |
| EfficientNet-B0 | aug | 0 | 18 / 49 | 0.8344 | 0.7241 | 0.8471 | 0.7350 |

（± 是 3 个 seed 的最大值与最小值之差的一半。）

各类 test 准确率（surprise / fear / disgust / happiness / sadness / anger / neutral）：

| 模型 | sur | fear | dis | hap | sad | ang | neu |
|---|---|---|---|---|---|---|---|
| ResNet-50 aug_ft | 0.90 | 0.54 | **0.59** | 0.95 | 0.85 | 0.81 | 0.87 |
| ConvNeXt-T aug_ft | 0.88 | 0.57 | 0.53 | 0.95 | 0.87 | 0.80 | 0.84 |
| y11s s0 / s1 / s2 | 0.86–0.89 | 0.55–0.61 | 0.53–0.55 | 0.93–0.94 | 0.86–0.87 | 0.80–0.83 | 0.85–0.87 |
| y11m | 0.90 | 0.57 | 0.57 | 0.93 | 0.87 | 0.82 | 0.87 |
| MobileNetV3-L aug s0 | 0.87 | 0.50 | 0.49 | 0.94 | 0.83 | 0.70 | 0.85 |

**结论**
1. **y11s 和 MobileNetV3-L 的差距是稳定的**：两者各 3 个 seed，seed 之间的波动只有 0.2–0.5 个点，而均值相差 val 0.7、test 1.65 个点，三个 seed 两两比较都是 y11s 高。差距主要在 anger（约 0.81 对 0.70）。
2. **按 val 选，裁脸分类的第一名换成了 ResNet-50（aug_ft）**：val 0.8581，比 y11s 三个 seed 中最好的一个高 0.9 个点，比 y11s 均值高 1.1 个点；ConvNeXt-Tiny 0.8573 紧随其后。test 上 ResNet-50 0.8726 也是最高，但和 y11m（0.8719）、y11s s1/s2（0.8696）只差 0.3 个点以内。
3. 需要注意：ResNet-50 和 ConvNeXt 各只有 1 个 seed，aug_ft 的 lr 也没有搜索过；val 只有 1226 张，1 个点约等于 12 张图。目前可以说"大 CNN 至少和 YOLO 裁脸分类一样好、val 上略好"，要确认是否稳定领先，还需要 ResNet-50 / ConvNeXt 再跑 2 个 seed。
4. y11m 比 y11s 大很多，但 val 0.8458 落在 y11s 三个 seed 的范围下方，test 0.8719 稍高，总体看不出明显提升，性价比不如 y11s。
5. EfficientNet-B0（aug）val 0.8344，略低于 MobileNetV3-L，第 18 个 epoch 就到最好，之后 30 个 epoch 没再提高。
6. 两个大 CNN 都在第 24–31 个 epoch 到最好，之后再跑 30 个 epoch 没有提高，aug_ft 的 150 epoch 上限远远用不到。

## 第四轮：ResNet-50 / ConvNeXt-T 补 seed（第 5 组，2026-11-06 已完成）

驱动脚本新增第 5 组：`r50_augft_s1`、`cnxt_augft_s1`、`r50_augft_s2`、`cnxt_augft_s2`。按 seed 交错排列，这样中途停下时两个模型都已有新的 seed。按第三轮的实测（ResNet-50 28 分钟，ConvNeXt 33 分钟），L4 上约 2 小时。

1. 把 `dataset/RAF-DB/cnn_baselines/drive_upload_RAF-DB/` 里更新过的 3 个文件覆盖上传到 `MyDrive/RAF-DB/`：`colab_overnight_seeds.py`、`colab_train_cnn_baselines.py`、`colab_overnight_seeds.ipynb`。数据 zip 和其余脚本不用重新上传。
2. notebook 里的训练单元格已经改成 `%run {ROOT}/colab_overnight_seeds.py --steps 5 --disconnect-after 10`，按顺序运行即可。
3. 跑完后下载 `MyDrive/RAF-DB/cnn/export/`。

已在本机测试过（1660S，每个任务 1 个 epoch、128 张图）：4 个任务都能训练、导出和打包，不同 seed 的结果不同。

### 第四轮结果（L4，09:08–11:58，约 2 小时 50 分钟）

4 个任务全部完成，都没有触发 NaN 回退。比预估的 2 小时长，主要是 `cnxt_augft_s1` 到第 69 个 epoch 才达到最好，一共跑了 100 个 epoch（61 分钟）。

- 导出已合并进 `runs/RAF-DB/colab_cnn_export/export/`，`summary.json` 共 15 个任务，新任务带 `"round": "seeds_r4"`。
- 4 个新任务的训练文件夹在 `runs/RAF-DB/colab_cnn_export/drive_round4_seeds/runs/`（其中的 last.pt 和重复的 best.pt 已于 2026-12-04 移到回收站）。
- 这次下载的 `cnn/` 里还带着第三轮的 5 个任务。逐个文件核对 MD5，和 `drive_round3_overnight/` 里的完全相同，所以这份重复的副本已移到回收站。
- 评测表已重跑：`benchmark_results/RAF-DB/cnn_baselines/summary_table.md`，共 15 个 CNN 和 9 个 YOLO。

| 模型（各 3 个 seed） | val acc 均值（最低–最高） | val mean-class | test acc 均值（最低–最高） | test mean-class |
|---|---|---|---|---|
| **ConvNeXt-Tiny aug_ft** | **0.8660**（0.8573–0.8711） | **0.771** | **0.8755**（0.8680–0.8814） | **0.788** |
| ResNet-50 aug_ft | 0.8529（0.8434–0.8581） | 0.759 | 0.8654（0.8589–0.8726） | 0.776 |
| YOLO y11s | 0.8472（0.8450–0.8491） | 0.757 | 0.8665（0.8602–0.8696） | 0.783 |
| MobileNetV3-L aug | 0.8401（0.8377–0.8434） | 0.737 | 0.8500（0.8475–0.8537） | 0.752 |

各 seed 的单独结果：

| 模型 | seed | best epoch / 共跑 | val acc | test acc | test mean-class |
|---|---|---|---|---|---|
| ConvNeXt-T | 0 / 1 / 2 | 24/55，69/100，40/71 | 0.8573 / **0.8711** / 0.8695 | 0.8680 / **0.8814** / 0.8771 | 0.778 / 0.795 / 0.790 |
| ResNet-50 | 0 / 1 / 2 | 31/62，50/81，36/67 | 0.8581 / 0.8573 / 0.8434 | 0.8726 / 0.8647 / 0.8589 | 0.786 / 0.779 / 0.763 |

**结论**
1. **ConvNeXt-Tiny 是目前裁脸分类最好的模型，而且领先是稳定的**。val 上 3 个 seed 中最差的（0.8573）也高于 y11s 3 个 seed 中最好的（0.8491）；均值高 1.9 个点（val）、0.9 个点（test）。按 val 选出的单个最佳模型是 `cnxt_augft_s1`：val 0.8711，test 0.8814，test mean-class 0.795。
2. **ResNet-50 实际上和 y11s 持平**。第三轮的 seed 0 是 3 个 seed 里最好的一次；seed 2 的 val 只有 0.8434，低于全部 y11s。3 个 seed 的均值是 val 高 0.6 个点、test 低 0.1 个点，seed 之间的波动（1.5 个点）比和 y11s 的差距还大。
3. 第三轮结论 3 说"要确认是否稳定领先还需补 seed"，现在已经确认：ConvNeXt 稳定领先，ResNet-50 不领先。第三轮结论 6 说"大 CNN 在第 24–31 个 epoch 就到最好"，补 seed 后不再成立：ConvNeXt 的 best epoch 在 24–69 之间，ResNet-50 在 31–50 之间。所以 patience 30 仍然有必要。
4. 各类 test 准确率上，ConvNeXt 和 y11s 差不多，只在 surprise（0.88–0.92 对 0.86–0.89）和 happiness（0.95–0.96 对 0.93–0.94）上略高；fear 和 disgust 仍是最差的两类，ConvNeXt 和 y11s 在这两类上都只有 0.53–0.61。

## 集成 + 水平翻转 TTA（2026-11-06，本机，不训练）

> 本节是第四轮之后（24 个模型）的结果。之后每轮加入新模型都重算了集成，最新结果见文末"第七轮结果"一节（37 个模型）。

```
python scripts/RAF-DB/cnn_baselines/ensemble_eval.py               # 导出概率（已存在就跳过）并计算集成
python scripts/RAF-DB/cnn_baselines/ensemble_eval.py --skip-dump   # 只重算集成
```

- 对 24 个模型（15 个 CNN、9 个 YOLO）在 val 和 test 上各推理一遍原图和水平翻转图，softmax 概率存在 `benchmark_results/RAF-DB/cnn_baselines/probs/`（共 5.6 MB）。不翻转时每个模型的 accuracy 和 `eval_cnn_baselines.py` 的结果完全一致，说明导出没有问题。
- 集成就是把概率取平均；翻转 TTA 是把原图和翻转图的概率取平均。
- 候选方案有三类：每个单模型、事先定好的 8 种组合（同一模型的 3 个 seed、ConvNeXt + ResNet-50、ConvNeXt + y11s 等），以及在 val 上做贪心前向选择（每轮加入使 val acc 最高的模型）。每种方案都分别算不翻转和翻转。
- 全部按 val accuracy 排序，test 只用来报告。结果在 `benchmark_results/RAF-DB/cnn_baselines/ensemble/`（`summary_table.md`、`summary.json`，以及选中方案在 test 上的逐图预测）。

| 方案 | 翻转 TTA | val acc | val mean-class | test acc | test mean-class |
|---|---|---|---|---|---|
| **贪心选择：cnxt_s1 + cnxt_s2 + mnv3l_aug_s1**（按 val 选中） | 否 | **0.8809** | 0.7836 | 0.8889 | 0.7993 |
| ConvNeXt ×3 + ResNet-50 ×3 | 是 | 0.8801 | 0.7854 | 0.8924 | 0.8064 |
| 贪心选择：cnxt_s1 + r50_s1 | 是 | 0.8785 | 0.7884 | 0.8902 | 0.8091 |
| ConvNeXt-T ×3 seed | 否 / 是 | 0.8785 / 0.8785 | 0.779 / 0.783 | 0.8859 / 0.8872 | 0.803 / 0.803 |
| ConvNeXt ×3 + y11s ×3 | 是 | 0.8736 | 0.7805 | 0.8967 | 0.8140 |
| ConvNeXt ×3 + R50 ×3 + y11s ×3 + y11m | 是 | 0.8711 | 0.7767 | **0.8990** | **0.8154** |
| 单模型最佳 cnxt_augft_s1（对照） | 否 | 0.8711 | 0.7817 | 0.8814 | 0.7953 |
| y11s ×3 seed | 是 | 0.8548 | 0.7679 | 0.8791 | 0.7963 |

**结论**
1. **集成稳定地带来约 1 个点**：按 val 选中的方案 val 0.8809、test 0.8889，比最好的单模型（val 0.8711、test 0.8814）分别高 1.0 和 0.75 个点。val 排前 6 的方案在 test 上都在 0.886–0.892 之间，所以不论选哪一个，提升都差不多。
2. 按 val 选中的是贪心选择的结果。它和事先定好的"ConvNeXt ×3 + ResNet-50 ×3 + 翻转"在 val 上只差 1 张图（0.8809 对 0.8801），可以看作并列。贪心选择本身就是在 val 上挑的，所以它的 val 分数偏乐观；要部署的话，固定组合更稳妥。这一点是根据方法本身判断的，不是看 test 才这样说。
3. **翻转 TTA 在 val 上看不出作用**：24 个模型里 12 个变好、11 个变差，平均 +0.01 个点。test 上则 22 个变好，平均 +0.55 个点。按协议只能看 val，所以不能说翻转一定有用；它不会明显变差，可以作为可选项。
4. 把 YOLO 加进集成，在 val 上没有帮助（ConvNeXt ×3 + y11s ×3 的 val 低于 ConvNeXt ×3 单独集成），但 test 和 mean-class 是所有方案里最高的一批。这说明 val 只有 1226 张时，0.5 个点以内的差别很难区分。
5. 和论文对比时要注意：论文里 RAF-DB 的最好成绩约 90–92%，但用的是官方对齐人脸、12271 张全部用于训练，而且常在 test 上挑 epoch。我们集成后 test 约 0.89，数字上只差 1–3 个点；但两边条件不同，不能直接比。

## 第五轮：ImageNet-22k 预训练的 ConvNeXt（第 6 组，2026-11-06 已完成）

前几轮的结论是 ConvNeXt-T 最强、集成能再加 1 个点。这一轮看换更好的预训练权重或者更大的模型，单模型还能不能再往上走。配方不变，都是 `aug_ft`。

| 任务 | 模型 | 预训练 | 参数量 | 想回答的问题 |
|---|---|---|---|---|
| `cnxt22k_augft_s0` | ConvNeXt-T | ImageNet-22k→1k | 27.8M | 只换权重（结构和 `cnxt_augft` 完全相同）能涨多少 |
| `cnxts22k_augft_s0` | ConvNeXt-S | ImageNet-22k→1k | 49.5M | 22k 权重加更大的模型 |
| `cnxts_augft_s0` | ConvNeXt-S | ImageNet-1k（torchvision） | 49.5M | 和上一行对照，分清提升来自 22k 权重还是模型变大 |
| `cnxt22k_augft_s1`、`_s2` | ConvNeXt-T | ImageNet-22k→1k | 27.8M | 补 seed，和 `cnxt_augft` 的 3 个 seed 平均比 |

- 按优先级排序：最想知道的两个排在最前，中途停下也先有它们的结果。
- 粗估耗时（L4）：ConvNeXt-T 按第四轮实测每个 33–60 分钟，ConvNeXt-S 计算量约是 T 的 2 倍，每个估 1–2 小时，合计约 5 小时。
- 22k 权重来自 ConvNeXt 官方仓库（`dl.fbaipublicfiles.com/convnext/convnext_{tiny,small}_22k_1k_224.pth`，114 MB / 201 MB）。它的结构和 torchvision 的 ConvNeXt 完全相同，只是参数名不同。`cnn_models._convnext_fb_to_tv` 会把参数名换过来，所以训练、导出、本机评测和集成都还是 torchvision 模型，**不需要 timm**，评测脚本也不用改。
- 参数必须全部对上才会开始训练，有一个没对上就报错停止，不会悄悄从随机初始化开始训。驱动脚本在训练前会先把权重下载好并做这项核对，网址失效或参数名对不上时几秒内就会报错。

已在本机验证：
1. 只下载了两个 checkpoint 开头的 256 KB（里面只有参数名和形状，不含权重），核对结果：参数名换过来之后，Tiny 180/180、Small 342/342 个张量的名字和形状全部和 torchvision 一致。
2. 用随机权重模拟下载做冒烟测试，下面几项都正常：加载后数值完全一致；故意删掉几个参数时会停下；驱动脚本的预检查能跑通；`cnxt22k_augft_s0`、`cnxts_augft_s0` 各训练 1 个 epoch（64 张图）、导出，再用 `load_exported` 加载回来。

Colab 上的步骤：
1. 把 `dataset/RAF-DB/cnn_baselines/drive_upload_RAF-DB/` 里更新过的 4 个文件覆盖上传到 `MyDrive/RAF-DB/`：`cnn_models.py`、`colab_train_cnn_baselines.py`、`colab_overnight_seeds.py`、`colab_overnight_seeds.ipynb`。数据 zip 和 `colab_train_detcrop.py` 不用动。
2. notebook 的训练单元格已改成 `%run {ROOT}/colab_overnight_seeds.py --steps 6 --disconnect-after 10`。
3. 跑完后下载 `MyDrive/RAF-DB/cnn/export/`，交给我整理，然后运行 `eval_cnn_baselines.py` 和 `ensemble_eval.py`。新模型的概率导出后，会自动加入集成候选。

### 第五轮结果（L4，5 个任务全部完成，训练共约 4 小时 30 分钟）

单模型（本机重新评测，fp32；val 和 Colab 训练时记录的值最多差 1 张图）：

| 模型 | 预训练 | val acc | val mean-class | test acc | test mean-class | 用时 |
|---|---|---|---|---|---|---|
| **ConvNeXt-S 22k**（`cnxts22k_augft_s0`） | 22k→1k | **0.8793** | **0.7985** | 0.8866 | 0.8189 | 66 分钟 |
| ConvNeXt-T 22k s0 | 22k→1k | 0.8711 | 0.7839 | 0.8885 | 0.8149 | 41 分钟 |
| ConvNeXt-T 22k s1 | 22k→1k | 0.8687 | 0.7717 | 0.8882 | 0.8089 | 52 分钟 |
| ConvNeXt-T 22k s2 | 22k→1k | 0.8687 | 0.7801 | 0.8869 | 0.8034 | 50 分钟 |
| ConvNeXt-S 1k（`cnxts_augft_s0`） | 1k | 0.8630 | 0.7689 | 0.8843 | 0.7970 | 63 分钟 |
| 对照：ConvNeXt-T 1k ×3 seed 均值 | 1k | 0.8660 | — | 0.8755 | — | |

3 个 seed 的均值：ConvNeXt-T 22k 是 val 0.8695 / test 0.8879，ConvNeXt-T 1k 是 val 0.8660 / test 0.8755。

**结论**
1. **按 val 选出的单模型最佳变成了 ConvNeXt-S 22k**：val 0.8793 / test 0.8866。它比之前的单模型最佳 `cnxt_augft_s1`（val 0.8711 / test 0.8814）高约 0.8 个点（val），mean-class 也是所有单模型里最高的。
2. **只换成 22k 权重、结构不变的 ConvNeXt-T**：3 个 seed 的均值在 val 上高 0.35 个点，在 test 上高 1.2 个点。在 test 上，3 个 22k seed（0.887–0.889）全都高于 3 个 1k seed（0.868–0.881），而且波动小得多。val 上的差距比 test 小，说明 val 对 0.5 个点左右的差别不够灵敏。不过按协议，提升幅度要以 val 为准。
3. **ConvNeXt-S 用 22k 权重比用 1k 权重**，val 高 1.6 个点，test 高 0.2 个点。ConvNeXt-S 1k 和 ConvNeXt-T 1k 在 val 上差不多。所以**模型变大本身帮助不大，主要的提升来自 22k 预训练**。不过 S 的 22k 和 1k 各只有 1 个 seed。
4. 第五轮各模型最好的 epoch 在第 34–55 轮，30 个 epoch 的 patience 足够。ConvNeXt-S 每个任务约 65 分钟，是 T（41–52 分钟）的 1.2–1.6 倍。

**加入新模型后的集成**（29 个模型，`ensemble_eval.py`，新的固定组合是在看集成结果之前加的）：

| 方案 | 翻转 TTA | val acc | val mean-class | test acc | test mean-class |
|---|---|---|---|---|---|
| **贪心选择：cnxts22k + cnxt22k_s0 + cnxt22k_s1 + cnxt_s1**（按 val 选中） | 否 | **0.8907** | 0.8042 | **0.9012** | 0.8253 |
| 固定：全部 ConvNeXt（T 1k ×3 + T 22k ×3 + S 22k + S 1k） | 否 | 0.8866 | 0.7956 | 0.8993 | 0.8212 |
| 固定：全部 ConvNeXt + ResNet-50 ×3 | 是 | 0.8834 | 0.7927 | 0.9006 | 0.8194 |
| 固定：ConvNeXt-S 22k + ConvNeXt-T 22k ×3 | 是 | 0.8817 | 0.7979 | 0.8990 | 0.8271 |
| 上一轮按 val 选中的集成（对照） | 否 | 0.8809 | 0.7836 | 0.8889 | 0.7993 |
| 单模型最佳 ConvNeXt-S 22k（对照） | 否 | 0.8793 | 0.7985 | 0.8866 | 0.8189 |

5. **集成后 test 第一次到了 0.90**：按 val 选中的 4 模型集成 val 0.8907 / test 0.9012，比上一轮的集成高约 1 个点（val、test 都是），比单模型最佳高 1.1 / 1.5 个点。事先定好、不需要在 val 上挑模型的"全部 ConvNeXt"是 val 0.8866 / test 0.8993，几乎一样好，部署时更稳妥。
6. 翻转 TTA 的结论没变：29 个模型在 val 上平均 +0.00 个点（13 个变好、15 个变差），在 test 上平均 +0.51 个点（27 个变好、2 个变差）。按协议仍然只能算可选项。
7. 和论文对比的注意事项见上面集成一节的第 5 条：条件不同，数字不能直接比。

## 第六轮：ConvNeXt-S 22k 补 seed、ConvNeXt-B 22k、CLIP ViT-B/16（第 7、8 组，2026-11-07 已完成）

| 组 | 任务 | 模型 | 预训练 | 参数量 | 想回答的问题 |
|---|---|---|---|---|---|
| 7 | `cnxts22k_augft_s1`、`_s2` | ConvNeXt-S | ImageNet-22k→1k | 49.5M | 第五轮的单模型第一只有 1 个 seed，看领先是否稳定 |
| 7 | `cnxtb22k_augft_s0` | ConvNeXt-B | ImageNet-22k→1k | 87.6M | 模型再变大还有没有收益（S 相对 T 的提升主要来自 22k，对 B 的预期要保守） |
| 8（可选） | `clipb16_ft_s0` | ViT-B/16 | OpenAI CLIP（4 亿图文对） | 86.2M | 换一种大规模预训练，看能不能超过 ConvNeXt |

- 粗估耗时（L4）：ConvNeXt-S 每个约 65 分钟（第五轮实测），ConvNeXt-B 约 1.5–2 小时，第 7 组合计约 4 小时；CLIP 约 1–1.5 小时。两组一共约 5–5.5 小时。
- **ConvNeXt-B 22k**：和 T/S 用同一套参数名转换。只读了官方文件开头的 256 KB 做核对，342/342 个张量的名字和形状都对上了。
- **CLIP ViT-B/16**：本机和 Colab 都没有 open_clip，所以在 `cnn_models.py` 里自己实现了 CLIP 的图像编码器（`CLIPViT`，结构和参数名都照 openai/CLIP 的 `model.py`），直接加载 OpenAI 官方的 TorchScript 权重文件，不加任何依赖。分类头接在 512 维的 CLIP 图像特征后面。归一化用 CLIP 自己的 mean/std，存在导出的 best.pt 里，本机评测会自动用对。
  - 正确性检查分三层：
    1. 用 HTTP Range 只取官方文件里的 `data.pkl`（40 KB，只有结构，不含权重），核对 152/152 个张量的名字和形状都和自己的实现一致；
    2. 加载时核对文件的 SHA256（文件所在目录名就是这个值），并确认 152 个张量全部加载；
    3. 在 Colab 上开始训练之前，把自己的实现和官方 TorchScript 模型在同一批随机输入上比较输出，余弦相似度低于 0.999 就不训练。本机用一个故意弄坏一层的模型试过，相似度降到 0.96，会被拒绝。
  - 配方 `clip_ft`：增强和 `aug_ft` 相同。为了保住预训练特征，加了逐层学习率衰减 0.75：分类头的 lr 是 1.5e-4，越往输入层越小，输入嵌入层约 3.6e-6。另外加了梯度裁剪 1.0；位置嵌入和 cls token 不加 weight decay；epochs 50，patience 15。没有做 lr 搜索。这一组只有 1 个 seed，结果只能看个大概。
- **预检查**：驱动脚本在训练前会先把要用的预训练权重下载好，并逐一核对。某组的权重有问题时只跳过那一组，其余组照常跑。
- 已在本机测试过（随机权重代替下载）：
  - 两个新模型都能构建，参数组正确：CLIP 分成 28 组，lr 在 3.6e-6 到 1.5e-4 之间；ConvNeXt 还是原来的 2 组。
  - 预检查在全部正常、CLIP 出错两种情况下的行为都对。
  - `clipb16_ft_s0` 和 `cnxtb22k_augft_s0` 各训练 1 个 epoch、导出后再用 `load_exported` 加载，都正常。
- 集成脚本事先加了 3 个固定组合：ConvNeXt-S 22k ×3、全部 22k ConvNeXt、全部 22k ConvNeXt + CLIP。原有的"全部 ConvNeXt"会自动把新的 seed 包含进去。

Colab 上的步骤：
1. 把 `dataset/RAF-DB/cnn_baselines/drive_upload_RAF-DB/` 里的 4 个文件上传到 `MyDrive/RAF-DB/`，覆盖旧文件：`cnn_models.py`、`colab_train_cnn_baselines.py`、`colab_overnight_seeds.py`、`colab_overnight_seeds.ipynb`。
2. notebook 的训练单元格是 `%run {ROOT}/colab_overnight_seeds.py --steps 7 8 --disconnect-after 10`。不想跑 CLIP 就改成 `--steps 7`。
3. 跑完后把 `MyDrive/RAF-DB/cnn/export/` 下载下来交给我整理。

### 第六轮结果（L4，2026-11-07 凌晨，4 个任务全部完成，训练共约 4 小时 25 分钟；本机评测 2026-12-03）

导出在 `runs/RAF-DB/colab_cnn_export/export/`（Drive 上的汇总存在 `drive_round6_convnext_clip/`）。评测时把 33 个模型全部重跑了一遍，旧的 29 个模型的 val/test 数字和上次逐个完全一致。

| 模型 | val acc | val mean-class | test acc | test mean-class | 最好的 epoch / 共跑 | 用时 |
|---|---|---|---|---|---|---|
| **CLIP ViT-B/16**（`clipb16_ft_s0`） | **0.8858** | 0.8080 | **0.8944** | 0.8220 | 5 / 21 | 28 分钟 |
| ConvNeXt-B 22k（`cnxtb22k_augft_s0`） | 0.8801 | **0.8090** | 0.8921 | **0.8253** | 60 / 91 | 2 小时 4 分钟 |
| ConvNeXt-S 22k s2 | 0.8752 | 0.7860 | 0.8895 | 0.8065 | 28 / 59 | 59 分钟 |
| ConvNeXt-S 22k s1 | 0.8719 | 0.7863 | 0.8836 | 0.8149 | 21 / 52 | 53 分钟 |
| 对照：ConvNeXt-S 22k s0（第五轮） | 0.8793 | 0.7985 | 0.8866 | 0.8189 | | |

**结论**
1. **CLIP 成为按 val 选出的单模型第一**（val 0.8858 / test 0.8944），test 上也是所有单模型最高。训练前和官方模型比对输出，余弦相似度 0.999999，自己写的图像编码器没有问题。不过只有 1 个 seed，而且 val 曲线起伏大：第 1 个 epoch 就到 0.856，之后在 0.872–0.886 之间来回跳，0.8858 只在第 5 和第 9 个 epoch 出现过，从这样的曲线里挑最高点会偏乐观。所以第七轮给它补 2 个 seed。
2. **ConvNeXt-S 22k 补 seed 后，s0 原来是 3 个里最好的。** 3 个 seed 的均值是 val 0.8755 / test 0.8866，仍比 ConvNeXt-T 22k 的均值（val 0.8695 / test 0.8879）在 val 上高约 0.6 个点，但 test 上没有优势。
3. **ConvNeXt-B 22k**（1 个 seed）val 0.8801，比 S 的均值高约 0.5 个点，mean-class 是单模型里最高的，但训练时间是 S 的 2 倍。

**加入新模型后的集成**（33 个模型；第六轮的 3 个固定组合是跑之前定下的）：

| 方案 | 翻转 TTA | val acc | val mean-class | test acc | test mean-class |
|---|---|---|---|---|---|
| **贪心选择：CLIP ×3 份权重 + ConvNeXt-S 22k s0 + s2 + v8n_s1**（按 val 选中） | 否 | **0.9029** | 0.8184 | **0.9113** | 0.8459 |
| 固定：全部 22k ConvNeXt + CLIP | 否 | 0.8907 | 0.8110 | 0.9048 | 0.8332 |
| 固定：全部 22k ConvNeXt（T ×3 + S ×3 + B） | 否 | 0.8899 | 0.8084 | 0.9016 | 0.8324 |
| 固定：ConvNeXt-S 22k ×3 seed | 否 | 0.8817 | 0.7952 | 0.8924 | 0.8216 |
| 上一轮按 val 选中的集成（对照） | 否 | 0.8907 | 0.8042 | 0.9012 | 0.8253 |
| 单模型最佳 CLIP（对照） | 否 | 0.8858 | 0.8080 | 0.8944 | 0.8220 |

4. 按 val 选中的集成 test 到了 0.911，比上一轮高 1 个点。但要注意两点：它给唯一的 CLIP 模型 3 份权重；贪心选择是在 1226 张 val 图上从 33 个模型里挑，val 0.903 本身偏乐观。事先定好、不用在 val 上挑模型的"全部 22k ConvNeXt + CLIP"是 val 0.8907 / test 0.9048，更稳妥。CLIP 补完 seed 后集成要重算。

## 第七轮：CLIP 补 seed、ConvNeXt-T 22k 输入 320（第 10、11、14 组，2026-12-03 通宵跑，2026-12-04 本机评测）

和 one-step 的 P2 对照（第 9、12、13 组，见 `../onestep_p2/README.md`）同一晚跑。

| 组 | 任务 | 模型 | 想回答的问题 |
|---|---|---|---|
| 10 | `clipb16_ft_s1`、`_s2` | CLIP ViT-B/16，配方 `clip_ft` 不变 | 第六轮的单模型第一只有 1 个 seed、val 曲线起伏大，看领先是否稳定；集成里它的权重也最大 |
| 11、14 | `cnxt22k_augft320_s0`、`_s1` | ConvNeXt-T 22k，配方 `aug_ft_r320` | 输入从 224 放大到 320，特征图更大，细微的表情差别能不能分得更清楚；和 224 的 3 个 seed（val 0.869–0.871）比 |

- `aug_ft_r320` 和 `aug_ft` 只差输入尺寸：训练时 RandomResizedCrop 到 320，评测时 Resize 到 320，导出的 best.pt 记录 `img_size 320`，`eval_cnn_baselines.py` 和 `ensemble_eval.py` 会自动按 320 评测。
- 裁脸数据本身是 224，大多数脸在原图里只有约 130 px，224 已经是放大过的。所以 320 多给的是特征图的分辨率（ConvNeXt 的 4 级特征图从 56/28/14/7 变成 80/40/20/10），不是新的图像细节。这和 P2 检测层检验的是同一个问题。
- 用 ConvNeXt-T 22k 做这个对照：224 下已经有 3 个 seed，而且波动很小；ConvNeXt 不改结构就能换输入尺寸；训练也比 S/B 快。CLIP 的位置编码是按 224 固定的，换尺寸要插值，等于又多改了一样东西。
- 本机实测 ConvNeXt-T 在 320、batch 128、AMP 下显存约 15.5 GB（224 时约 9.1 GB），L4 放得下，batch 不用改。计算量约是 224 的 2 倍，估计每个任务 1.5–2 小时。
- 集成脚本事先加了 4 个固定组合：CLIP ×3 seed、ConvNeXt-T 22k 320 ×2 seed、CLIP ×3 + ConvNeXt-S 22k ×3、全部 22k ConvNeXt（含 320）+ CLIP。
- 本机测过：320 的任务（为了不下载，临时换成 1k 权重）训练 1 个 epoch、导出，再用评测脚本按 320 加载和预测都正常；通宵脚本按 Colab 的方式在本机跑通 CNN 组和 one-step 组。

Colab 上的步骤：
1. 把 `dataset/RAF-DB/cnn_baselines/drive_upload_RAF-DB/` 里的这些文件上传到 `MyDrive/RAF-DB/`：`colab_overnight_seeds.py`、`colab_train_cnn_baselines.py`（覆盖），`colab_train_onestep_p2.py`、`rafdb_onestep_det_v1.zip`（420763409 字节）（新文件），两个 notebook `colab_overnight_seeds.ipynb`、`colab_round7_onestep.ipynb`。`cnn_models.py`、`colab_train_detcrop.py`、`rafdb_detcrop_m20_224.zip` 不变。
2. 能开两个会话：会话 A 打开 `colab_round7_onestep.ipynb`（`--steps 9 12 13`），会话 B 打开 `colab_overnight_seeds.ipynb`（`--steps 10 11 14`），两边写不同的日志文件。只有一个会话：在 `colab_overnight_seeds.ipynb` 里运行最后一个"单会话"单元格（`--steps 9 10 11 12 13 14`）。
3. 跑完后下载 `MyDrive/RAF-DB/cnn/export/` 和 `MyDrive/RAF-DB/onestep_p2/export/` 交给我。


### 第七轮结果（L4，2026-12-03 通宵，4 个任务全部完成，训练共约 4 小时 30 分钟；本机评测 2026-12-04）

导出在 `runs/RAF-DB/colab_cnn_export/export/`（Drive 上的汇总存在 `drive_round7_clip_seeds_r320/`）。评测时把 37 个模型全部重跑了一遍，旧的 33 个模型的 val/test 数字和上次逐个完全一致。下载下来的 `cnn/` 文件夹里另外 18 个模型的文件和归档逐字节相同（md5）；`runs/` 下的 `last.pt`（约 16 GB）和第五、六轮一样不保留，整个文件夹已移到回收站。

| 模型 | val acc | val mean-class | test acc | test mean-class | 最好的 epoch / 共跑 | 用时 |
|---|---|---|---|---|---|---|
| **CLIP ViT-B/16 s2**（`clipb16_ft_s2`） | **0.8915** | 0.7999 | **0.9087** | **0.8343** | 25 / 41 | 54 分钟 |
| CLIP ViT-B/16 s1 | 0.8891 | 0.8027 | 0.9012 | 0.8205 | 8 / 24 | 32 分钟 |
| 对照：CLIP ViT-B/16 s0（第六轮） | 0.8858 | 0.8080 | 0.8944 | 0.8220 | 5 / 21 | 28 分钟 |
| ConvNeXt-T 22k 320 s0（`cnxt22k_augft320_s0`） | 0.8817 | 0.8004 | 0.8885 | 0.8212 | 39 / 70 | 84 分钟 |
| ConvNeXt-T 22k 320 s1 | 0.8687 | 0.7795 | 0.8902 | 0.8180 | 52 / 83 | 100 分钟 |
| 对照：ConvNeXt-T 22k 224 s0 / s1 / s2（第五轮） | 0.8711 / 0.8687 / 0.8687 | | 0.8885 / 0.8882 / 0.8869 | | | 41 / 52 / 50 分钟 |

**结论**
1. **CLIP 的领先是稳定的。** 3 个 seed 在 val 上正好是全部 37 个模型的前三名（0.8858 / 0.8891 / 0.8915），最差的 s0 也高于其他所有模型（第四名是 ConvNeXt-T 320 s0 的 0.8817）。3 个 seed 的均值是 val 0.8888 ± 0.0029 / test 0.9015 ± 0.0072，比 ConvNeXt-S 22k 的均值（val 0.8755 / test 0.8866）高 1.3 / 1.5 个点。补的两个 seed 都比 s0 好，所以第六轮的 s0 不是碰巧挑到的高点。
2. **按 val 选出的单模型最佳变成 `clipb16_ft_s2`**：val 0.8915 / test 0.9087 / test mean-class 0.834，单模型的 test 第一次超过 0.90。
3. CLIP 的 val 曲线仍然起伏大：s1 第 1 个 epoch 就到 0.856，最高点前后 5 个 epoch 在 0.856–0.889 之间；s2 是 0.877–0.892。3 个 seed 的最好 epoch 是 5、8、25，相差很大。
4. **CLIP 的 fear 仍然弱，而且不稳。** test 上 3 个 seed 的 fear 是 0.514 / 0.568 / 0.608（74 张里对 38 / 42 / 45 张），均值 0.563，低于原图分类主线（0.622）和 ConvNeXt-S 22k 的均值（0.617）；判成 surprise 的有 19 / 16 / 15 张。disgust 均值 0.681。mean-class 均值是 val 0.8035 / test 0.8256，和 ConvNeXt-B 22k（0.8090 / 0.8253）差不多，所以 CLIP 的领先主要在 accuracy 上。
5. **320 输入没有可靠提升，不采用。** 和 224 同 seed 成对比较：val s0 +1.06、s1 0.00 个点；test s0 0.00、s1 +0.20 个点。2 个 seed 的均值是 val 0.8752 / test 0.8893，224 同样两个 seed 是 0.8699 / 0.8884。320 自己两个 seed 在 val 上就差 1.3 个点，一涨一平说明不了什么。test 上 fear 均值 0.628 对 0.590，只差约 3 张图。代价是 L4 训练每 epoch 70.5 秒对 35.1 秒（2.0 倍），推理计算量按 (320/224)² 也约 2 倍。和 one-step 的 P2 对照（`../onestep_p2/README.md`）结论一样：RAF-DB 的脸本身分辨率有限（裁脸原图大多只有约 130 px），把特征图放大帮不上表情识别。

**加入新模型后的集成**（37 个模型；第七轮的 4 个固定组合是跑之前定下的）：

| 方案 | 翻转 TTA | val acc | val mean-class | test acc | test mean-class |
|---|---|---|---|---|---|
| **贪心选择：CLIP s2 + CLIP s1 + ConvNeXt-B 22k**（按 val 选中） | 是 | **0.9086** | 0.8274 | 0.9172 | 0.8478 |
| 贪心选择：CLIP s2 + ResNet-50 s0 + CLIP s0 + CLIP s1 + v8n_s0 | 否 | 0.9062 | 0.8213 | 0.9211 | 0.8484 |
| **固定：CLIP ×3 seed**（推荐引用） | 否 | 0.9021 | 0.8136 | 0.9192 | 0.8448 |
| 固定：CLIP ×3 seed | 是 | 0.9029 | 0.8218 | 0.9208 | 0.8500 |
| 固定：CLIP ×3 + ConvNeXt-S 22k ×3 | 否 | 0.9005 | 0.8228 | 0.9146 | 0.8490 |
| 固定：全部 22k ConvNeXt + CLIP（CLIP 现在是 3 个 seed） | 否 | 0.8948 | 0.8141 | 0.9110 | 0.8422 |
| 固定：全部 22k ConvNeXt（含 320）+ CLIP | 否 | 0.8923 | 0.8115 | 0.9110 | 0.8431 |
| 固定：ConvNeXt-T 22k 320 ×2 seed | 否 | 0.8793 | 0.7952 | 0.8947 | 0.8241 |
| 单模型最佳 CLIP s2（对照） | 否 | 0.8915 | 0.7999 | 0.9087 | 0.8343 |

6. **最好的固定组合是 3 个 CLIP 取平均**：val 0.9021 / test 0.9192，比 CLIP 单模型的均值高 1.3 / 1.8 个点。这个组合是第七轮跑之前写进脚本的，不是看结果挑的，而且只有 3 个同结构的模型。以后引用"事先定好的集成"就用它，替代上一轮的"全部 22k ConvNeXt + CLIP"（现在是 val 0.8948 / test 0.9110）。
7. 在 CLIP ×3 上再加 ConvNeXt，val 反而下降：加 ConvNeXt-S 22k ×3 是 0.9005，加全部 22k ConvNeXt 是 0.8948。
8. 按 val 选中的是贪心组合 CLIP s2 + s1 + ConvNeXt-B 22k + 翻转，val 0.9086 / test 0.9172。它是在 1226 张 val 图上从 37 个模型里挑出来的，val 偏乐观，test 反而低于 CLIP ×3。这次没有再给单个模型重复权重。
9. 翻转 TTA：37 个模型在 val 上平均 −0.02 个点（16 个变好、19 个变差），在 test 上平均 +0.44 个点（33 个变好、3 个变差）。按协议仍然只算可选项。
10. 之前已有的固定组合，这次重算的数字和上次逐个一致。
11. **CLIP ×3 放进完整两阶段（2026-12-04）**：检测 → 选框 → 裁脸 → 分类，val 选参数、test 只跑一次，结果是 val 0.9005 / test 0.9126，mean-class 0.8369。比上面"选框正确时"的 0.9192 只低 0.7 个点，比原图分类主线（0.8699）高 4.3 个点。详见 `scripts/RAF-DB/two_stage/README.md` 的"CLIP ×3 放进完整两阶段"一节。

## 第八轮：针对 fear / disgust 的 CLIP 配方 + ConvNeXt-B 22k 补 seed（第 16–21 组，2026-12-05 跑完并评测）

起因见 `benchmark_results/RAF-DB/error_analysis/fear_disgust/README.md`。训练集 fear 有 50% 是黑白照片，而全体图片只有 15%。模型学到了一点“黑白 → fear”“黑白 → 不是 disgust”。另外 fear、disgust 都是 precision 高、recall 低。

| 组 | 任务 | 配方 | 想回答的问题 |
|---|---|---|---|
| 16–18 | `clipb16_ftgraybal_s0/s1/s2` | `clip_ft_graybal`：按类转灰度，让每一类的黑白比例都是 49.8%（和 fear 一样） | 去掉“黑白和类别相关”这个捷径后，彩色 fear 能不能认得更好 |
| 16–18 | `clipb16_ftgray20_s0/s1/s2` | `clip_ft_gray20`：所有类 20% 转灰度（常见做法；fear 仍有 60% 是黑白，相关性减弱但没消除） | 普通的随机灰度增强够不够 |
| 19 | `clipb16_ftla_s0/s1/s2` | `clip_ft_la`：训练时 logits + log(类别先验) 再算交叉熵（logit adjustment，tau=1），推理用原始 logits | 训练时平衡类别，和两阶段里推理时加的按类偏置比，取舍会不会更好 |
| 20、21 | `cnxtb22k_augft_s1/s2` | `aug_ft` 不变 | 第六轮的 ConvNeXt-B 22k 只有 1 个 seed（待办里的可选项） |
| 15 | one-step `v8n_full_s0` | 第七轮准备好但没跑的参照 | 只加载 backbone 比全量加载损失多少 |

- 其余设置都和 `clip_ft` 相同，3 个 seed 和 `clipb16_ft_s0/s1/s2` 按 seed 成对比较。转灰度发生在读图之后、其他增强之前；RandAugment 的各个操作不会给灰度图重新引入颜色。
- 按类转灰度的概率是 p = (0.498 − g) / (1 − g)，g 是该类训练集黑白图的比例（本机按原图统计）。结果是 surprise 0.43、fear 0、disgust 0.42、happiness 0.45、sadness 0.33、anger 0.35、neutral 0.40。代价是约一半训练图是灰度。
- **事先定好的判断方式**（看结果之前写下）：
  - 主要看 val：3 个 seed 的均值和成对差，看 accuracy 和 mean-class。
  - 一个配方算“采用”，要满足两条：val mean-class 的均值比 `clip_ft` 高；val accuracy 的均值不低于 `clip_ft` 0.3 个点以上（seed 之间的波动约 0.3 个点）。
  - 描述性地报告：val 上 fear、disgust 的 recall，以及彩色 fear 的 recall。灰度配方还要重做“彩色图转黑白”的检验，看非 fear 被判成 fear 的张数是否不再变多。
  - test 每个模型只跑一次。被采用的配方再做 3 个 seed 取平均放进完整两阶段，val 选参数、test 只跑一次。
- **本机测过**（1660S，随机初始化代替下载，每个配方 128 张图、1 个 epoch）：
  - 3 个配方都能训练、导出，再用 `load_exported` 加载；config.json 记录了每类的灰度概率、tau 和训练集各类张数。
  - 把训练集 11045 张图按配方过一遍：`clip_ft_graybal` 后各类黑白比例是 0.47–0.51；`clip_ft_gray20` 后各类是 0.26–0.38，fear 是 0.60，和预期一致。
- 粗估耗时（L4）：CLIP 每个任务 30–55 分钟（第七轮实测），9 个约 5–7 小时；ConvNeXt-B 每个约 2 小时；one-step 约 1–2 小时。

Colab 上的步骤：
1. 把 `dataset/RAF-DB/cnn_baselines/drive_upload_RAF-DB/` 里的 4 个文件上传到 `MyDrive/RAF-DB/`：`colab_train_cnn_baselines.py`、`colab_overnight_seeds.py`、`colab_overnight_seeds.ipynb` 覆盖旧文件，`colab_round8_b.ipynb` 是新文件。`cnn_models.py`、`rafdb_detcrop_m20_224.zip`、`colab_train_onestep_p2.py`、`rafdb_onestep_det_v1.zip` 不变，Drive 上已有。
2. 能开两个会话时：
   - 会话 A 打开 `colab_overnight_seeds.ipynb`，运行“会话 A”单元格（`--steps 16 17 18 19`）；
   - 会话 B 打开 `colab_round8_b.ipynb`（`--steps 20 15 21`）。
   只有一个会话时，运行 `colab_overnight_seeds.ipynb` 最后的“单会话”单元格（`--steps 16 17 18 19 20 15 21`）。
3. 跑完后下载 `MyDrive/RAF-DB/cnn/export/`，跑了第 15 组的话再下载 `MyDrive/RAF-DB/onestep_p2/export/`。

**运行中的问题：checkpoint 写 Drive 卡住（2026-12-05）**
- 单会话从 06:28（Colab 时间）开始，`clipb16_ftgraybal_s0` 用了 1773 秒（24 个 epoch，正常）。
- `clipb16_ftgray20_s0` 的每个 epoch 训练加评测仍是约 69 秒，30 个 epoch 合计约 35 分钟，但整个任务用了 31317 秒（约 8 小时 42 分）。
- 多出来的约 8 小时只可能花在 epoch 之外，主要是每个 epoch 往 Drive 写 1.3 GB 的 last.pt（模型、EMA 和 AdamW 状态），刷新时还要写 329 MB 的 best.pt。前三个 CLIP 任务（第六、七轮）每个 epoch 只多约 10 秒，这次是 Drive 写入变慢或卡住。
- 训练结果不受影响：卡住的是保存，训练本身的计算没有变。
- 改法（`colab_train_cnn_baselines.py`）：
  - ROOT 在 `/content/drive` 下时，last.pt / best.pt 改写 VM 本地盘 `/content/ckpt/<任务>/`；任务结束时把 best.pt 复制到 export，然后删掉本地这一份。
  - Drive 上只写 config.json、history.csv、DONE.json 和 export，每个任务往 Drive 写的量从约 40 GB 降到约 0.35 GB。
  - 旧版留在 `runs/<任务>/last.pt` 的进度会被读出来接着训，那个文件不再改写。
  - 代价：断线或换 VM 后，正在跑的那个任务从头开始；同一个 VM 里失败重试仍会续训。`--ckpt-on-root` 恢复旧做法。
  - 本机测过三种情况：新做法、从旧版的 last.pt 接着训、`--list` 能看到本地盘上的进度。


### 第八轮结果（2026-12-05，11 个 CNN 任务全部完成；第 15 组 one-step 的导出这次没有交回，未评测）

**怎么跑的**
- 导出已归档到 `runs/RAF-DB/colab_cnn_export/export/`（Drive 上的汇总存在 `drive_round8_clip_gray_la_cnxtb/`）。下载的 export 里另外 22 个旧模型的文件和归档逐字节相同。交回放在项目根目录的 `export/`（6.8 GB）核对完已移到回收站。
- 硬件不全一样：`gray20_s0`、`graybal_s0` 在 L4 上跑完；`graybal_s1` 在 L4 上跑了 3 个 epoch，换机器后从 Drive 上的 last.pt 接着在 G4 上跑完；其余 8 个都在 G4 上。G4 每个 epoch 约 11.3 秒（CLIP），L4 是 69 秒，快约 6 倍。脚本本来就不保证逐位可复现，换卡的影响远小于 seed 之间的波动。
- 本机把 48 个模型全部重新评测，旧的 37 个 val/test 数字和上次逐个完全相同。每个新模型的 test 只跑这一次。
- 比较脚本 `round8_compare.py`，输出在 `benchmark_results/RAF-DB/cnn_baselines/round8/`（`round8_tables.md`、`round8_compare.json`）。

**按事先定好的规则判定**（val，和 `clip_ft` 按 seed 成对；单位是百分点）

| 配方 | Δ val acc（s0 / s1 / s2） | 均值 | Δ val mean-class（s0 / s1 / s2） | 均值 | 采用？ |
|---|---|---|---|---|---|
| graybal（每类约一半转灰度） | +0.41 / +0.49 / −0.73 | +0.05 | −0.64 / +1.06 / −0.83 | −0.14 | 否 |
| gray20（所有类 20% 转灰度） | +0.82 / +0.08 / −0.08 | +0.27 | +1.38 / −0.14 / +1.60 | +0.95 | **是** |
| logit adjustment（tau=1） | +0.98 / −0.08 / −0.41 | +0.16 | +1.77 / +3.01 / +1.84 | +2.21 | **是** |

**3 个 seed 的均值，test**（fear 74 张：彩色 40、黑白 34）

| 配方 | acc | mean-class | fear | disgust | 彩色 fear | 黑白 fear | fear precision | 非 fear 判成 fear（张） |
|---|---|---|---|---|---|---|---|---|
| clip_ft（对照） | 0.9015 | 0.8256 | 0.563 | 0.681 | 0.308 | 0.863 | 0.861 | 6.7 |
| graybal | 0.9042 | 0.8311 | 0.622 | 0.681 | 0.417 | 0.863 | 0.775 | 14.0 |
| gray20 | 0.9042 | 0.8303 | 0.604 | 0.656 | 0.392 | 0.853 | 0.835 | 9.0 |
| logit adjustment | 0.9019 | 0.8448 | 0.680 | 0.696 | 0.492 | 0.902 | 0.732 | 18.7 |

val 的同一张表（fear 只有 28 张）和逐个模型的数字见 `round8_tables.md`。

**结论**
1. **logit adjustment 对类别均衡的帮助最大，而且 3 个 seed 都一致。** val mean-class 3 个 seed 全部提高（+1.8 / +3.0 / +1.8），accuracy 均值不降。test 上 fear 0.563 → 0.680，彩色 fear 0.308 → 0.492，mean-class +1.9 个点；代价是 fear precision 0.86 → 0.73。它和两阶段里推理时加的按类偏置是同一类取舍，只是在训练时做。
2. **gray20 小幅有用。** val accuracy 和 mean-class 都略高，按规则采用；test accuracy +0.27、mean-class +0.47 个点，fear 和彩色 fear 小幅提高，precision 基本不变。但 seed 之间的差别和提升差不多大，算弱证据。
3. **graybal 不采用**（val mean-class 均值 −0.14）。test 上 fear 和彩色 fear 其实也提高了（0.563 → 0.622，0.308 → 0.417），但 val 上看不出来，按规则不采用；同时非 fear 被判成 fear 的张数翻倍（6.7 → 14.0）。
4. **“黑白 → fear”的捷径确实被灰度增强去掉了**，但 fear 仍然弱，说明颜色不是主要原因（和错误分析的结论一致）。重做“彩色图转黑白”检验（val+test 全部彩色图转灰度，3 个 seed 取平均），test：

   | 模型 | 彩色 fear 原图 → 转黑白 | fear 的平均 fear 概率 | 非 fear 判成 fear（张） |
   |---|---|---|---|
   | clip_ft ×3 | 0.325 → 0.475 | 0.30 → 0.40 | 3 → 11 |
   | graybal ×3 | 0.425 → 0.325 | 0.37 → 0.29 | 8 → 6 |
   | gray20 ×3 | 0.400 → 0.450 | 0.35 → 0.38 | 7 → 8 |
   | logit adjustment ×3 | 0.525 → 0.600 | 0.50 → 0.58 | 16 → 21 |

   转黑白后，原配方明显更倾向 fear（非 fear 判成 fear 3 → 11）；graybal 不再这样，gray20 只剩很小的变化；logit adjustment 没有处理颜色，捷径还在。结果在 `benchmark_results/RAF-DB/error_analysis/fear_disgust/gray_counterfactual_<前缀>.json`。
5. **ConvNeXt-B 22k 补了 2 个 seed**：3 个 seed val 0.8801 / 0.8736 / 0.8777，test 0.8921 / 0.8918 / 0.8996，均值 val 0.8771 / test 0.8945，mean-class 均值 test 0.8283。比 ConvNeXt-S 22k 的均值（0.8755 / 0.8866）略高，仍比 CLIP 低 1–1.2 个点。
6. **按 val 选出的单模型最佳变成 `clipb16_ftla_s0`**（val 0.8956 / test 0.9029 / test mean-class 0.8406）。test 最高的单模型是 `clipb16_ftgraybal_s2`（0.9094），其次是 `clipb16_ft_s2`（0.9087）和 `clipb16_ftgray20_s2`（0.9084），它们在 val 上分别排第 12、4、5，test 只作报告。

**集成**（48 个模型；第八轮新加的 4 个固定组合都是“同一配方 3 个 seed 取平均”，和第七轮的 CLIP ×3 同一种做法）

| 方案 | 翻转 TTA | val acc | val mean-class | test acc | test mean-class |
|---|---|---|---|---|---|
| 贪心选择：LA s0 + gray20 s0 + gray20 s2 + ConvNeXt-T 22k 320 s0 + graybal s0（按 val 选中） | 否 | **0.9135** | 0.8381 | 0.9234 | 0.8545 |
| **固定：CLIP gray20 ×3** | 否 | 0.9062 | 0.8254 | 0.9175 | 0.8481 |
| 固定：CLIP ×3（第七轮，对照） | 否 | 0.9021 | 0.8136 | 0.9192 | 0.8448 |
| 固定：CLIP logit adjustment ×3 | 否 | 0.9005 | **0.8385** | 0.9120 | **0.8605** |
| 固定：CLIP graybal ×3 | 否 | 0.8940 | 0.8048 | 0.9250 | 0.8524 |
| 固定：ConvNeXt-B 22k ×3 | 否 | 0.8842 | 0.8115 | 0.9029 | 0.8366 |

7. 固定组合里 val 最好的是 gray20 ×3（0.9062），比 CLIP ×3 高 0.4 个点；test 0.9175 略低于 CLIP ×3 的 0.9192，mean-class 略高。logit adjustment ×3 的 mean-class 最高（val 0.8385 / test 0.8605）。graybal ×3 的 test accuracy 最高（0.9250），但它在 val 上最低，按协议不能据此选它。
8. 贪心选择 val 0.9135 / test 0.9234，是从 48 个模型里在 1226 张 val 图上挑的，val 偏乐观，只作参考。
9. ConvNeXt-B 现在有 3 个 seed，含它的 3 个旧固定组合的数字跟着变了（例如“全部 22k ConvNeXt + CLIP”从 val 0.8948 / test 0.9110 变成 0.8923 / 0.9104）；其他旧组合和上次逐个一致。

**放进完整两阶段**（被采用的两个配方，3 个 seed 取平均；val 扫 27 组参数，test 只跑一次）

| 分类器 | val acc | val mean-class | test acc | test mean-class | test fear | test disgust | val 选出的参数 |
|---|---|---|---|---|---|---|---|
| CLIP ×3（第七轮，对照） | 0.9005 | 0.8158 | 0.9126 | 0.8369 | 0.595 | 0.700 | area, conf 0.25, margin 0.2 |
| **CLIP gray20 ×3** | **0.9070** | 0.8312 | **0.9126** | 0.8424 | 0.622 | 0.694 | area, conf 0.25, margin 0.2 |
| CLIP logit adjustment ×3 | 0.9013 | **0.8395** | 0.9071 | **0.8530** | 0.689 | 0.706 | area_conf, conf 0.05, margin 0.2 |
| 对照：CLIP ×3 + 按类偏置（推理时） | — | — | 0.9100 | 0.8698 | 0.838 | 0.800 | fear +2.25, disgust +0.75 |

10. **两阶段的推荐方案换成 CLIP gray20 ×3**：它是 val 上最好的两阶段方案（0.9070，比 CLIP ×3 高 0.65 个点）。test accuracy 和 CLIP ×3 一样是 0.9126，mean-class 0.8369 → 0.8424，fear 0.595 → 0.622，disgust precision 0.78 → 0.83。检测器、选框规则、推理量都不变。
11. logit adjustment ×3 的 mean-class 更高（0.8530），accuracy 低 0.55 个点，fear 0.689。要类别均衡时，CLIP ×3 上直接加推理时的按类偏置更强（mean-class 0.8698，accuracy 0.9100），而且不用重新训练，所以“均衡模式”仍推荐用偏置。
12. 结果在 `benchmark_results/RAF-DB/two_stage_detcrop/rafdb_detcrop_m20_224_clipb16_ft{gray20,la}_x3/`，已加进那里的 `summary_table.md`。


## 第九轮：把 CLIP gray20 ×3 蒸馏成单个模型（第 22–24 组，2026-12-05 准备，12-06 跑完并评测）

两阶段推荐的 CLIP gray20 ×3 推理要跑 3 个 ViT-B/16（1660S 上 3 张脸约 6 FPS）。单个 CLIP 约 15 FPS，但两阶段 test 低约 0.9 个点。这一轮看能不能用蒸馏，把 3 个模型的准确率装进 1 个模型里；顺带看更小的学生能拿到多少。

| 学生 | 任务 | 配方 = 基线配方 + 蒸馏 | 成对比较的基线（各 3 个 seed，已有） |
|---|---|---|---|
| CLIP ViT-B/16（同结构） | `clipb16_kd_s0/s1/s2` | `clip_ft_gray20_kd` | `clipb16_ftgray20_s0–s2`（val 均值 0.8915） |
| ConvNeXt-T 22k（中等） | `cnxt22k_kd_s0/s1/s2` | `aug_ft_kd` | `cnxt22k_augft_s0–s2`（0.8695） |
| MobileNetV3-L（轻量） | `mnv3l_kd_s0/s1/s2` | `aug_kd` | `mnv3l_aug_s0–s2`（0.8401） |

- **老师**：第八轮的 3 个 `clipb16_ftgray20`，概率取平均（固定组合里 val 最好，0.9062）。老师在同一个增强后的 batch（含 mixup / cutmix）上在线前向，不训练。
- **损失**：(1 − α) × 原来的交叉熵 + α × T² × CE(老师的 softmax(z/T), 学生的 softmax(z/T))，α = 0.7、T = 2。用的是常见取值，事先定好，不调。
- 除了蒸馏，每个学生的配方和它的基线完全一样，所以和基线按 seed 成对比较时，差别只来自蒸馏。
- 老师的输入归一化从它的 checkpoint 读，学生的输入先还原再换成老师的归一化。本机核对过：换算后和直接按 CLIP 归一化的差别在 2e-7 以内，老师输出也一致。
- **事先定好的判断方式**（看结果之前写下）：
  - 每种学生分别判断：3 个 seed 的 val accuracy 均值高于基线均值，就算蒸馏有用；同时报告 mean-class 和成对差。
  - CLIP 学生还要回答主问题：val 均值能不能接近老师 ×3（固定组合 val 0.9062；两阶段 val 0.9070）。如果蒸馏有用，按 val 选 1 个 CLIP 学生放进完整两阶段（val 选参数、test 只跑一次），和单个 CLIP、gray20 ×3 比准确率和 demo 帧率。
  - 轻量学生（ConvNeXt-T、MobileNetV3-L）如果蒸馏有用，也放进两阶段，和 YOLO11s（两阶段 test 0.8664，约 32 FPS）比。
  - test 每个模型只跑一次。
- **本机测过**（1660S；学生随机初始化代替下载，老师是真的；每种学生 64 张图、1 个 epoch）：老师能从 `cnn/export/` 或 `RAF-DB/teachers/` 找到并加载；3 种学生都能训练、导出、用 `load_exported` 加载；峰值显存 4.7 GB（batch 16）；通宵脚本开跑前会检查老师，缺了只去掉那几组。
- 粗估耗时（G4）：老师每步多 3 次 ViT-B/16 前向，每组 1–1.5 小时，3 组 3–5 小时。

Colab 上的步骤：
1. 把 `dataset/RAF-DB/cnn_baselines/drive_upload_RAF-DB/` 里的 `colab_train_cnn_baselines.py`、`colab_overnight_seeds.py`（覆盖）和 `colab_round9.ipynb`（新）上传到 `MyDrive/RAF-DB/`。
2. 老师：`MyDrive/RAF-DB/cnn/export/` 里第八轮的 3 个 `clipb16_ftgray20_s*_best.pt` 还在就不用管；不在的话，把本机 `runs/RAF-DB/colab_cnn_export/export/` 里这 3 个文件上传到 `MyDrive/RAF-DB/teachers/`。
3. 选 G4，打开 `colab_round9.ipynb` 依次运行（`--steps 22 23 24 15`；第 15 组如果第八轮已经跑完会自动跳过）。
4. 跑完下载 `MyDrive/RAF-DB/cnn/export/`；第 15 组有结果的话再下载 `MyDrive/RAF-DB/onestep_p2/export/`。

### 第九轮结果（Colab A100，2026-12-06；本机评测同日）

- **训练**：9 个任务全部完成，3 个老师都从 `cnn/export/` 加载（val 0.894 / 0.890 / 0.891，和第八轮一致）。A100 上 CLIP 学生每个 epoch 约 30 秒，早停后每个 19–25 分钟；ConvNeXt-T 23–53 分钟，MobileNetV3-L 20–26 分钟（按 history.csv 里每个 epoch 的秒数相加）。
- **存档**：导出在 `runs/RAF-DB/colab_cnn_export/export/`。下载下来的 `export/summary.json` 被同名的 onestep 汇总覆盖了，CNN 的 `summary.json` 里这 9 行是本机从 `history.csv` 重建的（带 `note` 字段）。
- **比较脚本**：`round9_compare.py`，输出 `benchmark_results/RAF-DB/cnn_baselines/round9/`（`round9_tables.md`、`round9_compare.json`）。`ensemble_eval.py` 加了 3 个固定组合（每种学生 3 个 seed 取平均）。

**判定（事先定好的规则：3 个 seed 的 val accuracy 均值高于同配方基线）**

| 学生 | 基线 | Δ val acc（s0 / s1 / s2） | 均值 | Δ val mean-class | Δ test acc | Δ test mean-class | 蒸馏有用？ |
|---|---|---|---|---|---|---|---|
| CLIP ViT-B/16 | `clipb16_ftgray20` | +1.14 / +0.82 / +0.73 | **+0.90** | +0.40 | +1.43 | +1.52 | 是 |
| ConvNeXt-T 22k | `cnxt22k_augft` | +0.73 / +0.65 / +1.31 | **+0.90** | +1.93 | +0.56 | +0.89 | 是 |
| MobileNetV3-L | `mnv3l_aug` | +0.08 / +0.33 / +1.06 | **+0.49** | +0.89 | +1.22 | +1.44 | 是 |

（单位是百分点。9 个成对差全部为正。）

**3 个 seed 的均值（裁脸分类，选框正确时）**

| 模型组 | val acc | val mean-class | test acc | test mean-class | test fear | test disgust |
|---|---|---|---|---|---|---|
| 老师 gray20 ×3（集成） | 0.9062 | 0.8254 | 0.9175 | 0.8481 | | |
| CLIP 学生 | 0.9005 | 0.8170 | **0.9185** | 0.8454 | 0.604 | 0.713 |
| CLIP gray20（基线） | 0.8915 | 0.8130 | 0.9042 | 0.8303 | 0.604 | 0.656 |
| ConvNeXt-T 22k 学生 | 0.8785 | 0.7978 | 0.8935 | 0.8180 | 0.604 | 0.671 |
| ConvNeXt-T 22k（基线） | 0.8695 | 0.7785 | 0.8879 | 0.8091 | 0.590 | 0.635 |
| MobileNetV3-L 学生 | 0.8450 | 0.7455 | 0.8621 | 0.7659 | 0.518 | 0.540 |
| MobileNetV3-L（基线） | 0.8401 | 0.7366 | 0.8500 | 0.7515 | 0.523 | 0.529 |

**结论**

1. **三种学生都按规则判定蒸馏有用**，9 个成对差都是正的。大的两个学生在 val 上都提高 0.9 个点。
2. **CLIP 学生几乎追上老师**：val 补上了基线到老师差距的 61%，test 均值 0.9185 反而略高于老师 ×3 的 0.9175。单个 `clipb16_kd_s0` 是 val 最高的单模型（0.9054，此前最高 0.8956），test 0.9208 也是所有单模型里最高的。推理量只有老师的三分之一。
3. **disgust 提高最明显**：CLIP 学生 test disgust 0.656 → 0.713；fear 持平（0.604）。蒸馏没有专门解决 fear，彩色 fear 仍在 0.38 左右。
4. **学生之间的集成没有更多收获**：CLIP 学生 ×3 的 val 0.9029，比单个最好的学生（0.9054）还低；test 0.9241。按 val 选出的集成是贪心组合 `clipb16_kd_s0 + clipb16_ftgray20_s2 + cnxt22k_augft320_s0 + clipb16_ftla_s2`（val 0.9152 / test 0.9195），只比老师 ×3 高一点，但要 4 个模型。
5. **完整两阶段**（`scripts/RAF-DB/two_stage/README.md` 的“第九轮蒸馏学生”一节）：CLIP 学生 val 0.8997 / test 0.9166；推荐方案仍是 gray20 ×3（val 0.9070），单模型方案换成 CLIP 学生；ConvNeXt-T 学生 test 0.8990、3 张脸约 26 FPS，成为介于 YOLO11s 和 CLIP 之间的新选择；MobileNetV3-L 学生仍不如 YOLO11s。
