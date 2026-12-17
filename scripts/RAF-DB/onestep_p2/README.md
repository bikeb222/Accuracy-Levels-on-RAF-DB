# 高分辨率对照：one-step 加 P2 检测层（第七轮，2026-12-03）

想回答的问题：表情之间的差别很细微，用分辨率更高的特征图来预测，表情识别能不能更准。这里在 one-step 检测模型上检验：给 YOLOv8n 加一个 stride 4 的 P2 检测层。同一晚在裁脸分类上也做了一个对照（ConvNeXt-T 22k 输入 320），见 `../cnn_baselines/README.md` 的"第七轮"一节。

## 文件

| 文件 | 作用 |
|---|---|
| `prepare_onestep_det_v1.py` | 从统一划分生成检测数据（官方人脸框 + 表情类别），核对后打包 Colab 用的 zip |
| `colab/colab_train_onestep_p2.py` | Colab 训练（两组 × 3 个 seed，可选全量加载参照组）；自动续训，已完成的任务跳过 |
| `colab/colab_round7_onestep.ipynb` | 会话 A 的 notebook（通过 `colab_overnight_seeds.py --steps 9 12 13` 运行） |
| `eval_onestep_p2.py` | 本机评测：在 val 上选 conf，test 只跑一次；统计检测层、计算量和延迟 |

## 数据（已生成，2026-12-03）

`dataset/RAF-DB/onestep_p2/data/rafdb_onestep_det_v1/`，共 15339 张（train 11045 / val 1226 / test 3068），和 `splits/rafdb_split_v1.csv` 逐张一致。

- 标签：官方人脸框，class 按 RAF-DB 官方顺序。test 的 3068 个标签和 benchmark 的官方框检测数据逐字一致。
- 长边大于 640 的图（6641 张）事先用 LANCZOS 缩到 640，其余原样复制。训练和评测都是 imgsz 640，这些图反正会被缩小；归一化坐标不受影响。
- 没有图片带 EXIF 方向标记。
- 上传用的 zip 只含 train/val：`rafdb_onestep_det_v1.zip`，420763409 字节，MD5 `0343f5de9f1cb6687a34a011643336fc`。

## 设计

| | 对照 `v8n_bb` | P2 `v8np2_bb` |
|---|---|---|
| 配置 | `yolov8n.yaml` | `yolov8n-p2.yaml` |
| 检测层 stride | 8 / 16 / 32 | 4 / 8 / 16 / 32 |
| 参数量 / GFLOPs（640） | 3.01M / 8.1 | 3.17M / 15.0 |
| 本机 1660S 延迟（batch 1，fp16） | 约 16 ms | 约 26 ms |

- **初始化**：两组都只从 `yolov8n.pt` 加载 backbone（model.0–9，共 162 个张量，两份配置这部分完全相同），neck 和检测头随机初始化。P2 版在 neck 里插了新层，层号整体后移，backbone 以外的部分都对不上，所以对照组也只加载 backbone。开始训练时会再逐个张量核对一遍，结果写在 `init_check.json`，有不一致就停止。
- **分类分支宽度**：Ultralytics 检测头的分类分支宽度 = max(第一个检测层的通道数, 类别数)。官方 p2 配置的第一个检测层是 P2，n 号只有 32 通道，结果所有检测层的分类分支都从 64 降到 32，等于多改了一个变量。这里把 P2 版固定成 64，和对照组一样。这个设置写在模型 yaml 的 `head_cls_width` 里，续训和导出后都保留，加载时不需要额外代码。
- **训练参数**：imgsz 640、mosaic 0、scale 0.5、fliplr 0.5、translate 0.1，和原 one-step 一样；optimizer auto（Ultralytics 8.4.13 在这个步数下选的是 MuSGD，lr 0.01，并把 warmup_bias_lr 改成 0；两组相同）。两组 batch 都是 64。为了一晚能跑完，epochs 从 300 改成 100、patience 30（原来那次在第 82 个 epoch 达到最好）。
- **seed**：每组 3 个 seed，按 seed 成对跑（P2 s0 → 对照 s0 → P2 s1 → …），中途停下也是成对的结果。
- **参照（可选）**：`v8n_full_s0`，常规做法，`yolov8n.pt` 能对上的权重全部加载（对上了 319/355 个张量，对不上的是 7 类和 COCO 80 类不同的分类层）。用来看只加载 backbone 损失多少。
- **耗时（L4 实测）**：每个 epoch，对照组约 78 秒，P2 版约 136 秒。每个任务（早停后 87–100 个 epoch）对照组约 1.9–2.2 小时，P2 版约 3.4–3.8 小时；6 个任务一共约 16.7 小时，一晚跑不完，是在 12-04 白天跑完的。

## 评测（`eval_onestep_p2.py`）

```bash
python scripts/RAF-DB/onestep_p2/eval_onestep_p2.py --export-dir runs/RAF-DB/colab_onestep_p2_export/export
```

- 推理：两组完全相同。图片先做正方形 letterbox 到 640（和训练时一样），不做 NMS，直接取所有 anchor 里类别分数最高的那个；NMS 不会去掉分数最高的框，所以它就是"置信度最高的框"。
- conf 只影响"有没有检出"（最高分低于 conf 就算没检出、判错），在 val 上选，test 只跑一次。
- 报告 top1、mean-class、每类准确率（重点看 fear / disgust）、top1_iou50、没检出的张数，以及参数量、GFLOPs、延迟、按组的 seed 均值 ± 标准差、同 seed 的成对差。
- **检测层统计怎么看**：会统计 top-1 框来自哪个检测层。原 one-step 模型 99.9% 的 top-1 框来自 P5，因为 RAF-DB 的脸都很大。P2 版里 P3/P4/P5 的输出也是从 P2 那一层逐级下采样再融合得到的，所以即使 top-1 框全来自 P5，高分辨率特征也已经参与了预测。"框不来自 P2"只说明最终判断是哪一层的检测头做的，不说明 P2 没起作用。
- **流程核对**：原来的 one-step 模型用这个流程算出 test top1 0.8299（top1_iou50 0.8263），原 benchmark 用 Ultralytics 的 predict 是 0.8276 / 0.8240，相差约 7 张图（原 benchmark 用的是矩形 letterbox）。

结果写在 `benchmark_results/RAF-DB/onestep_p2/`。

## 已在本机验证（2026-12-03，1660S）

本机没有 `yolov8n.pt`，测试时用同结构的随机权重文件代替（不下载）。Colab 上会自动下载真正的 `yolov8n.pt`，还有 Ultralytics AMP 检查用的模型。

- 两组各用 2% 的训练图训练 1–3 个 epoch：backbone 162/162 个张量加载并核对一致；检测层 stride 正确；分类分支宽度两组都是 64；导出的 best.pt 类别顺序是 RAF-DB 顺序。
- 训练中途强制中断后再运行：从 `last.pt` 续训到结束，437/437 个张量恢复，导出的模型仍是 64 宽的分类分支。
- 全量加载参照组可以正常训练。
- 通宵脚本 `colab_overnight_seeds.py` 按 Colab 的方式（本机模拟 Drive 文件夹）跑通了 one-step 组和 CNN 组，导出和日志都正常。
- 评测脚本在上面这些模型和原 one-step 模型上跑通（见上面的流程核对）。

## 结果（Colab L4，2026-12-03 夜到 12-04 晚，6 个任务全部完成；本机评测 2026-12-04）

- 导出在 `runs/RAF-DB/colab_onestep_p2_export/export/`；Drive 上的 run 目录（训练曲线图、results.csv、args.yaml 等）在同级的 `drive_runs/`，163 个文件按 MD5 核对过。2026-12-04 清理时，`weights/` 里的 `last.pt` 和与 export 重复的 `best.pt` 已移到回收站。评测结果在 `benchmark_results/RAF-DB/onestep_p2/`（`summary.json`、`summary_table.md`、`predictions/`）。
- 训练核对：6 个任务的 `init_check.json` 都是 backbone 162/162 个张量一致、分类分支宽度 64、检测层 stride 正确。导出的 best.pt 类别是 RAF-DB 顺序，和 run 目录里的 `weights/best.pt` 逐字节相同。
- 可选参照 `v8n_full_s0` 当时没跑，2026-12-06 补跑完成，见最后一节。
- `v8np2_bb_s0` 在第 2 个 epoch 后断线续训过一次。续训后 `args.yaml` 里 `warmup_bias_lr` 是 0.0，新任务是 0.1，但这不是设置变了。optimizer auto 会把它改成 0，而新任务的 `args.yaml` 是在这之前写的。两组的 `last.pt` 里记录的都是 0，所以续训前后一致。

### 每个任务

best.pt 按 Ultralytics 的检测 fitness 选（主要看 mAP50-95），不是按 top1 选。conf 在 val 上选，6 个模型都选到 0.25（0.001–0.25 的 val top1 完全一样，0.5 时下降）。

| 任务 | 最好 epoch / 共跑 | L4 每 epoch | val mAP50 | val top1 | val mean-class | test top1 | test mean-class | test 没检出 |
|---|---|---|---|---|---|---|---|---|
| `v8n_bb_s0` | 57 / 87 | 78 s | 0.800 | 0.8271 | 0.7366 | 0.8360 | 0.7369 | 4 |
| `v8n_bb_s1` | 57 / 87 | 78 s | 0.815 | 0.8336 | 0.7446 | 0.8462 | 0.7456 | 7 |
| `v8n_bb_s2` | 68 / 99 | 79 s | 0.810 | 0.8287 | 0.7415 | 0.8445 | 0.7534 | 6 |
| `v8np2_bb_s0` | 65 / 95 | 137 s | 0.794 | 0.8238 | 0.7303 | 0.8435 | 0.7462 | 10 |
| `v8np2_bb_s1` | 60 / 90 | 136 s | 0.788 | 0.8132 | 0.7055 | 0.8393 | 0.7341 | 6 |
| `v8np2_bb_s2` | 71 / 100 | 136 s | 0.794 | 0.8100 | 0.7146 | 0.8507 | 0.7590 | 4 |

### 按组（3 个 seed）

| 组 | val top1 | val mean-class | test top1 | test mean-class | 参数量 | GFLOPs（640） | 1660S 延迟（batch 1，fp16） | L4 训练每 epoch |
|---|---|---|---|---|---|---|---|---|
| 对照 `v8n_bb` | **0.8298 ± 0.0034** | **0.7409** | 0.8422 ± 0.0054 | 0.7453 | 3.01M | 8.1 | 15.8 ms | 78 s |
| P2 `v8np2_bb` | 0.8157 ± 0.0073 | 0.7168 | 0.8445 ± 0.0058 | 0.7464 | 3.18M | 15.0 | 26.0–26.9 ms | 136 s |

- 同 seed 成对差（P2 − 对照）：
  - val top1：−0.33 / −2.04 / −1.88 个点，平均 −1.41；
  - test top1：+0.75 / −0.68 / +0.62 个点，平均 +0.23。
- 两类细微表情的 3 个 seed 均值（对照 → P2）：
  - fear：val 0.583 → 0.500，test 0.545 → 0.563；
  - disgust：val 0.449 → 0.421，test 0.469 → 0.444。
  - test 里 fear 只有 74 张、disgust 160 张，1–2 个点只相当于 1–4 张图。
- top-1 框来自哪个检测层：两组 6 个模型在 test 上都是 100% 来自 P4（stride 16）。另用 Detect 层自己记录的每个 anchor 的 stride，在 64 张 val 图上独立核对过，结论一样。原 one-step 模型是 99.9% 来自 P5。

### 结论

1. **按协议（在 val 上做决定），P2 不采用。**
   - val top1 上，3 个 seed 都低于同 seed 的对照，平均低 1.4 个点；val mean-class 平均低 2.4 个点。
   - Ultralytics 自己算的 val mAP50 也是 3 个 seed 全部更低（均值 0.792 对 0.808）。
2. **test 上两组差不多，看不出 P2 有可靠的提升。**
   - P2 的 test 均值高 0.23 个点，但成对差有正有负，平均差比 seed 之间的标准差（约 0.55 个点）还小。
   - val 和 test 的方向不一致，说明这点差别基本是噪声。test 只看一次，不能拿它推翻 val 的结论。
3. **重点关注的 fear / disgust 也没有改善。** val 上两类都更低；test 上 fear 高 1.8 个点、disgust 低 2.5 个点，都只差几张图。
4. **代价很明显。** 计算量是对照的 1.85 倍，本机延迟是 1.7 倍（约 26.5 ms 对 15.8 ms），L4 上训练时间是 1.74 倍（每个任务约 3.5 小时对 2 小时）。
5. **检测层统计。** P2 版的 P2、P3 检测头从来没有给出过 top-1 框，最终判断都在 P4。前面说过，这本身不能说明 P2 特征没参与，因为它们会经自下而上的路径融合进 P4。但结合准确率没有提升，结论是：对 RAF-DB 这种大脸，更细的特征图对 one-step 表情识别没有帮助。
6. **附带：只加载 backbone、训练 100 epoch 的对照组，test 均值 0.842，高于原 one-step 模型。**
   - 原模型用同一评测流程是 0.830。但两者的初始化和训练过程都不同，不作正式比较。
   - one-step 仍明显低于裁脸分类：YOLO11s 3 个 seed 均值 test 0.867，ConvNeXt / CLIP 单模型 0.88–0.89。

## 补跑：全量加载参照 `v8n_full_s0`（Colab A100，2026-12-06；本机评测同日）

第九轮那晚顺带跑完（通宵脚本第 15 组）。`yolov8n.pt` 能对上的权重全部加载，其余设置和对照组 `v8n_bb` 完全一样（100 epoch、patience 30、batch 64）。导出和 run 目录已加进 `runs/RAF-DB/colab_onestep_p2_export/`（`export/` 和 `drive_runs/v8n_full_s0/`，`weights/` 没有复制：best.pt 和 export 里的逐字节相同）。

- 训练：第 51 个 epoch 最好，共跑 81 个 epoch（早停），A100 上 31 分钟。val mAP50 0.830（对照组 0.800–0.815）。
- 重新评测了全部 7 个模型：6 个旧模型的准确率和之前逐项相同，延迟差 0.1 ms 以内。

| | val top1 | val mean-class | test top1 | test mean-class | test 没检出 | top-1 框所在层 |
|---|---|---|---|---|---|---|
| `v8n_full_s0` | **0.8409** | 0.7435 | **0.8517** | 0.7542 | 3 | P5 100% |
| 对照 `v8n_bb`（3 seed 均值） | 0.8298 | 0.7409 | 0.8422 | 0.7453 | 4–7 | P4 100% |
| 同 seed 的 `v8n_bb_s0` | 0.8271 | 0.7366 | 0.8360 | 0.7369 | 4 | P4 100% |

- **全量加载更好**：val 比对照组均值高 1.1 个点（比同 seed 高 1.4 个点），也高于对照组 3 个 seed 里最好的那个（0.8336）；test 高约 1 个点。只有 1 个 seed，差距和 seed 间的波动（约 0.5 个点）相比不算大，但方向在 val、test 和 mAP50 上一致。说明只加载 backbone 会损失约 1 个点，检测头的 COCO 预训练权重对表情检测也有用。
- **top-1 框改成全部来自 P5**，和原 one-step 模型一样；只加载 backbone 的模型全部来自 P4。说明选哪一层做最终判断主要取决于初始化，不影响上面 P2 的结论。
- **one-step 仍明显低于两阶段**：0.852 对 YOLO11s 两阶段 0.866、CLIP gray20 ×3 两阶段 0.913。
