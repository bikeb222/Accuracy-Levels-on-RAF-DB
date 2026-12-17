| model | val acc | val mean-class | test acc | test mean-class | test 官方框裁脸 | 选中参数 (val) |
|---|---|---|---|---|---|---|
| rafdb_detcrop_m20_224_v8n_s0 | 0.8246 | 0.7208 | 0.8396 | 0.7379 | 0.8507 | area_conf, conf 0.05, margin 0.1 |
| rafdb_detcrop_m20_224_v8n_s1 | 0.8303 | 0.7134 | 0.8475 | 0.7555 | 0.8576 | area, conf 0.05, margin 0.1 |
| rafdb_detcrop_m20_224_v8n_s2 | 0.8352 | 0.7492 | 0.8576 | 0.7707 | 0.8550 | area_conf, conf 0.05, margin 0.1 |
| rafdb_detcrop_m20_224_v8s_s0 | 0.8499 | 0.7484 | 0.8533 | 0.7679 | 0.8582 | area, conf 0.25, margin 0.1 |
| rafdb_detcrop_m20_224_y11n_s0 | 0.8475 | 0.7530 | 0.8592 | 0.7695 | 0.8598 | area_conf, conf 0.05, margin 0.1 |
| rafdb_detcrop_m20_224_y11s_s0 | 0.8564 | 0.7660 | 0.8664 | 0.7807 | 0.8726 | area_conf, conf 0.05, margin 0.1 |
| rafdb_detcrop_m20_224_clipb16_ft_s2（CLIP ViT-B/16 单个） | 0.8980 | 0.8146 | 0.9038 | 0.8287 | 0.9107 | area, conf 0.05, margin 0.2 |
| rafdb_detcrop_m20_224_clipb16_ft_x3（CLIP ViT-B/16 ×3，概率取平均） | 0.9005 | 0.8158 | 0.9126 | 0.8369 | 0.9198 | area, conf 0.25, margin 0.2 |
| rafdb_detcrop_m20_224_clipb16_ftgray20_x3（CLIP gray20 ×3，第八轮） | 0.9070 | 0.8312 | 0.9126 | 0.8424 | 0.9185 | area, conf 0.25, margin 0.2 |
| rafdb_detcrop_m20_224_clipb16_ftla_x3（CLIP logit adjustment ×3，第八轮） | 0.9013 | 0.8395 | 0.9071 | 0.8530 | 0.9120 | area_conf, conf 0.05, margin 0.2 |
| rafdb_detcrop_m20_224_clipb16_kd_s0（CLIP 蒸馏学生，单个，第九轮） | 0.8997 | 0.8157 | 0.9166 | 0.8467 | 0.9195 | area_conf, conf 0.05, margin 0.2 |
| rafdb_detcrop_m20_224_cnxt22k_kd_s2（ConvNeXt-T 22k 蒸馏学生，第九轮） | 0.8915 | 0.8100 | 0.8990 | 0.8235 | 0.9048 | area_conf, conf 0.05, margin 0.1 |
| rafdb_detcrop_m20_224_mnv3l_kd_s2（MobileNetV3-L 蒸馏学生，第九轮） | 0.8507 | 0.7374 | 0.8618 | 0.7492 | 0.8628 | area_conf, conf 0.05, margin 0.1 |

原图分类主线（整图, imgsz 640）: val 0.8613 / test 0.8699

CLIP ×3 加 fear / disgust 按类偏置（val 上选出 fear +2.25、disgust +0.75）：test 0.9100 / mean-class 0.8698，见 `rafdb_detcrop_m20_224_clipb16_ft_x3/class_bias/` 和 two_stage README。表里各行都不加偏置。

CLIP 各行由 `benchmark_two_stage_detcrop.py --classifier-kind cnn` 单独跑出（2026-12-04 / 12-05，yolo conda 环境），`run_benchmarks_from_export.py` 只处理 YOLO 导出，重跑它会覆盖本表，需要再把这几行加回来。CLIP ×3 在 val 上有 4 组参数并列 0.9005，单个 CLIP 有 2 组并列 0.8980，都按脚本规则取第一组。

第八轮（2026-12-05）：gray20 ×3 是 val 上最好的两阶段方案（val 0.9070），test 0.9126 和 CLIP ×3 相同、mean-class 高 0.55 个点；val 上有 4 组参数并列，取第一组。logit adjustment ×3 的 mean-class 最高（0.8530），accuracy 低 0.55 个点。说明见 two_stage README 的“第八轮配方放进完整两阶段”一节。

第九轮（2026-12-06）：把 gray20 ×3 蒸馏成单个模型，每种学生按裁脸 val 选 1 个放进两阶段。CLIP 学生 val 0.8997（低于 gray20 ×3 的 0.9070，所以推荐方案不变），test 0.9166 是表里最高的，推理量和单个 CLIP 一样（1660S 上 3 张脸约 15 FPS），取代 `clipb16_ft_s2` 作为单模型方案。ConvNeXt-T 学生 test 0.8990，3 张脸约 26 FPS，是比 YOLO11s（0.8664，约 33 FPS）准很多、只慢一点的中间方案。MobileNetV3-L 学生 val、test 都低于 YOLO11s。ConvNeXt-T 学生 val 有 2 组参数并列、MobileNetV3-L 有 3 组，按脚本规则取第一组。说明见 two_stage README 的“第九轮蒸馏学生放进完整两阶段”一节。
