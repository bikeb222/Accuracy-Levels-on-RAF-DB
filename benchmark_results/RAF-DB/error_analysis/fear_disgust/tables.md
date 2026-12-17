# fear / disgust 错误分析：自动生成的表

由 `scripts/RAF-DB/analysis/fear_disgust_errors.py` 生成。“裁脸”指裁脸数据（选框正确时）上的概率；“两阶段”是完整流程的逐张预测；k/37 是 37 个裁脸分类器里判对的个数。

## 训练集各类张数（统一划分 v1）

| surprise | fear | disgust | happiness | sadness | anger | neutral |
|---|---|---|---|---|---|---|
| 1161（10.5%） | 253（2.3%） | 645（5.8%） | 4295（38.9%） | 1784（16.2%） | 635（5.7%） | 2272（20.6%） |

## val · fear：错到哪里、谁被错判成它

| 预测器 | 真实张数 | recall | 预测成它的张数 | precision | fear 被判成 | 被判成 fear 的其实是 |
|---|---|---|---|---|---|---|
| crop CLIP x3 | 28 | 0.4286 | 14 | 0.8571 | surprise 7, disgust 4, happiness 2, anger 2, sadness 1 | disgust 1, sadness 1 |
| crop clipb16_ft_s0 | 28 | 0.4643 | 14 | 0.9286 | surprise 8, disgust 3, happiness 2, anger 2 | sadness 1 |
| crop clipb16_ft_s1 | 28 | 0.5 | 19 | 0.7368 | surprise 6, disgust 4, happiness 3, anger 1 | sadness 2, disgust 1, anger 1, neutral 1 |
| crop clipb16_ft_s2 | 28 | 0.4286 | 15 | 0.8 | surprise 8, disgust 4, anger 2, happiness 1, sadness 1 | disgust 2, anger 1 |
| two-stage YOLO11s | 28 | 0.5714 | 19 | 0.8421 | happiness 4, surprise 4, disgust 2, neutral 1, sadness 1 | anger 2, disgust 1 |
| two-stage CLIP s2 | 28 | 0.4643 | 16 | 0.8125 | surprise 7, disgust 4, happiness 2, anger 1, sadness 1 | disgust 2, anger 1 |
| two-stage CLIP x3 | 28 | 0.4286 | 14 | 0.8571 | surprise 7, disgust 4, happiness 3, anger 1, sadness 1 | disgust 1, sadness 1 |

## val · disgust：错到哪里、谁被错判成它

| 预测器 | 真实张数 | recall | 预测成它的张数 | precision | disgust 被判成 | 被判成 disgust 的其实是 |
|---|---|---|---|---|---|---|
| crop CLIP x3 | 72 | 0.6944 | 71 | 0.7042 | neutral 8, anger 5, happiness 3, sadness 3, surprise 2, fear 1 | sadness 7, fear 4, neutral 4, happiness 3, anger 2, surprise 1 |
| crop clipb16_ft_s0 | 72 | 0.6667 | 72 | 0.6667 | sadness 7, neutral 6, anger 5, surprise 4, happiness 2 | sadness 9, neutral 6, happiness 4, fear 3, anger 2 |
| crop clipb16_ft_s1 | 72 | 0.6806 | 72 | 0.6806 | sadness 8, neutral 6, anger 4, happiness 2, surprise 2, fear 1 | sadness 7, neutral 5, fear 4, happiness 4, anger 3 |
| crop clipb16_ft_s2 | 72 | 0.6528 | 69 | 0.6812 | neutral 10, happiness 5, sadness 3, anger 3, surprise 2, fear 2 | sadness 6, happiness 5, fear 4, neutral 3, surprise 2, anger 2 |
| two-stage YOLO11s | 72 | 0.5833 | 60 | 0.7 | neutral 14, sadness 6, happiness 4, anger 4, surprise 1, fear 1 | sadness 8, anger 5, fear 2, happiness 2, neutral 1 |
| two-stage CLIP s2 | 72 | 0.6806 | 71 | 0.6901 | neutral 9, happiness 4, sadness 3, anger 3, surprise 2, fear 2 | sadness 7, happiness 5, fear 4, surprise 2, anger 2, neutral 2 |
| two-stage CLIP x3 | 72 | 0.7083 | 73 | 0.6986 | neutral 7, anger 5, surprise 3, sadness 3, happiness 2, fear 1 | sadness 8, fear 4, happiness 4, neutral 3, anger 2, surprise 1 |

## val · 37 个裁脸分类器里判对的个数 k

| 类别 | 张数 | 平均 k | k=0 | k≤9 | k≥28 | k=37 |
|---|---|---|---|---|---|---|
| fear | 28 | 17.32 | 0.3214 | 0.4286 | 0.3571 | 0.25 |
| disgust | 72 | 20.94 | 0.0417 | 0.2222 | 0.375 | 0.0556 |
| other 5 classes | 1126 | 32.44 | 0.0115 | 0.056 | 0.8401 | 0.579 |

## val · CLIP ×3 裁脸错误里真类的排名

| 类别 | 错误数 | 真类排第 2 | 排第 3 及以后 | 真类概率中位数 | 预测类概率中位数 |
|---|---|---|---|---|---|
| fear | 16 | 6 | 10 | 0.047 | 0.691 |
| disgust | 22 | 12 | 10 | 0.158 | 0.503 |

## val · 3 个 CLIP seed 是否一致

| 类别 | 3 个都对 | 有对有错 | 3 个都错 |
|---|---|---|---|
| fear | 11 | 4 | 13 |
| disgust | 36 | 23 | 13 |

## test · fear：错到哪里、谁被错判成它

| 预测器 | 真实张数 | recall | 预测成它的张数 | precision | fear 被判成 | 被判成 fear 的其实是 |
|---|---|---|---|---|---|---|
| crop CLIP x3 | 74 | 0.5946 | 48 | 0.9167 | surprise 16, sadness 7, happiness 3, anger 3, neutral 1 | surprise 2, happiness 1, sadness 1 |
| crop clipb16_ft_s0 | 74 | 0.5135 | 45 | 0.8444 | surprise 19, sadness 6, anger 6, happiness 4, neutral 1 | surprise 4, sadness 2, happiness 1 |
| crop clipb16_ft_s1 | 74 | 0.5676 | 50 | 0.84 | surprise 16, sadness 8, happiness 3, anger 3, neutral 1, disgust 1 | surprise 3, anger 3, disgust 1, neutral 1 |
| crop clipb16_ft_s2 | 74 | 0.6081 | 50 | 0.9 | surprise 15, sadness 6, happiness 3, anger 3, neutral 2 | surprise 2, sadness 2, happiness 1 |
| two-stage YOLO11s | 74 | 0.5676 | 52 | 0.8077 | surprise 12, sadness 6, happiness 6, neutral 5, anger 3 | surprise 5, happiness 2, sadness 1, anger 1, neutral 1 |
| two-stage CLIP s2 | 74 | 0.6081 | 50 | 0.9 | surprise 14, sadness 6, neutral 3, happiness 3, anger 3 | surprise 2, sadness 2, happiness 1 |
| two-stage CLIP x3 | 74 | 0.5946 | 48 | 0.9167 | surprise 16, sadness 7, happiness 3, anger 3, neutral 1 | surprise 3, happiness 1 |
| full-image mainline | 74 | 0.6216 | 56 | 0.8214 | surprise 11, sadness 7, neutral 5, happiness 5 | surprise 3, anger 3, sadness 2, happiness 1, neutral 1 |

## test · disgust：错到哪里、谁被错判成它

| 预测器 | 真实张数 | recall | 预测成它的张数 | precision | disgust 被判成 | 被判成 disgust 的其实是 |
|---|---|---|---|---|---|---|
| crop CLIP x3 | 160 | 0.7063 | 141 | 0.8014 | neutral 16, happiness 13, sadness 9, surprise 5, anger 4 | neutral 8, happiness 7, anger 6, sadness 5, surprise 2 |
| crop clipb16_ft_s0 | 160 | 0.6813 | 158 | 0.6899 | neutral 17, happiness 12, anger 9, sadness 9, surprise 4 | happiness 14, neutral 12, sadness 10, anger 7, surprise 6 |
| crop clipb16_ft_s1 | 160 | 0.6687 | 133 | 0.8045 | sadness 22, neutral 14, happiness 10, anger 4, surprise 2, fear 1 | happiness 8, neutral 8, anger 5, sadness 3, surprise 1, fear 1 |
| crop clipb16_ft_s2 | 160 | 0.6937 | 144 | 0.7708 | neutral 18, happiness 13, sadness 9, surprise 5, anger 4 | neutral 13, sadness 8, anger 6, happiness 4, surprise 2 |
| two-stage YOLO11s | 160 | 0.5813 | 130 | 0.7154 | neutral 21, sadness 20, happiness 14, anger 7, surprise 5 | happiness 11, sadness 11, anger 7, neutral 5, surprise 3 |
| two-stage CLIP s2 | 160 | 0.6813 | 146 | 0.7466 | neutral 20, happiness 13, sadness 9, surprise 5, anger 4 | neutral 15, sadness 9, happiness 6, anger 6, surprise 1 |
| two-stage CLIP x3 | 160 | 0.7 | 144 | 0.7778 | neutral 17, happiness 13, sadness 9, surprise 5, anger 4 | neutral 10, sadness 7, anger 7, happiness 6, surprise 2 |
| full-image mainline | 160 | 0.6375 | 154 | 0.6623 | neutral 24, sadness 13, happiness 11, anger 5, surprise 5 | neutral 14, sadness 13, happiness 9, anger 9, surprise 7 |

## test · 37 个裁脸分类器里判对的个数 k

| 类别 | 张数 | 平均 k | k=0 | k≤9 | k≥28 | k=37 |
|---|---|---|---|---|---|---|
| fear | 74 | 20.59 | 0.2027 | 0.3514 | 0.4865 | 0.2568 |
| disgust | 160 | 20.6 | 0.05 | 0.25 | 0.375 | 0.0437 |
| other 5 classes | 2834 | 32.85 | 0.006 | 0.0427 | 0.8462 | 0.5681 |

## test · CLIP ×3 裁脸错误里真类的排名

| 类别 | 错误数 | 真类排第 2 | 排第 3 及以后 | 真类概率中位数 | 预测类概率中位数 |
|---|---|---|---|---|---|
| fear | 30 | 12 | 18 | 0.118 | 0.651 |
| disgust | 47 | 32 | 15 | 0.182 | 0.579 |

## test · 3 个 CLIP seed 是否一致

| 类别 | 3 个都对 | 有对有错 | 3 个都错 |
|---|---|---|---|
| fear | 35 | 14 | 25 |
| disgust | 80 | 54 | 26 |

## 只在 val 上：给 fear 的 log 概率加偏置（CLIP ×3 裁脸）

| 偏置 | 预测成 fear 的张数 | recall | precision | 总 accuracy | mean-class |
|---|---|---|---|---|---|
| 0.0 | 14 | 0.4286 | 0.8571 | 0.9021 | 0.8136 |
| 0.25 | 17 | 0.4643 | 0.7647 | 0.9021 | 0.8166 |
| 0.5 | 18 | 0.5 | 0.7778 | 0.9029 | 0.8217 |
| 0.75 | 20 | 0.5357 | 0.75 | 0.9029 | 0.8261 |
| 1.0 | 22 | 0.5357 | 0.6818 | 0.9021 | 0.8258 |
| 1.25 | 23 | 0.5714 | 0.6957 | 0.9029 | 0.8309 |
| 1.5 | 25 | 0.5714 | 0.64 | 0.9013 | 0.8296 |
| 1.75 | 29 | 0.6071 | 0.5862 | 0.9005 | 0.832 |
| 2.0 | 33 | 0.6429 | 0.5455 | 0.9005 | 0.836 |
| 2.25 | 34 | 0.6429 | 0.5294 | 0.8997 | 0.8349 |
| 2.5 | 39 | 0.7143 | 0.5128 | 0.8989 | 0.8417 |
| 2.75 | 58 | 0.7143 | 0.3448 | 0.8899 | 0.8298 |
| 3.0 | 72 | 0.7143 | 0.2778 | 0.8834 | 0.8222 |

## 只在 val 上：给 disgust 的 log 概率加偏置（CLIP ×3 裁脸）

| 偏置 | 预测成 disgust 的张数 | recall | precision | 总 accuracy | mean-class |
|---|---|---|---|---|---|
| 0.0 | 71 | 0.6944 | 0.7042 | 0.9021 | 0.8136 |
| 0.25 | 79 | 0.7639 | 0.6962 | 0.9046 | 0.8221 |
| 0.5 | 84 | 0.8056 | 0.6905 | 0.9054 | 0.8254 |
| 0.75 | 89 | 0.8056 | 0.6517 | 0.9013 | 0.8218 |
| 1.0 | 95 | 0.8194 | 0.6211 | 0.8989 | 0.8215 |
| 1.25 | 101 | 0.8472 | 0.604 | 0.898 | 0.8236 |
| 1.5 | 108 | 0.8889 | 0.5926 | 0.8989 | 0.8287 |
| 1.75 | 118 | 0.9306 | 0.5678 | 0.8972 | 0.8309 |
| 2.0 | 136 | 0.9444 | 0.5 | 0.8858 | 0.8172 |
| 2.25 | 151 | 0.9583 | 0.457 | 0.8777 | 0.8111 |
| 2.5 | 165 | 0.9861 | 0.4303 | 0.8703 | 0.807 |
| 2.75 | 195 | 0.9861 | 0.3641 | 0.8483 | 0.7854 |
| 3.0 | 226 | 1.0 | 0.3186 | 0.8312 | 0.7706 |

## val+test · fear 按属性切片（CLIP ×3 裁脸，准确率和张数）

- 人脸大小三分位（官方框面积开方，像素）：170.6 / 360.6
- age: 20-39 0.56（75），4-19 0.38（8），40-69 0.61（18），70+ 0.00（1）
- gender: female 0.53（53），male 0.57（49）
- race: African-American 0.57（7），Asian 0.43（14），Caucasian 0.57（81）
- gray: color 0.30（57），gray 0.87（45）
- face_size: large 0.85（34），medium 0.47（34），small 0.32（34）

## val+test · disgust 按属性切片（CLIP ×3 裁脸，准确率和张数）

- 人脸大小三分位（官方框面积开方，像素）：96.0 / 223.6
- age: 0-3 0.43（7），20-39 0.73（151），4-19 0.52（25），40-69 0.83（41），70+ 0.25（8）
- gender: female 0.74（129），male 0.66（100），unsure 0.67（3）
- race: African-American 0.71（14），Asian 0.72（40），Caucasian 0.70（178）
- gray: color 0.73（201），gray 0.55（31）
- face_size: large 0.70（77），medium 0.73（78），small 0.68（77）

## 训练集年龄段构成

| 类别 | 0-3 | 4-19 | 20-39 | 40-69 | 70+ |
|---|---|---|---|---|---|
| fear | 13（5%） | 17（7%） | 171（68%） | 46（18%） | 6（2%） |
| disgust | 18（3%） | 71（11%） | 427（66%） | 113（18%） | 16（2%） |
| all | 1155（10%） | 1962（18%） | 5866（53%） | 1725（16%） | 337（3%） |

## test：原图分类主线 vs 两阶段 CLIP ×3

| 类别 | 张数 | 都对 | 只有主线对 | 只有 CLIP ×3 对 | 都错 |
|---|---|---|---|---|---|
| fear | 74 | 37 | 9 | 7 | 21 |
| disgust | 160 | 83 | 19 | 29 | 29 |

## 黑白图占比（按原图判定：缩到 96px 后通道差均值 < 4）

| 划分 | surprise | fear | disgust | happiness | sadness | anger | neutral | 全体 |
|---|---|---|---|---|---|---|---|---|
| train | 12% | 50% | 14% | 9% | 25% | 22% | 16% | 15% |
| val | 10% | 39% | 7% | 8% | 27% | 24% | 15% | 14% |
| test | 7% | 46% | 16% | 8% | 24% | 22% | 17% | 15% |

## val+test · CLIP ×3 裁脸按 彩色 / 黑白 的准确率

| 类别 | 彩色 张数 | 彩色 准确率 | 黑白 张数 | 黑白 准确率 |
|---|---|---|---|---|
| surprise | 421 | 0.917 | 37 | 0.946 |
| fear | 57 | 0.298 | 45 | 0.867 |
| disgust | 201 | 0.726 | 31 | 0.548 |
| happiness | 1528 | 0.967 | 134 | 0.955 |
| sadness | 507 | 0.897 | 169 | 0.947 |
| anger | 179 | 0.855 | 53 | 0.981 |
| neutral | 779 | 0.928 | 153 | 0.895 |
| all | 3672 | 0.914 | 622 | 0.913 |

- 非 fear 图被判成 fear: color 5/3615（0.14%），gray 1/577（0.17%）
- fear 按人脸大小 × 彩色/黑白: small color 0.28（29），gray 0.60（5）；medium color 0.25（20），gray 0.79（14）；large color 0.50（8），gray 0.96（26）

## 反事实：彩色图的裁脸转成黑白再用 CLIP ×3 分类（原始 → 黑白）

| 划分 | 彩色图张数 | 总准确率 | fear 准确率（张数） | disgust 准确率（张数） | 非 fear 判成 fear | fear 图的平均 fear 概率 | 预测变了的张数 |
|---|---|---|---|---|---|---|---|
| val | 1051 | 0.901 → 0.8972 | 0.2353 → 0.2353（17） | 0.7164 → 0.6269（67） | 2 → 4 | 0.2154 → 0.2773 | 47 |
| test | 2621 | 0.9199 → 0.9077 | 0.325 → 0.475（40） | 0.7313 → 0.6045（134） | 3 → 11 | 0.3046 → 0.403 | 119 |

## 图片编号的十分段：类别构成、黑白比例、CLIP ×3 裁脸准确率

### train

| 编号段 | 张数 | 准确率 | 黑白 | fear | disgust | 类别构成 |
|---|---|---|---|---|---|---|
| 1-1241 | 1105 | — | 16% | 5 | 36 | sur 14% fea 0% dis 3% hap 51% sad 21% ang 10% |
| 1241-2468 | 1104 | — | 11% | 1 | 39 | sur 10% dis 4% hap 70% sad 12% ang 4% |
| 2468-3676 | 1105 | — | 10% | 2 | 33 | sur 8% dis 3% hap 74% sad 11% ang 3% |
| 3676-4902 | 1104 | — | 13% | 1 | 77 | sur 17% dis 7% hap 40% sad 27% ang 10% |
| 4902-6122 | 1104 | — | 16% | 6 | 46 | sur 18% fea 0% dis 4% hap 45% sad 26% ang 7% |
| 6122-7366 | 1105 | — | 17% | 11 | 38 | sur 18% fea 1% dis 3% hap 38% sad 28% ang 12% |
| 7366-8585 | 1104 | — | 15% | 13 | 41 | sur 16% fea 1% dis 4% hap 44% sad 26% ang 9% |
| 8585-9815 | 1105 | — | 22% | 214 | 335 | sur 4% fea 19% dis 30% hap 28% sad 9% ang 3% neu 6% |
| 9815-11046 | 1104 | — | 16% | 0 | 0 | neu 100% |
| 11046-12271 | 1105 | — | 16% | 0 | 0 | neu 100% |

### val

| 编号段 | 张数 | 准确率 | 黑白 | fear | disgust | 类别构成 |
|---|---|---|---|---|---|---|
| 4-1087 | 123 | 0.9268 | 19% | 0 | 7 | sur 11% dis 6% hap 53% sad 21% ang 10% |
| 1087-2306 | 122 | 0.9672 | 14% | 0 | 2 | sur 16% dis 2% hap 61% sad 15% ang 7% |
| 2306-3763 | 123 | 0.9675 | 11% | 0 | 4 | sur 6% dis 3% hap 80% sad 10% ang 2% |
| 3763-4951 | 122 | 0.9098 | 12% | 0 | 11 | sur 16% dis 9% hap 42% sad 25% ang 7% |
| 4951-6241 | 123 | 0.9024 | 12% | 0 | 2 | sur 16% dis 2% hap 51% sad 21% ang 10% |
| 6241-7303 | 122 | 0.9508 | 12% | 1 | 1 | sur 18% fea 1% dis 1% hap 39% sad 28% ang 13% |
| 7303-8617 | 123 | 0.8862 | 14% | 1 | 3 | sur 16% fea 1% dis 2% hap 42% sad 29% ang 9% |
| 8617-9819 | 122 | 0.6639 | 20% | 26 | 42 | sur 6% fea 21% dis 34% hap 21% sad 12% neu 5% |
| 9819-11016 | 123 | 0.9675 | 12% | 0 | 0 | neu 100% |
| 11016-12248 | 123 | 0.878 | 17% | 0 | 0 | neu 100% |

fear 最多的一段是 8617-9819。这段里外各类的准确率：

| 类别 | 段内张数 | 段内准确率 | 段外张数 | 段外准确率 |
|---|---|---|---|---|
| surprise | 7 | 0.714 | 122 | 0.902 |
| fear | 26 | 0.385 | 2 | 1.0 |
| disgust | 42 | 0.667 | 30 | 0.733 |
| happiness | 26 | 0.808 | 451 | 0.96 |
| sadness | 15 | 0.733 | 183 | 0.918 |
| anger | 0 | None | 70 | 0.9 |
| neutral | 7 | 1.0 | 245 | 0.922 |

val 的 fear 按编号排开（G 黑白、c 彩色；+ 判对、- 判错）：

```
6487c+ 7303G+ 9164c- 9165c- 9167c- 9176c- 9203c+ 9205c- 9207G+ 9213c- 9243c+ 9247c- 9249c- 9261c- 9272c- 9273c- 9274G- 9275G- 9286G- 9289G+ 9297G+ 9306G+ 9324G+ 9340G+ 9344G+ 9373c- 9376c- 9383c+
```

### test

| 编号段 | 张数 | 准确率 | 黑白 | fear | disgust | 类别构成 |
|---|---|---|---|---|---|---|
| 1-307 | 307 | 0.9186 | 16% | 1 | 12 | sur 18% dis 4% hap 54% sad 17% ang 6% |
| 307-614 | 307 | 0.9577 | 11% | 1 | 4 | sur 11% dis 1% hap 71% sad 13% ang 4% |
| 614-921 | 307 | 0.9707 | 8% | 2 | 8 | sur 15% fea 1% dis 3% hap 69% sad 9% ang 3% |
| 921-1227 | 306 | 0.9216 | 9% | 0 | 15 | sur 17% dis 5% hap 45% sad 27% ang 6% |
| 1227-1534 | 307 | 0.9446 | 13% | 1 | 8 | sur 18% dis 3% hap 47% sad 24% ang 9% |
| 1534-1841 | 307 | 0.9283 | 17% | 3 | 9 | sur 13% fea 1% dis 3% hap 37% sad 33% ang 13% |
| 1841-2147 | 306 | 0.902 | 17% | 0 | 15 | sur 13% dis 5% hap 46% sad 26% ang 10% |
| 2147-2454 | 307 | 0.8143 | 22% | 66 | 89 | sur 2% fea 22% dis 29% hap 18% sad 6% ang 1% neu 22% |
| 2454-2761 | 307 | 0.9414 | 17% | 0 | 0 | neu 100% |
| 2761-3068 | 307 | 0.8925 | 17% | 0 | 0 | neu 100% |

fear 最多的一段是 2147-2454。这段里外各类的准确率：

| 类别 | 段内张数 | 段内准确率 | 段外张数 | 段外准确率 |
|---|---|---|---|---|
| surprise | 7 | 1.0 | 322 | 0.929 |
| fear | 66 | 0.606 | 8 | 0.5 |
| disgust | 89 | 0.708 | 71 | 0.704 |
| happiness | 56 | 1.0 | 1129 | 0.971 |
| sadness | 20 | 0.9 | 458 | 0.913 |
| anger | 4 | 0.75 | 158 | 0.88 |
| neutral | 66 | 0.97 | 614 | 0.917 |

test 的 fear 按编号排开（G 黑白、c 彩色；+ 判对、- 判错）：

```
274c- 377c- 623G+ 859c- 1477c+ 1569c- 1788G+ 1792G+ 2238c+ 2239c- 2240c- 2241c+ 2242c- 2243G- 2244c+ 2245c- 2246G+ 2247c- 2248c- 2249G+ 2250c- 2251c- 2252c- 2253c+ 2254c+ 2255c- 2256c- 2257c- 2258c+ 2259c- 2260c- 2261c- 2262c+ 2263c+ 2264c+ 2265c+ 2266c- 2267G+ 2268G+ 2269G- 2270G- 2271G+ 2272G+ 2273G+ 2274G+ 2275G+ 2276G+ 2277G+ 2278G+ 2279G+ 2280G+ 2281G+ 2282G+ 2283G+ 2284G+ 2285G+ 2286G+ 2287G+ 2288G+ 2289G+ 2290G+ 2291G+ 2292G+ 2293G+ 2294G+ 2295c+ 2296c- 2297c- 2298c- 2299c- 2300c- 2301c+ 2302c- 2303c-
```
