| 预设 | 来源 | ONNX 大小 | 参数量 | val acc（ONNX / 参考） | test acc（ONNX / 参考） | top-1 一致 | logits 最大差 | ORT CPU 1 / 3 张脸 | ORT CUDA 1 / 3 | PyTorch CUDA 1 / 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| `clipkd` | `clipb16_kd_s0` | 329 MB | 86.2 M | 0.9054 / 0.9054 | 0.9208 / 0.9208 | 100.00% | 1.9e-05 | 95.7 / 293.6 ms | 14.7 / 38.8 ms | 18.5 / 42.7 ms |
| `cnxtkd` | `cnxt22k_kd_s2` | 106 MB | 27.8 M | 0.8817 / 0.8817 | 0.9025 / 0.9025 | 100.00% | 2.5e-05 | 35.3 / 104.0 ms | 5.4 / 13.7 ms | 8.2 / 15.3 ms |
| `mnv3kd` | `mnv3l_kd_s2` | 16 MB | 4.2 M | 0.8483 / 0.8483 | 0.8618 / 0.8618 | 100.00% | 1.3e-05 | 3.8 / 8.4 ms | 3.5 / 4.0 ms | 10.0 / 10.3 ms |

classifier only (no detection / preprocessing); median of 100 (CPU) or 200 (CUDA) runs; host: NVIDIA GeForce GTX 1660 SUPER; onnxruntime 1.23.2
