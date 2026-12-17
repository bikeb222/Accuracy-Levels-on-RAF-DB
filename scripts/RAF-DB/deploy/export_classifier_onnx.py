"""把第九轮的三个蒸馏学生（demo 预设 clipkd / cnxtkd / mnv3kd）导出成 ONNX，并核对、测速。

1. 导出：输入 (N, 3, 224, 224) float32，已按模型自己的 mean/std 归一化（预处理不在图里）；输出 7 个 logits，
   类别顺序是 RAF-DB 官方顺序。batch 维是动态的，多张脸可以一次送进去。opset 17。
2. 核对：val 和 test 的全部裁脸图，PyTorch（CPU fp32）和 onnxruntime（CPU）各跑一遍，
   报 top-1 一致率、logits 最大绝对差，以及两边的 accuracy（应和 cnn_baselines/summary.json 相同）。
   这里只是检查数值等价，不据此选任何东西。
3. 测速：单张脸（batch 1）和 3 张脸（batch 3），onnxruntime CPU / CUDA 和 PyTorch CUDA，每项 200 次取中位数。
   只是分类器本身，不含检测和预处理；本机是 GTX 1660 SUPER，目标设备上要重测。

    python scripts/RAF-DB/deploy/export_classifier_onnx.py
输出: models/deploy_optional/rafdb_cls_{clipkd,cnxtkd,mnv3kd}.onnx
      benchmark_results/RAF-DB/deploy/onnx_classifiers.{json,md}
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[2]
sys.path[:0] = [str(PKG / "scripts" / "RAF-DB" / "cnn_baselines"), str(PKG / "scripts" / "common")]

from cnn_models import CLASS_NAMES, load_exported  # noqa: E402
from rafdb_protocol import load_paths  # noqa: E402

EXPORT = PKG / "runs" / "RAF-DB" / "colab_cnn_export" / "export"
MODELS = {"clipkd": "clipb16_kd_s0", "cnxtkd": "cnxt22k_kd_s2", "mnv3kd": "mnv3l_kd_s2"}
OUT_ONNX = PKG / "models" / "deploy_optional"
OUT_RES = PKG / "benchmark_results" / "RAF-DB" / "deploy"
SUMMARY = PKG / "benchmark_results" / "RAF-DB" / "cnn_baselines" / "summary.json"


def load_split(data: Path, split: str, ck: dict) -> tuple[np.ndarray, np.ndarray]:
    from torchvision import transforms as T
    tf = T.Compose([T.Resize((ck["img_size"], ck["img_size"])), T.ToTensor(), T.Normalize(ck["mean"], ck["std"])])
    xs, ys = [], []
    for i, c in enumerate(CLASS_NAMES):
        for p in sorted((data / split / c).glob("*.jpg")):
            xs.append(tf(Image.open(p).convert("RGB")).numpy())
            ys.append(i)
    return np.stack(xs), np.array(ys)


def timeit(fn, n: int = 200, warm: int = 20) -> float:
    for _ in range(warm):
        fn()
    t = []
    for _ in range(n):
        s = time.perf_counter()
        fn()
        t.append(time.perf_counter() - s)
    return statistics.median(t) * 1000


def main() -> None:
    import onnx
    import onnxruntime as ort

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--only", nargs="*", default=list(MODELS))
    args = ap.parse_args()
    data = args.data or load_paths()["rafdb_root"] / "two_stage_detcrop" / "data" / "rafdb_detcrop_m20_224"
    ref = {r["model"]: r for r in json.loads(SUMMARY.read_text(encoding="utf-8"))["rows"]}
    OUT_ONNX.mkdir(parents=True, exist_ok=True)
    OUT_RES.mkdir(parents=True, exist_ok=True)
    res_path = OUT_RES / "onnx_classifiers.json"
    results = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}
    cuda = torch.cuda.is_available()

    for key in args.only:
        name = MODELS[key]
        model, ck = load_exported(EXPORT / f"rafdb_detcrop_m20_224_{name}_best.pt", "cpu")
        size = ck["img_size"]
        dst = OUT_ONNX / f"rafdb_cls_{key}.onnx"
        torch.onnx.export(model, torch.zeros(1, 3, size, size), str(dst), input_names=["images"],
                          output_names=["logits"], dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
                          opset_version=17, dynamo=False)
        m = onnx.load(str(dst))
        onnx.checker.check_model(m)
        meta = {"source": name, "class_names": ",".join(CLASS_NAMES), "img_size": str(size),
                "mean": ",".join(map(str, ck["mean"])), "std": ",".join(map(str, ck["std"])),
                "input": "RGB, resize to img_size x img_size, /255, (x-mean)/std, NCHW float32",
                "output": "logits; softmax for probabilities"}
        for k, v in meta.items():
            p = m.metadata_props.add()
            p.key, p.value = k, v
        onnx.save(m, str(dst))
        mb = dst.stat().st_size / 2 ** 20
        print(f"[{key}] {name} -> {dst.name} ({mb:.1f} MB)", flush=True)

        sess = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
        row = {"source": name, "onnx": str(dst.relative_to(PKG)).replace("\\", "/"), "size_mb": round(mb, 1),
               "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2)}
        for split in ("val", "test"):
            x, y = load_split(data, split, ck)
            lt, lo = [], []
            with torch.no_grad():
                for s in range(0, len(x), 64):
                    b = x[s:s + 64]
                    lt.append(model(torch.from_numpy(b)).numpy())
                    lo.append(sess.run(None, {"images": b})[0])
            lt, lo = np.concatenate(lt), np.concatenate(lo)
            pt, po = lt.argmax(1), lo.argmax(1)
            row[split] = {"n": int(len(y)), "acc_torch": round(float((pt == y).mean()), 4),
                          "acc_onnx": round(float((po == y).mean()), 4),
                          "acc_reference": round(ref[name][split]["accuracy"], 4),
                          "top1_agree": round(float((pt == po).mean()), 5),
                          "n_disagree": int((pt != po).sum()),
                          "max_abs_logit_diff": float(np.abs(lt - lo).max())}
            print(f"  {split}: {row[split]}", flush=True)

        lat = {}
        for bs in (1, 3):
            xb = np.random.default_rng(0).standard_normal((bs, 3, size, size)).astype(np.float32)
            lat[f"ort_cpu_b{bs}"] = round(timeit(lambda: sess.run(None, {"images": xb}), n=100), 2)
            if cuda:
                sc = ort.InferenceSession(str(dst), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
                lat[f"ort_cuda_b{bs}"] = round(timeit(lambda: sc.run(None, {"images": xb})), 2)
                mg, xt = model.cuda(), torch.from_numpy(xb).cuda()

                def run_torch():
                    with torch.no_grad():
                        mg(xt)
                    torch.cuda.synchronize()
                lat[f"torch_cuda_b{bs}"] = round(timeit(run_torch), 2)
                model = mg.cpu()
        row["latency_ms"] = lat
        print(f"  latency ms: {lat}", flush=True)
        results[key] = row
        torch.cuda.empty_cache()

    results["_note"] = ("classifier only (no detection / preprocessing); median of 100 (CPU) or 200 (CUDA) runs; "
                        f"host: {torch.cuda.get_device_name(0) if cuda else 'cpu'}; onnxruntime {ort.__version__}")
    res_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    L = ["| 预设 | 来源 | ONNX 大小 | 参数量 | val acc（ONNX / 参考） | test acc（ONNX / 参考） | top-1 一致 | logits 最大差 | "
         "ORT CPU 1 / 3 张脸 | ORT CUDA 1 / 3 | PyTorch CUDA 1 / 3 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in MODELS:
        if key not in results:
            continue
        r, la = results[key], results[key]["latency_ms"]
        agree = min(r["val"]["top1_agree"], r["test"]["top1_agree"])
        diff = max(r["val"]["max_abs_logit_diff"], r["test"]["max_abs_logit_diff"])
        g = lambda k: f"{la[k]:.1f}" if k in la else "—"  # noqa: E731
        L.append(f"| `{key}` | `{r['source']}` | {r['size_mb']:.0f} MB | {r['params_m']:.1f} M | "
                 f"{r['val']['acc_onnx']:.4f} / {r['val']['acc_reference']:.4f} | {r['test']['acc_onnx']:.4f} / {r['test']['acc_reference']:.4f} | "
                 f"{agree * 100:.2f}% | {diff:.1e} | {g('ort_cpu_b1')} / {g('ort_cpu_b3')} ms | {g('ort_cuda_b1')} / {g('ort_cuda_b3')} ms | "
                 f"{g('torch_cuda_b1')} / {g('torch_cuda_b3')} ms |")
    L += ["", results["_note"]]
    (OUT_RES / "onnx_classifiers.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
