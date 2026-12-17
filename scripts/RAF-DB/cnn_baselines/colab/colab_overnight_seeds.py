"""Colab 无人值守通宵训练: 按组依次训练 CNN 和 YOLO 裁脸分类器。推荐放在 Google Drive 上运行。

放在 Google Drive（推荐）: 把下面 5 个文件放进同一个 Drive 文件夹，例如 MyDrive/RAF-DB/:
    colab_overnight_seeds.py、colab_train_cnn_baselines.py、cnn_models.py、colab_train_detcrop.py、
    rafdb_detcrop_m20_224.zip（205412523 字节）
  然后在 notebook 里:
    from google.colab import drive; drive.mount('/content/drive')
    %run /content/drive/MyDrive/RAF-DB/colab_overnight_seeds.py
  结果和日志写在 Drive 上，断线或 VM 被回收都不会丢: 重新连接后运行同一条命令，已完成的任务跳过。
  CNN 每个 epoch 的 last.pt 写在 VM 本地盘 /content/ckpt/（2026-12-05 起；往 Drive 写 1.3 GB 的 checkpoint 会卡住几个小时），
  所以断线时正在跑的那个 CNN 任务会从头开始；同一个 VM 里失败重试仍然会续训。结果在:
    RAF-DB/cnn/export/            CNN（mnv3l_aug_s1/s2、effb0、cnxt、r50，第 5 组的 r50/cnxt seed 1–2，第 6 组的 22k ConvNeXt）
    RAF-DB/yolo_detcrop/export/   YOLO（y11s_s1/s2、y11m）
  醒来后在 Drive 网页上把这两个 export 文件夹下载下来即可。默认不自动下载（加 --download 可开启）。

不挂 Drive: 文件放在 /content/rafdb_cnn/，同样用 %run 运行。这时每组跑完会自动打包 export/ 并通过浏览器下载
  （浏览器标签页要一直开着，电脑不能睡眠；VS Code 插件里的 Colab 不支持自动下载）。

必须用 %run，不能用 !python: 自动下载和 Drive 刷新只能在 notebook 内核里调用。

任务组（按优先级；L4 上的耗时是粗估）:
  1. CNN  mnv3l_aug_s1 mnv3l_aug_s2                      约 0.5 小时
  2. YOLO y11s_s1 y11s_s2                                 约 2 小时
  3. CNN  effb0_aug_s0 cnxt_augft_s0 r50_augft_s0         约 2 小时
  4. YOLO y11m_s0                                         约 1.5 小时
  5. CNN  r50_augft_s1 cnxt_augft_s1 r50_augft_s2 cnxt_augft_s2   约 2 小时（第三轮后加的）
  6. CNN  cnxt22k_augft_s0 cnxts22k_augft_s0 cnxts_augft_s0 cnxt22k_augft_s1 cnxt22k_augft_s2   约 5 小时
          （ImageNet-22k 权重的 ConvNeXt-T / ConvNeXt-S；权重第一次运行时自动从 dl.fbaipublicfiles.com 下载，
           T 114 MB、S 201 MB，开始训练前会先下载并核对）
  7. CNN  cnxts22k_augft_s1 cnxts22k_augft_s2 cnxtb22k_augft_s0     约 4 小时
          （ConvNeXt-S 22k 补 2 个 seed；ConvNeXt-B 22k，权重 354 MB）
  8. CNN  clipb16_ft_s0                                   约 1–1.5 小时（可选，CLIP ViT-B/16，权重 351 MB 来自 OpenAI）
  ---- 第七轮（2026-12-03 通宵）: 高分辨率对照 + CLIP 补 seed。one-step 的说明见 colab_train_onestep_p2.py ----
  9. ONESTEP v8np2_bb_s0 v8n_bb_s0                        one-step 检测，有/没有 P2 检测层（seed 0 一对）
 10. CNN  clipb16_ft_s1 clipb16_ft_s2                     约 1 小时（CLIP 补 2 个 seed）
 11. CNN  cnxt22k_augft320_s0                             约 1.5–2 小时（ConvNeXt-T 22k，输入 320）
 12. ONESTEP v8np2_bb_s1 v8n_bb_s1                        seed 1 一对
 13. ONESTEP v8np2_bb_s2 v8n_bb_s2                        seed 2 一对
 14. CNN  cnxt22k_augft320_s1                             约 1.5–2 小时
 15. ONESTEP v8n_full_s0（可选参照）                      yolov8n.pt 全量加载，看只加载 backbone 损失多少
   one-step 每个任务的耗时还没有实测（100 epoch，估计 1–2 小时），P2 版会比对照组慢一些。
   one-step 需要同文件夹里有 colab_train_onestep_p2.py 和 rafdb_onestep_det_v1.zip；CNN 组不需要它们。
   能开两个 Colab 会话: 会话 A 跑 --steps 9 12 13 --log overnight_log_onestep.txt，
                         会话 B 跑 --steps 10 11 14 --log overnight_log_cnn.txt（两边写不同的日志文件）。
   只有一个会话: --steps 9 10 11 12 13 14，按这个顺序穿插，中途停下各项都先有结果。
  ---- 第八轮（2026-12-05 起）: 针对 fear / disgust 的 CLIP 配方 + ConvNeXt-B 22k 补 seed ----
 16. CNN  clipb16_ftgraybal_s0 clipb16_ftgray20_s0        约 1–1.5 小时（两种灰度增强，seed 0 一对）
 17. CNN  clipb16_ftgraybal_s1 clipb16_ftgray20_s1        seed 1 一对
 18. CNN  clipb16_ftgraybal_s2 clipb16_ftgray20_s2        seed 2 一对
 19. CNN  clipb16_ftla_s0 clipb16_ftla_s1 clipb16_ftla_s2 约 1.5–2.5 小时（训练时 logit adjustment）
 20. CNN  cnxtb22k_augft_s1                               约 2 小时（ConvNeXt-B 22k，权重 354 MB）
 21. CNN  cnxtb22k_augft_s2                               约 2 小时
   配方说明见 colab_train_cnn_baselines.py 里的 RECIPES。CLIP 各任务在第七轮是 28–54 分钟。
   能开两个会话: 会话 A 跑 --steps 16 17 18 19 --log overnight_log_r8a.txt，
                 会话 B 跑 --steps 20 15 21 --log overnight_log_r8b.txt（第 15 组要 one-step 的脚本和数据 zip）。
   两个会话都写 cnn/，任务文件夹各不相同；export/summary.json 每个任务结束时按 runs/ 重新生成，不会丢记录。
   只有一个会话: --steps 16 17 18 19 20 15 21，按优先级排，中途停下也先有成对的结果。
  ---- 第九轮（2026-12-05 起）: 把 CLIP gray20 ×3 蒸馏到单个模型 ----
 22. CNN  clipb16_kd_s0 cnxt22k_kd_s0 mnv3l_kd_s0         学生: CLIP ViT-B/16、ConvNeXt-T 22k、MobileNetV3-L，seed 0
 23. CNN  clipb16_kd_s1 cnxt22k_kd_s1 mnv3l_kd_s1         seed 1
 24. CNN  clipb16_kd_s2 cnxt22k_kd_s2 mnv3l_kd_s2         seed 2
   老师是第八轮导出的 3 个 clipb16_ftgray20 模型，要在 cnn/export/（Drive 上本来就有）或 RAF-DB/teachers/ 里。
   G4 上每组估计 1–1.5 小时（老师每步多 3 次 ViT-B/16 前向）。命令: --steps 22 23 24 --log overnight_log_r9.txt
1–21 组在 2026-12-05 前已经跑完（第 15 组的导出还没交回）。
开始训练前会先下载所有要用的预训练权重并核对；某组的权重有问题时只跳过那一组。
某组失败会自动重试一次；仍失败就继续下一组。完整日志: <文件夹>/overnight_log.txt

常用参数:
  --steps 1 2               只跑这几组
  --disconnect-after 10     全部结束后等 10 分钟、把 Drive 写完，再断开运行时（省计算单元）
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

try:
    HERE = Path(__file__).resolve().parent
except NameError:  # 直接粘贴进单元格运行时没有 __file__
    HERE = Path("/content/drive/MyDrive/RAF-DB")

DATA_ZIP_NAME = "rafdb_detcrop_m20_224.zip"
EXPECTED_ZIP_BYTES = 205412523
DATA_DIR_NAME = "rafdb_detcrop_m20_224"
LOCAL_DATA_ROOT = Path("/content/data")  # 数据解压到 VM 本地盘（直接从 Drive 读图很慢）
# 每类任务需要的脚本
REQUIRED = {"cnn": ["colab_train_cnn_baselines.py", "cnn_models.py"], "yolo": ["colab_train_detcrop.py"],
            "onestep": ["colab_train_onestep_p2.py"]}
SCRIPTS = {"cnn": "colab_train_cnn_baselines.py", "yolo": "colab_train_detcrop.py", "onestep": "colab_train_onestep_p2.py"}

# 编号 -> (类型, 任务, 自动下载时的 zip 名)
STEPS: dict[int, tuple[str, list[str], str]] = {
    1: ("cnn", ["mnv3l_aug_s1", "mnv3l_aug_s2"], "export_1_cnn_seeds.zip"),
    2: ("yolo", ["y11s_s1", "y11s_s2"], "export_2_yolo_seeds.zip"),
    3: ("cnn", ["effb0_aug_s0", "cnxt_augft_s0", "r50_augft_s0"], "export_3_cnn_big.zip"),
    4: ("yolo", ["y11m_s0"], "export_4_yolo_m.zip"),
    # 第三轮里 val 最好的 ResNet-50 / ConvNeXt-T 各补 2 个 seed；按 seed 交错，中途停下也是每个模型都有新 seed
    5: ("cnn", ["r50_augft_s1", "cnxt_augft_s1", "r50_augft_s2", "cnxt_augft_s2"], "export_5_cnn_big_seeds.zip"),
    # 第五轮: ImageNet-22k 权重的 ConvNeXt-T、ConvNeXt-S。最想知道的（22k 的 T、22k 的 S）放前面，
    # 中途停下也先有这两个结果；1k 的 S 用来分清提升来自 22k 权重还是模型变大；最后补 22k-T 的两个 seed
    6: ("cnn", ["cnxt22k_augft_s0", "cnxts22k_augft_s0", "cnxts_augft_s0", "cnxt22k_augft_s1", "cnxt22k_augft_s2"],
        "export_6_cnn_convnext22k.zip"),
    # 第六轮: 先补第五轮单模型第一（ConvNeXt-S 22k）的 2 个 seed，再跑 ConvNeXt-B 22k
    7: ("cnn", ["cnxts22k_augft_s1", "cnxts22k_augft_s2", "cnxtb22k_augft_s0"], "export_7_cnn_convnext_sb.zip"),
    # 可选: CLIP ViT-B/16 微调（换一种预训练，冲上限）。放最后，前面的组不受影响
    8: ("cnn", ["clipb16_ft_s0"], "export_8_cnn_clip.zip"),
    # 第七轮（2026-12-03）: one-step 加 P2 检测层（两组按 seed 成对）、CLIP 补 seed、ConvNeXt-T 22k 输入 320
    9: ("onestep", ["v8np2_bb_s0", "v8n_bb_s0"], "export_9_onestep_s0.zip"),
    10: ("cnn", ["clipb16_ft_s1", "clipb16_ft_s2"], "export_10_cnn_clip_seeds.zip"),
    11: ("cnn", ["cnxt22k_augft320_s0"], "export_11_cnn_r320_s0.zip"),
    12: ("onestep", ["v8np2_bb_s1", "v8n_bb_s1"], "export_12_onestep_s1.zip"),
    13: ("onestep", ["v8np2_bb_s2", "v8n_bb_s2"], "export_13_onestep_s2.zip"),
    14: ("cnn", ["cnxt22k_augft320_s1"], "export_14_cnn_r320_s1.zip"),
    15: ("onestep", ["v8n_full_s0"], "export_15_onestep_full.zip"),
    # 第八轮（2026-12-05 起）: 两种灰度增强按 seed 成对，中途停下也是成对的结果；再是 logit adjustment；
    # ConvNeXt-B 22k 补 seed 放另一个会话
    16: ("cnn", ["clipb16_ftgraybal_s0", "clipb16_ftgray20_s0"], "export_16_cnn_gray_s0.zip"),
    17: ("cnn", ["clipb16_ftgraybal_s1", "clipb16_ftgray20_s1"], "export_17_cnn_gray_s1.zip"),
    18: ("cnn", ["clipb16_ftgraybal_s2", "clipb16_ftgray20_s2"], "export_18_cnn_gray_s2.zip"),
    19: ("cnn", ["clipb16_ftla_s0", "clipb16_ftla_s1", "clipb16_ftla_s2"], "export_19_cnn_la.zip"),
    20: ("cnn", ["cnxtb22k_augft_s1"], "export_20_cnn_cnxtb_s1.zip"),
    21: ("cnn", ["cnxtb22k_augft_s2"], "export_21_cnn_cnxtb_s2.zip"),
    # 第九轮（2026-12-05 起）: 把 CLIP gray20 ×3 蒸馏到单个模型。按 seed 分组，每组 3 种学生各一个，中途停下也是成对的结果
    22: ("cnn", ["clipb16_kd_s0", "cnxt22k_kd_s0", "mnv3l_kd_s0"], "export_22_cnn_kd_s0.zip"),
    23: ("cnn", ["clipb16_kd_s1", "cnxt22k_kd_s1", "mnv3l_kd_s1"], "export_23_cnn_kd_s1.zip"),
    24: ("cnn", ["clipb16_kd_s2", "cnxt22k_kd_s2", "mnv3l_kd_s2"], "export_24_cnn_kd_s2.zip"),
}


def on_drive(p: Path) -> bool:
    return str(p).startswith("/content/drive")


def safe_write(text: str) -> None:
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:  # Windows 控制台是 GBK；Colab 是 UTF-8，不会走到这里
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        sys.stdout.write(text.encode(enc, errors="replace").decode(enc))
    sys.stdout.flush()


def log(msg: str, logf) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    safe_write(line + "\n")
    logf.write(line + "\n")
    logf.flush()


def download(path: Path, logf) -> None:
    try:
        from google.colab import files  # 只在 Colab 内核里有
    except ImportError:
        log(f"(不在 Colab 内核里，跳过自动下载) 文件在: {path}", logf)
        return
    try:
        files.download(str(path))
        log(f"已发起下载: {path.name}（{path.stat().st_size / 1e6:.1f} MB），保存到浏览器的默认下载文件夹", logf)
    except Exception as e:  # 浏览器断开时会失败；文件还在 VM 上
        log(f"自动下载失败: {e!r}。文件还在 {path}，醒来后在左侧文件面板右键下载", logf)


def stream(cmd: list[str], logf) -> int:
    """运行子进程，把输出实时转到单元格和日志（按块读，兼容进度条的 \\r）。"""
    log("+ " + " ".join(shlex.quote(c) for c in cmd), logf)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    assert p.stdout is not None
    while True:
        chunk = p.stdout.read1(65536)
        if not chunk:
            break
        text = chunk.decode("utf-8", errors="replace")
        safe_write(text)
        logf.write(text)
    logf.flush()
    return p.wait()


def zip_export(root: Path, zip_name: str, logf) -> Path | None:
    export = root / "export"
    if not export.is_dir() or not any(export.iterdir()):
        log(f"{export} 不存在或是空的，没有可下载的结果", logf)
        return None
    out = root / zip_name
    out.unlink(missing_ok=True)
    shutil.make_archive(str(out.with_suffix("")), "zip", root_dir=root, base_dir="export")
    log(f"已打包 {out}（{out.stat().st_size / 1e6:.1f} MB）", logf)
    return out


def ensure_local_data(local_root: Path, logf) -> None:
    """把数据 zip 从工作文件夹复制到 VM 本地盘并解压、核对张数。两个训练脚本看到数据已就绪就不会再找 zip。"""
    data_dir = local_root / DATA_DIR_NAME
    if (data_dir / "train").is_dir() and (data_dir / "val").is_dir():
        log(f"数据已在 {data_dir}", logf)
        return
    src = HERE / DATA_ZIP_NAME
    local_root.mkdir(parents=True, exist_ok=True)
    tmp = local_root / DATA_ZIP_NAME
    t = time.time()
    shutil.copy(src, tmp)
    try:
        with zipfile.ZipFile(tmp) as zf:
            zf.extractall(local_root)
    finally:
        tmp.unlink(missing_ok=True)
    expected = json.loads((data_dir / "bundle_check.json").read_text(encoding="utf-8"))
    for split, classes in expected["counts"].items():
        for cls, n in classes.items():
            got = len(list((data_dir / split / cls).glob("*.jpg")))
            if got != n:
                raise SystemExit(f"数据不完整: {split}/{cls} 有 {got} 张，应为 {n}")
    log(f"数据已解压到 {data_dir}（{time.time() - t:.0f} 秒），张数核对通过", logf)


def onestep_zip() -> tuple[Path, int]:
    sys.path.insert(0, str(HERE))
    import colab_train_onestep_p2 as one
    return HERE / one.DATA_ZIP_NAME, one.EXPECTED_ZIP_BYTES


def preflight(args, logf) -> None:
    kinds = {STEPS[n][0] for n in args.steps}
    missing = sorted({f for k in kinds for f in REQUIRED[k] if not (HERE / f).exists()})
    if missing:
        raise SystemExit(f"{HERE} 里缺少: {', '.join(missing)}。上传完再运行。")
    if "onestep" in kinds:
        zp, want = onestep_zip()
        if not zp.exists():
            missing.append(zp.name)
        elif want and zp.stat().st_size != want:
            raise SystemExit(f"{zp} 大小是 {zp.stat().st_size}，应为 {want}: 上传还没完成，等完成后再运行")
    data_ready = (args.local_data / DATA_DIR_NAME / "train").is_dir() or not kinds & {"cnn", "yolo"}
    zip_path = HERE / DATA_ZIP_NAME
    if not data_ready:
        if not zip_path.exists():
            missing.append(DATA_ZIP_NAME)
        elif zip_path.stat().st_size != EXPECTED_ZIP_BYTES:
            raise SystemExit(f"{zip_path} 大小是 {zip_path.stat().st_size}，应为 {EXPECTED_ZIP_BYTES}: "
                             "上传还没完成（Drive 网页上传或同步没结束），等完成后再运行")
    if missing:
        raise SystemExit(f"{HERE} 里缺少: {', '.join(missing)}。上传完再运行。")
    if not args.allow_cpu:
        try:
            import torch
            ok = torch.cuda.is_available()
        except ImportError:
            ok = False
        if not ok:
            raise SystemExit("没有 GPU: 先在「运行时 > 更改运行时类型」里选 L4，再运行。")
        log(f"GPU: {torch.cuda.get_device_name(0)}", logf)
    if kinds & {"cnn", "yolo"}:
        ensure_local_data(args.local_data, logf)
    check_pretrained(args, logf)
    log("检查通过，要跑的组: " + " ".join(map(str, args.steps)), logf)


DOWNLOADED_INITS = ("in22k", "clip")  # 需要从官方网址下载权重的初始化方式


def check_pretrained(args, logf) -> None:
    """训练前先把要下载的预训练权重（22k ConvNeXt、CLIP）下载好（存到 torch hub 缓存，训练时直接用），
    并确认参数全部对上；CLIP 还会和官方 TorchScript 模型比一次输出。
    放在开头做: 网址失效或对不上时几分钟内就知道，不会等前面的组跑完几个小时后才失败。
    某组的权重有问题时只去掉这一组，其余组照常跑。"""
    if not any(STEPS[n][0] == "cnn" for n in args.steps):
        return
    sys.path[:0] = [str(HERE), str(HERE.parent)]
    from colab_train_cnn_baselines import RUNS
    from cnn_models import build_model
    overrides = parse_step_runs(args.step_runs)
    checked: dict = {}
    for n in list(args.steps):
        if STEPS[n][0] != "cnn":
            continue
        need = sorted({RUNS[r][:2] for r in overrides.get(n, STEPS[n][1])
                       if r in RUNS and RUNS[r][1] in DOWNLOADED_INITS})
        for arch, init in need:
            if (arch, init) not in checked:
                t = time.time()
                try:
                    _, info = build_model(arch, init)
                    extra = f"，和官方模型输出的余弦相似度 {info['check_cosine_vs_official']}" if "check_cosine_vs_official" in info else ""
                    log(f"{arch} {init} 权重就绪: {info['loaded']}/{info['model_tensors']} 个张量全部对上{extra}"
                        f"（{time.time() - t:.0f} 秒）", logf)
                    checked[arch, init] = True
                except (Exception, SystemExit) as e:  # noqa: BLE001
                    log(f"!!! {arch} {init} 权重检查失败: {e!r}", logf)
                    checked[arch, init] = False
            if not checked[arch, init] and n in args.steps:
                args.steps.remove(n)
                log(f"!!! 第 {n} 组用到的 {arch} {init} 权重有问题，这一组不跑；其余组照常", logf)
    check_teachers(args, overrides, logf)
    if not args.steps:
        raise SystemExit("所有组的预训练权重都有问题，停止")


def check_teachers(args, overrides, logf) -> None:
    """蒸馏的组（第九轮）要用第八轮导出的老师模型；开头就确认文件在，缺了只去掉这些组。"""
    from colab_train_cnn_baselines import RECIPES, RUNS, find_teacher
    for n in list(args.steps):
        if STEPS[n][0] != "cnn":
            continue
        names = {t for r in overrides.get(n, STEPS[n][1]) if r in RUNS
                 for t in RECIPES[RUNS[r][3]].get("kd_teachers", [])}
        if not names:
            continue
        miss = sorted(t for t in names if find_teacher(args.cnn_root, t) is None)
        if miss:
            args.steps.remove(n)
            log(f"!!! 第 {n} 组要的蒸馏老师找不到: {', '.join(miss)}（应在 {args.cnn_root / 'export'} 或 "
                f"{args.cnn_root.parent / 'teachers'}，文件名 rafdb_detcrop_m20_224_<名字>_best.pt），这一组不跑", logf)
        else:
            log(f"第 {n} 组的蒸馏老师都在: {', '.join(sorted(names))}", logf)


def run_step(title: str, cmd: list[str], root: Path, zip_name: str | None, retries: int, logf) -> bool:
    log(f"===== {title} 开始 =====", logf)
    t = time.time()
    ok = False
    for attempt in range(1 + retries):
        if attempt:
            log(f"{title} 失败，30 秒后重试（同一个 VM 里会从 last.pt 续训）", logf)
            time.sleep(30)
        code = stream(cmd, logf)
        if code == 0:
            ok = True
            break
        log(f"{title} 退出码 {code}", logf)
    log(f"===== {title} {'完成' if ok else '失败'}，用时 {(time.time() - t) / 60:.0f} 分钟；结果在 {root / 'export'} =====", logf)
    if zip_name:
        z = zip_export(root, zip_name, logf)
        if z:
            download(z, logf)
    return ok


def parse_step_runs(items: list[str]) -> dict[int, list[str]]:
    out = {}
    for item in items:
        k, _, v = item.partition("=")
        out[int(k)] = [r for r in v.split(",") if r]
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", nargs="+", type=int, default=list(STEPS), choices=list(STEPS))
    p.add_argument("--step-runs", nargs="*", default=[], metavar="N=run1,run2",
                   help="替换某组的任务，例如 4=y11m_s0,v8m_s0")
    p.add_argument("--cnn-root", type=Path, default=HERE / "cnn", help="CNN 的 runs/ 和 export/")
    p.add_argument("--yolo-root", type=Path, default=HERE / "yolo_detcrop", help="YOLO 的 runs/ 和 export/")
    p.add_argument("--onestep-root", type=Path, default=HERE / "onestep_p2", help="one-step P2 对照的 runs/ 和 export/")
    p.add_argument("--log", default="overnight_log.txt",
                   help="日志文件名（在工作文件夹里）。同时开两个会话时各用一个名字，不要写同一个文件")
    p.add_argument("--local-data", type=Path, default=LOCAL_DATA_ROOT)
    p.add_argument("--retries", type=int, default=1)
    dl = p.add_mutually_exclusive_group()
    dl.add_argument("--download", dest="download", action="store_true", default=None,
                    help="每组跑完自动打包下载（不在 Drive 上时默认开启）")
    dl.add_argument("--no-download", dest="download", action="store_false")
    p.add_argument("--disconnect-after", type=float, default=0,
                   help="全部结束后等这么多分钟再断开运行时（0 = 不断开）")
    p.add_argument("--allow-cpu", action="store_true", help="仅本机调试用")
    p.add_argument("--cnn-extra", default="", help="仅调试用: 追加给 CNN 脚本的参数（写成 --cnn-extra=\"...\"）")
    p.add_argument("--yolo-extra", default="", help="仅调试用: 追加给 YOLO 脚本的参数")
    args = p.parse_args(argv)
    overrides = parse_step_runs(args.step_runs)
    if args.download is None:
        args.download = not on_drive(HERE)
    if on_drive(HERE) and not Path("/content/drive/MyDrive").exists():
        raise SystemExit("Google Drive 没有挂载: 先运行 from google.colab import drive; drive.mount('/content/drive')")

    with (HERE / args.log).open("a", encoding="utf-8") as logf:
        log(f"工作文件夹 = {HERE}（{'Google Drive，断线不丢' if on_drive(HERE) else 'VM 本地，回收后清空'}）", logf)
        preflight(args, logf)
        for n in args.steps:
            kind, runs, _ = STEPS[n]
            log(f"  第 {n} 组 {kind}: {' '.join(overrides.get(n, runs))}", logf)
        if args.download:
            test = HERE / "download_test.txt"
            test.write_text("如果你在下载文件夹里看到这个文件，说明自动下载正常。\n", encoding="utf-8")
            download(test, logf)
            log("↑ 确认浏览器下载了 download_test.txt；如果浏览器询问「是否允许下载多个文件」，选允许。", logf)

        py = sys.executable
        results = {}
        for n in args.steps:
            kind, runs, zip_name = STEPS[n]
            runs = overrides.get(n, runs)
            root = {"cnn": args.cnn_root, "yolo": args.yolo_root, "onestep": args.onestep_root}[kind]
            extra = args.cnn_extra if kind == "cnn" else args.yolo_extra  # --yolo-extra 也给 one-step 用
            root.mkdir(parents=True, exist_ok=True)
            cmd = [py, str(HERE / SCRIPTS[kind]), "--root", str(root), "--runs", *runs,
                   "--local-data", str(args.local_data), *shlex.split(extra)]
            if kind == "onestep":
                cmd += ["--data-zip", str(onestep_zip()[0])]
            results[n] = run_step(f"第 {n} 组 {kind.upper()} {' '.join(runs)}", cmd, root,
                                  zip_name if args.download else None, args.retries, logf)

        log("全部结束: " + ", ".join(f"第 {n} 组 {'成功' if ok else '失败'}" for n, ok in results.items()), logf)
        roots = {"cnn": args.cnn_root, "yolo": args.yolo_root, "onestep": args.onestep_root}
        log("结果: " + "  ".join(str(roots[k] / "export") for k in sorted({STEPS[n][0] for n in args.steps})), logf)

    if args.disconnect_after > 0:
        print(f"{args.disconnect_after:.0f} 分钟后断开运行时（VM 本地文件会被清空）", flush=True)
        time.sleep(args.disconnect_after * 60)
        try:
            from google.colab import drive, runtime
            if on_drive(HERE):
                drive.flush_and_unmount()  # 确保写入 Drive 的文件全部同步完
            runtime.unassign()
        except ImportError:
            print("(不在 Colab，跳过断开)")


if __name__ == "__main__":
    main()
