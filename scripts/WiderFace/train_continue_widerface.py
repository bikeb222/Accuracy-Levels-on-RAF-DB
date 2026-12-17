import sys
import os
import time
import json
import torch


LOCAL_SOURCE_PATH = r"./ultralytics-8.3.241"
if LOCAL_SOURCE_PATH not in sys.path:
    sys.path.insert(0, LOCAL_SOURCE_PATH)

from ultralytics import YOLO


# 整理包: 数据配置和预训练权重改为包内路径（原先依赖当前目录下的 face.yaml / yolo11n.pt）
PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_YAML = os.path.join(PACKAGE_ROOT, "configs", "WiderFace", "wider_face_dataset_face.yaml")
PRETRAINED_WEIGHTS = os.path.join(PACKAGE_ROOT, "models", "pretrained", "yolo11n.pt")
PROJECT_NAME = "wider_face_project"
RUN_NAME = "train_run_with_report"


IS_RESUME = True

def main():
    if not torch.cuda.is_available():
        print("错误：程序未检测到显卡！")
        return

    gpu_name = torch.cuda.get_device_name(0)
    print(f"检测到显卡: {gpu_name}")


    last_ckpt_path = os.path.join(PROJECT_NAME, RUN_NAME, "weights", "last.pt")

    if IS_RESUME:
        if not os.path.exists(last_ckpt_path):
            print(f"错误：找不到上次的断点文件: {last_ckpt_path}")
            print("请检查路径，或者将 IS_RESUME 设为 False 以重新开始。")
            return

        print(f"正在从上次中断处恢复训练: {last_ckpt_path}")

        model = YOLO(last_ckpt_path)
    else:
        print("开始全新的训练任务...")

        model = YOLO(PRETRAINED_WEIGHTS)

    start_time = time.time()


    model.train(
        data=DATA_YAML,
        epochs=100,
        batch=4,
        imgsz=640,
        device=0,
        workers=0,
        project=PROJECT_NAME,
        name=RUN_NAME,
        exist_ok=True,
        amp=True,
        plots=True,


        resume=IS_RESUME
    )


    total_train_time = (time.time() - start_time) / 3600

    print("\n训练结束，正在进行基准速度测试...")


    metrics = model.val(split='val')
    speed_stats = metrics.speed
    total_latency = speed_stats['preprocess'] + speed_stats['inference'] + speed_stats['postprocess']
    estimated_fps = 1000 / total_latency if total_latency > 0 else 0

    report = {
        "model": "YOLO11n (Resumed)" if IS_RESUME else "YOLO11n",
        "gpu_device": gpu_name,
        "session_training_time_hours": round(total_train_time, 2),
        "performance_metrics": {
            "mAP50": round(metrics.box.map50, 4),
            "mAP50-95": round(metrics.box.map, 4)
        },
        "estimated_fps": round(estimated_fps, 2)
    }

    # 保存报告
    save_dir = model.trainer.save_dir
    # 为了防止覆盖之前的报告，我们在文件名加个时间戳
    timestamp = time.strftime("%Y%m%d-%H%M")
    txt_path = os.path.join(save_dir, f"report_{timestamp}.txt")

    with open(txt_path, "w", encoding='utf-8') as f:
        f.write(f"=== YOLO11n 训练报告 ({'续训' if IS_RESUME else '新训练'}) ===\n")
        f.write(f"本次运行时长: {report['session_training_time_hours']} 小时\n")
        f.write(f"当前 mAP@0.5: {report['performance_metrics']['mAP50']}\n")
        f.write(f"估计帧率 (FPS): {report['estimated_fps']}\n")

    print(f"全部完成！报告已保存至: {txt_path}")

if __name__ == "__main__":
    main()
