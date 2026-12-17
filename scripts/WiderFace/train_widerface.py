import sys
import os
import time
import json
import torch

# --- 1. 强制加载本地 YOLO 源码 ---
# 必须在导入 ultralytics 之前设置
LOCAL_SOURCE_PATH = r"./ultralytics-8.3.241"
if LOCAL_SOURCE_PATH not in sys.path:
    sys.path.insert(0, LOCAL_SOURCE_PATH)
    print(f"🔗 已挂载本地源码路径: {LOCAL_SOURCE_PATH}")

from ultralytics import YOLO

# --- 2. 训练配置 ---
# 整理包: 数据配置和预训练权重改为包内路径（原先依赖当前目录下的 face.yaml / yolo11n.pt）
PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_YAML = os.path.join(PACKAGE_ROOT, "configs", "WiderFace", "wider_face_dataset_face.yaml")
PRETRAINED_WEIGHTS = os.path.join(PACKAGE_ROOT, "models", "pretrained", "yolo11n.pt")
PROJECT_NAME = "wider_face_project"
RUN_NAME = "train_run_with_report"

def main():
    # 再次确认显卡状态
    if not torch.cuda.is_available():
        print("❌ 错误：程序未检测到显卡，请检查环境！")
        return

    gpu_name = torch.cuda.get_device_name(0)
    print(f"✅ 检测到显卡: {gpu_name}")
    print("🚀 准备开始训练...")

    # 加载模型
    model = YOLO(PRETRAINED_WEIGHTS)

    # 记录开始时间
    start_time = time.time()

    # --- 3. 开始训练 ---
    # 针对 GTX 1660 Super (6GB) 的优化配置：
    # batch=16 是比较稳妥的，如果显存不够可以改成 8
    # workers=0 是 Windows 下避免多进程报错的必要设置
    model.train(
        data=DATA_YAML,
        epochs=100,             # 训练轮数
        batch=4,               # 批次大小
        imgsz=640,              # 输入分辨率
        device=0,               # 强制使用第一块显卡
        workers=0,              # Windows 专用设置
        project=PROJECT_NAME,   # 项目文件夹名
        name=RUN_NAME,          # 本次运行文件夹名
        exist_ok=True,          # 允许覆盖
        amp=True,               # 开启混合精度加速
        plots=True              # 自动画出 loss 曲线
    )

    total_train_time = (time.time() - start_time) / 3600 # 换算成小时

    print("\n📊 训练结束，正在进行基准速度测试...")

    # --- 4. 获取速度指标 ---
    # 运行验证模式来获取准确的推理速度
    metrics = model.val(split='val')

    # metrics.speed 返回的是字典: {'preprocess': ms, 'inference': ms, 'loss': ms, 'postprocess': ms}
    speed_stats = metrics.speed

    # 估算 FPS (1000 / 总处理时间)
    total_latency = speed_stats['preprocess'] + speed_stats['inference'] + speed_stats['postprocess']
    estimated_fps = 1000 / total_latency if total_latency > 0 else 0

    # --- 5. 生成报告内容 ---
    report = {
        "model": "YOLO11n",
        "gpu_device": gpu_name,
        "total_training_time_hours": round(total_train_time, 2),
        "performance_metrics": {
            "mAP50": round(metrics.box.map50, 4),
            "mAP50-95": round(metrics.box.map, 4)
        },
        "speed_metrics_ms_per_img": {
            "preprocess": round(speed_stats['preprocess'], 2),
            "inference": round(speed_stats['inference'], 2),
            "postprocess": round(speed_stats['postprocess'], 2),
            "total_latency": round(total_latency, 2)
        },
        "estimated_fps": round(estimated_fps, 2)
    }

    # --- 6. 保存报告 ---
    # 结果路径通常在: wider_face_project/train_run_with_report/
    save_dir = model.trainer.save_dir
    json_path = os.path.join(save_dir, "training_speed_report.json")
    txt_path = os.path.join(save_dir, "training_speed_report.txt")

    # 保存 JSON
    with open(json_path, "w") as f:
        json.dump(report, f, indent=4)

    # 保存易读的 TXT
    with open(txt_path, "w", encoding='utf-8') as f:
        f.write(f"=== YOLO11n 训练与速度报告 ===\n")
        f.write(f"显卡型号: {report['gpu_device']}\n")
        f.write(f"训练总耗时: {report['total_training_time_hours']} 小时\n")
        f.write(f"mAP@0.5: {report['performance_metrics']['mAP50']}\n")
        f.write(f"---------------------------\n")
        f.write(f"推理速度 (Inference): {report['speed_metrics_ms_per_img']['inference']} ms/img\n")
        f.write(f"预处理速度 (Preprocess): {report['speed_metrics_ms_per_img']['preprocess']} ms/img\n")
        f.write(f"后处理速度 (Postprocess): {report['speed_metrics_ms_per_img']['postprocess']} ms/img\n")
        f.write(f"估计帧率 (FPS): {report['estimated_fps']}\n")
        f.write(f"---------------------------\n")

    print(f"✅ 全部完成！")
    print(f"📄 速度报告已保存至: {txt_path}")
    print(f"📄 详细数据已保存至: {json_path}")

if __name__ == "__main__":
    main()
