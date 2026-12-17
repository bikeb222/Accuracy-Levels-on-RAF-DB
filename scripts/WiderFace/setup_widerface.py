import os
import cv2
from tqdm import tqdm

# --- 路径配置 ---
# 数据集所在的根目录
DATASET_ROOT = r"./wider_face/datasets"

# 最终生成的 YOLO 格式存储路径
OUTPUT_ROOT = DATASET_ROOT
IMAGE_OUT = os.path.join(OUTPUT_ROOT, "images")
LABEL_OUT = os.path.join(OUTPUT_ROOT, "labels")

def convert_wider_to_yolo(split_name):
    """
    split_name: 'train' 或 'val'
    """
    print(f"开始转换 {split_name} 数据集...")

    # 原始图片路径 (例如: datasets/WIDER_train/images)
    src_img_dir = os.path.join(DATASET_ROOT, f"WIDER_{split_name}", "images")
    # 标注文件路径 (例如: datasets/wider_face_split/wider_face_train_bbx_gt.txt)
    anno_file = os.path.join(DATASET_ROOT, "wider_face_split", f"wider_face_{split_name}_bbx_gt.txt")

    # 创建输出目录
    os.makedirs(os.path.join(IMAGE_OUT, split_name), exist_ok=True)
    os.makedirs(os.path.join(LABEL_OUT, split_name), exist_ok=True)

    if not os.path.exists(anno_file):
        print(f"❌ 错误：找不到标注文件 {anno_file}")
        return

    with open(anno_file, 'r') as f:
        lines = f.readlines()

    line_idx = 0
    pbar = tqdm(total=len(lines), desc=f"Processing {split_name}")

    while line_idx < len(lines):
        # 1. 读取文件名
        img_relative_path = lines[line_idx].strip()
        if not img_relative_path: break

        # 2. 读取人脸数量
        num_faces = int(lines[line_idx + 1].strip())
        line_idx += 2

        # 读取图片获取尺寸
        full_img_path = os.path.join(src_img_dir, img_relative_path)
        img = cv2.imread(full_img_path)

        if img is None:
            # 如果图片不存在，跳过对应的人脸标注行
            line_idx += max(1, num_faces)
            pbar.update(max(1, num_faces) + 2)
            continue

        h, w, _ = img.shape

        # 准备写入 YOLO 标签
        # YOLO 文件名与图片名一致，但后缀为 .txt
        img_name = os.path.basename(img_relative_path)
        label_name = os.path.splitext(img_name)[0] + ".txt"

        save_img_path = os.path.join(IMAGE_OUT, split_name, img_name)
        save_label_path = os.path.join(LABEL_OUT, split_name, label_name)

        # 保存图片到新位置 (或者用 os.rename 移动以节省空间)
        cv2.imwrite(save_img_path, img)

        with open(save_label_path, 'w') as label_f:
            # 3. 读取每一张人脸的坐标
            if num_faces == 0:
                # 即使没有人脸，也会有一行无效数据，需要跳过
                line_idx += 1
            else:
                for _ in range(num_faces):
                    anno = lines[line_idx].strip().split()
                    # WIDER FACE 格式: x1, y1, width, height, ...
                    x1, y1, box_w, box_h = map(float, anno[:4])

                    # 过滤无效框
                    if box_w > 0 and box_h > 0:
                        # 转换为 YOLO 归一化中心点格式
                        x_center = (x1 + box_w / 2) / w
                        y_center = (y1 + box_h / 2) / h
                        norm_w = box_w / w
                        norm_h = box_h / h

                        # 写入文件 (类别 0 为人脸)
                        label_f.write(f"0 {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}\n")

                    line_idx += 1

        pbar.update(num_faces + 2 if num_faces > 0 else 3)

    pbar.close()

def generate_yaml():
    yaml_path = os.path.join(os.path.dirname(DATASET_ROOT), "face.yaml")
    content = f"""
path: {DATASET_ROOT}
train: images/train
val: images/val

names:
  0: face
"""
    with open(yaml_path, 'w') as f:
        f.write(content)
    print(f"✅ 配置文件已生成: {yaml_path}")

if __name__ == "__main__":
    # 执行转换
    convert_wider_to_yolo("train")
    convert_wider_to_yolo("val")
    # 生成 YAML
    generate_yaml()
    print("\n🎉 数据准备就绪！")
