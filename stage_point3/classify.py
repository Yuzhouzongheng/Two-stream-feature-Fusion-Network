import os
import shutil

src_dir = "/root/autodl-tmp/graduate_work/OUHANDS_test/test/hand_data/colour"
dst_dir = "/root/autodl-tmp/graduate_work/OUHANDS_test_classify"

classes = ["A", "B", "C", "D", "E", "F", "H", "I", "J", "K"]

for cls in classes:
    os.makedirs(os.path.join(dst_dir, cls), exist_ok=True)

for filename in os.listdir(src_dir):
    file_path = os.path.join(src_dir, filename)

    if not os.path.isfile(file_path):
        continue

    if not filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
        continue

    first_char = filename[0].upper()

    if first_char not in classes:
        print(f"跳过未知类别文件: {filename}")
        continue

    target_dir = os.path.join(dst_dir, first_char)

    shutil.copy(file_path, os.path.join(target_dir, filename))

    base_name = os.path.splitext(filename)[0]
    kp_name = base_name + "_kp.npy"
    kp_path = os.path.join(src_dir, kp_name)

    if os.path.exists(kp_path):
        shutil.copy(kp_path, os.path.join(target_dir, kp_name))
    else:
        print(f"缺少 kp 文件: {kp_name}")

print("图片和 kp 已按类别整理完成")