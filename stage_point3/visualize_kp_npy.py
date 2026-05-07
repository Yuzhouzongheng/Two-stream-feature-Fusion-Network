import os
import cv2
import numpy as np
from glob import glob

# 配置
DATA_ROOT = "/root/autodl-tmp/graduate_work/OUHANDS_train_offline_aug/train/hand_data/colour"   # 你的数据根目录
SAVE_ROOT = "/root/autodl-tmp/graduate_work/stage_point3/kp_vis_train"
IMAGE_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")

RECURSIVE = True

MAX_SAMPLES = 10

POINT_RADIUS = 4
LINE_THICKNESS = 2
FONT_SCALE = 0.5
TEXT_THICKNESS = 1

DRAW_INDEX = True


# 手部拓扑连接（21点）
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def safe_read_image(image_path):
    try:
        data = np.fromfile(image_path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def safe_write_image(save_path, image):
    ext = os.path.splitext(save_path)[1]
    ok, buffer = cv2.imencode(ext, image)
    if ok:
        buffer.tofile(save_path)
    return ok


def collect_image_paths(root_dir, recursive=True):
    image_paths = []
    if recursive:
        for ext in IMAGE_EXTS:
            image_paths.extend(glob(os.path.join(root_dir, "**", ext), recursive=True))
    else:
        for ext in IMAGE_EXTS:
            image_paths.extend(glob(os.path.join(root_dir, ext)))
    return sorted(image_paths)


def load_kp_npy(image_path):
    kp_path = os.path.splitext(image_path)[0] + "_kp.npy"
    if not os.path.exists(kp_path):
        return None, kp_path
    coords = np.load(kp_path).astype(np.float32)
    return coords, kp_path


def is_failed_kp(coords):
    if coords is None:
        return True
    if coords.shape != (21, 2):
        return True
    return np.all(coords == 0)


def draw_hand_keypoints(image, coords, draw_index=True):
    h, w = image.shape[:2]
    vis = image.copy()

    pts = []
    for i in range(coords.shape[0]):
        x = int(coords[i, 0] * (w - 1))
        y = int(coords[i, 1] * (h - 1))
        pts.append((x, y))

    for a, b in HAND_CONNECTIONS:
        xa, ya = pts[a]
        xb, yb = pts[b]
        cv2.line(vis, (xa, ya), (xb, yb), (0, 255, 0), LINE_THICKNESS)

    for i, (x, y) in enumerate(pts):
        cv2.circle(vis, (x, y), POINT_RADIUS, (0, 0, 255), -1)
        if draw_index:
            cv2.putText(
                vis, str(i), (x + 4, y - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                FONT_SCALE, (255, 0, 0), TEXT_THICKNESS, cv2.LINE_AA
            )

    return vis


def make_save_path(image_path, data_root, save_root):
    rel_path = os.path.relpath(image_path, data_root)
    rel_dir = os.path.dirname(rel_path)
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    save_dir = os.path.join(save_root, rel_dir)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{base_name}_vis.jpg")
    return save_path


def main():
    image_paths = collect_image_paths(DATA_ROOT, recursive=RECURSIVE)

    if MAX_SAMPLES is not None:
        image_paths = image_paths[:MAX_SAMPLES]

    print(f"Found {len(image_paths)} images to visualize.")

    ok_count = 0
    failed_count = 0
    missing_kp_count = 0

    for idx, image_path in enumerate(image_paths, 1):
        image = safe_read_image(image_path)
        if image is None:
            print(f"[{idx}] read image failed: {image_path}")
            failed_count += 1
            continue

        coords, kp_path = load_kp_npy(image_path)
        save_path = make_save_path(image_path, DATA_ROOT, SAVE_ROOT)

        if coords is None:
            vis = image.copy()
            cv2.putText(
                vis, "MISSING _kp.npy", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA
            )
            safe_write_image(save_path, vis)
            missing_kp_count += 1
            print(f"[{idx}] missing kp: {kp_path}")
            continue

        if is_failed_kp(coords):
            vis = image.copy()
            cv2.putText(
                vis, "KP DETECTION FAILED", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA
            )
            safe_write_image(save_path, vis)
            failed_count += 1
            continue

        vis = draw_hand_keypoints(image, coords, draw_index=DRAW_INDEX)
        safe_write_image(save_path, vis)
        ok_count += 1

        if idx % 50 == 0 or idx == len(image_paths):
            print(
                f"[{idx}/{len(image_paths)}] "
                f"ok={ok_count}, failed={failed_count}, missing_kp={missing_kp_count}"
            )

    print("\nDone.")
    print(f"Visualized OK   : {ok_count}")
    print(f"KP Failed       : {failed_count}")
    print(f"Missing KP File : {missing_kp_count}")
    print(f"Saved to        : {SAVE_ROOT}")


if __name__ == "__main__":
    main()