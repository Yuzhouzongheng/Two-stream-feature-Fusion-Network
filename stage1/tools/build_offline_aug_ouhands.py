import os
import random
import argparse
from pathlib import Path
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMG_EXTS


def build_pairs(colour_dir: Path, mask_dir: Path):
    image_files = sorted([p for p in colour_dir.iterdir() if p.is_file() and is_image_file(p)])
    mask_map = {p.stem: p for p in mask_dir.iterdir() if p.is_file() and is_image_file(p)}

    pairs = []
    for img_path in image_files:
        if img_path.stem in mask_map:
            pairs.append((img_path, mask_map[img_path.stem]))
    return pairs


def random_offline_transform(image: Image.Image, mask: Image.Image):
    width, height = image.size

    zoom_mag = random.uniform(0.15, 0.20)
    if random.random() < 0.5:
        scale = 1.0 - zoom_mag
    else:
        scale = 1.0 + zoom_mag

    tx = random.uniform(0.15, 0.20)
    ty = random.uniform(0.15, 0.20)

    if random.random() < 0.5:
        tx = -tx
    if random.random() < 0.5:
        ty = -ty

    translate = (int(round(tx * width)), int(round(ty * height)))

    image = TF.affine(
        image,
        angle=0.0,
        translate=translate,
        scale=scale,
        shear=0.0,
        interpolation=InterpolationMode.BILINEAR,
        fill=0,
    )
    mask = TF.affine(
        mask,
        angle=0.0,
        translate=translate,
        scale=scale,
        shear=0.0,
        interpolation=InterpolationMode.NEAREST,
        fill=0,
    )
    return image, mask


def copy_original(img_path: Path, mask_path: Path, out_colour: Path, out_mask: Path):
    image = Image.open(img_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")

    image.save(out_colour / img_path.name)
    mask.save(out_mask / mask_path.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src_root", type=str, required=True)
    parser.add_argument("--dst_root", type=str, required=True)
    parser.add_argument("--num_aug", type=int, default=3, help="3 means original + 3 aug = 4x total")
    parser.add_argument("--seed", type=int, default=60063)
    args = parser.parse_args()

    random.seed(args.seed)

    src_root = Path(args.src_root)
    dst_root = Path(args.dst_root)

    src_colour = src_root / "train" / "hand_data" / "colour"
    src_mask = src_root / "train" / "hand_data" / "segmentation"

    dst_colour = dst_root / "train" / "hand_data" / "colour"
    dst_mask = dst_root / "train" / "hand_data" / "segmentation"

    dst_colour.mkdir(parents=True, exist_ok=True)
    dst_mask.mkdir(parents=True, exist_ok=True)

    pairs = build_pairs(src_colour, src_mask)
    print(f"Found {len(pairs)} pairs")

    for img_path, mask_path in pairs:
        copy_original(img_path, mask_path, dst_colour, dst_mask)

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        for i in range(args.num_aug):
            aug_img, aug_mask = random_offline_transform(image, mask)

            aug_img_name = f"{img_path.stem}_aug{i+1}{img_path.suffix}"
            aug_mask_name = f"{mask_path.stem}_aug{i+1}{mask_path.suffix}"

            aug_img.save(dst_colour / aug_img_name)
            aug_mask.save(dst_mask / aug_mask_name)

    print("Done.")
    print(f"Offline-augmented dataset saved to: {dst_root}")


if __name__ == "__main__":
    main()