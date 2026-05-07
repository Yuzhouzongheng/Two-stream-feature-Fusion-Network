import os
import math
import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from datasets import OUHandsSegDataset
from transforms.seg_transforms import build_eval_seg_transforms
from models.hgr_stage1 import HGRNetStage1


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def load_model(ckpt_path: str, device: torch.device):
    model = HGRNetStage1().to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def denormalize_image(image_tensor: torch.Tensor) -> np.ndarray:
    image = image_tensor.cpu() * IMAGENET_STD + IMAGENET_MEAN
    image = image.clamp(0, 1)
    image = image.permute(1, 2, 0).numpy()
    return image


def overlay_mask_on_image(image: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    overlay = image.copy()
    color = np.zeros_like(image)
    color[..., 0] = 1.0

    mask_3d = np.stack([mask, mask, mask], axis=-1)
    overlay = np.where(mask_3d > 0.5, (1 - alpha) * overlay + alpha * color, overlay)
    overlay = np.clip(overlay, 0, 1)
    return overlay


@torch.no_grad()
def visualize_predictions(
    model,
    data_root: str,
    split: str,
    image_size: int,
    device: torch.device,
    threshold: float,
    num_samples: int,
    output_dir: str,
):
    dataset = OUHandsSegDataset(
        root=data_root,
        split=split,
        transform=build_eval_seg_transforms(image_size=image_size),
        return_path=True,
    )

    loader = DataLoader(dataset, batch_size=1, shuffle=True)

    save_dir = Path(output_dir) / "predictions"
    save_dir.mkdir(parents=True, exist_ok=True)

    shown = 0
    for batch in loader:
        if shown >= num_samples:
            break

        image = batch["image"].to(device)
        mask = batch["mask"].to(device)
        image_path = batch["image_path"][0]

        logits = model(image)
        prob = torch.sigmoid(logits)
        pred = (prob >= threshold).float()

        img_np = denormalize_image(image[0])
        gt_np = mask[0, 0].cpu().numpy()
        pred_np = pred[0, 0].cpu().numpy()

        overlay_gt = overlay_mask_on_image(img_np, gt_np)
        overlay_pred = overlay_mask_on_image(img_np, pred_np)

        fig, axes = plt.subplots(2, 3, figsize=(12, 8))

        axes[0, 0].imshow(img_np)
        axes[0, 0].set_title("Image")
        axes[0, 0].axis("off")

        axes[0, 1].imshow(gt_np, cmap="gray")
        axes[0, 1].set_title("GT Mask")
        axes[0, 1].axis("off")

        axes[0, 2].imshow(pred_np, cmap="gray")
        axes[0, 2].set_title(f"Pred Mask (thr={threshold})")
        axes[0, 2].axis("off")

        axes[1, 0].imshow(overlay_gt)
        axes[1, 0].set_title("Overlay GT")
        axes[1, 0].axis("off")

        axes[1, 1].imshow(overlay_pred)
        axes[1, 1].set_title("Overlay Pred")
        axes[1, 1].axis("off")

        diff = np.abs(gt_np - pred_np)
        axes[1, 2].imshow(diff, cmap="hot")
        axes[1, 2].set_title("Abs Diff")
        axes[1, 2].axis("off")

        fig.suptitle(Path(image_path).name)
        plt.tight_layout()

        out_path = save_dir / f"sample_{shown:03d}.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        shown += 1

    print(f"Saved prediction visualizations to: {save_dir}")


def visualize_stem_weights(model, output_dir: str):
    save_dir = Path(output_dir) / "weights"
    save_dir.mkdir(parents=True, exist_ok=True)

    weights = model.stem.weight.detach().cpu()
    num_filters = weights.shape[0]
    ncols = 4
    nrows = math.ceil(num_filters / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 8))
    axes = axes.flatten()

    for i in range(num_filters):
        w = weights[i]
        w_min, w_max = w.min(), w.max()
        w = (w - w_min) / (w_max - w_min + 1e-8)
        img = w.permute(1, 2, 0).numpy()

        axes[i].imshow(img)
        axes[i].set_title(f"F{i}")
        axes[i].axis("off")

    for j in range(num_filters, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    out_path = save_dir / "stem_weights.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved stem weight visualization to: {out_path}")


@torch.no_grad()
def visualize_feature_maps(
    model,
    data_root: str,
    split: str,
    image_size: int,
    device: torch.device,
    sample_index: int,
    num_channels: int,
    output_dir: str,
):
    dataset = OUHandsSegDataset(
        root=data_root,
        split=split,
        transform=build_eval_seg_transforms(image_size=image_size),
        return_path=True,
    )

    if sample_index < 0 or sample_index >= len(dataset):
        raise IndexError(f"sample_index={sample_index} out of range, dataset size={len(dataset)}")

    sample = dataset[sample_index]
    image = sample["image"].unsqueeze(0).to(device)
    image_path = sample["image_path"]

    features = {}

    def save_feature(name):
        def hook(module, inputs, output):
            features[name] = output.detach().cpu()
        return hook

    hooks = [
        model.group1.register_forward_hook(save_feature("group1")),
        model.group3.register_forward_hook(save_feature("group3")),
        model.aspp.register_forward_hook(save_feature("aspp")),
    ]

    _ = model(image)

    for h in hooks:
        h.remove()

    save_dir = Path(output_dir) / "feature_maps"
    save_dir.mkdir(parents=True, exist_ok=True)

    for name in ["group1", "group3", "aspp"]:
        feat = features[name][0]
        c = min(num_channels, feat.shape[0])

        ncols = 4
        nrows = math.ceil(c / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3 * nrows))
        axes = np.array(axes).reshape(-1)

        for i in range(c):
            fmap = feat[i].numpy()
            axes[i].imshow(fmap, cmap="viridis")
            axes[i].set_title(f"{name}-{i}")
            axes[i].axis("off")

        for j in range(c, len(axes)):
            axes[j].axis("off")

        plt.tight_layout()
        out_path = save_dir / f"{name}.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    print(f"Saved feature maps for sample: {image_path}")
    print(f"Saved feature map visualizations to: {save_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True, help="Path to best.pth")
    parser.add_argument("--data_root", type=str, required=True, help="Path to OUHANDS_test or OUHANDS_train")
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"])
    parser.add_argument("--image_size", type=int, default=320)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--num_samples", type=int, default=12)
    parser.add_argument("--sample_index", type=int, default=0)
    parser.add_argument("--num_feature_channels", type=int, default=8)
    parser.add_argument("--output_dir", type=str, default="./outputs/stage1_vis")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = load_model(args.ckpt, device)

    visualize_predictions(
        model=model,
        data_root=args.data_root,
        split=args.split,
        image_size=args.image_size,
        device=device,
        threshold=args.threshold,
        num_samples=args.num_samples,
        output_dir=args.output_dir,
    )

    visualize_stem_weights(
        model=model,
        output_dir=args.output_dir,
    )

    visualize_feature_maps(
        model=model,
        data_root=args.data_root,
        split=args.split,
        image_size=args.image_size,
        device=device,
        sample_index=args.sample_index,
        num_channels=args.num_feature_channels,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()