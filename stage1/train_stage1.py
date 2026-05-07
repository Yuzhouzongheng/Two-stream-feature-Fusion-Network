import os
import random
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from datasets import OUHandsSegDataset
from transforms.seg_transforms import build_train_seg_transforms, build_eval_seg_transforms
from engine.seg_trainer import SegTrainer
from models.hgr_stage1 import HGRNetStage1


def seed_everything(seed: int = 60063):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(save_path, model, optimizer, epoch, metrics, args):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
            "args": vars(args),
        },
        save_path,
    )


def load_checkpoint(ckpt_path, model, optimizer=None, map_location="cpu"):
    ckpt = torch.load(ckpt_path, map_location=map_location)
    model.load_state_dict(ckpt["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    return ckpt


def build_loaders(
    train_root,
    test_root,
    image_size,
    batch_size,
    num_workers,
    val_ratio,
    seed,
):
    train_transform = build_train_seg_transforms(image_size=image_size)
    eval_transform = build_eval_seg_transforms(image_size=image_size)

    base_train_dataset = OUHandsSegDataset(
        root=train_root,
        split="train",
        transform=None,
        return_path=False,
    )

    n_total = len(base_train_dataset)
    n_val = int(n_total * val_ratio)
    n_train = n_total - n_val

    if n_val <= 0 or n_train <= 0:
        raise ValueError(
            f"Invalid split with n_total={n_total}, val_ratio={val_ratio}. "
            "Please choose a val_ratio between 0 and 1."
        )

    g = torch.Generator().manual_seed(seed)
    indices = torch.randperm(n_total, generator=g).tolist()

    train_indices = indices[:n_train]
    val_indices = indices[n_train:]

    train_dataset_full = OUHandsSegDataset(
        root=train_root,
        split="train",
        transform=train_transform,
        return_path=False,
    )

    val_dataset_full = OUHandsSegDataset(
        root=train_root,
        split="train",
        transform=eval_transform,
        return_path=False,
    )

    test_dataset = OUHandsSegDataset(
        root=test_root,
        split="test",
        transform=eval_transform,
        return_path=False,
    )

    train_dataset = Subset(train_dataset_full, train_indices)
    val_dataset = Subset(val_dataset_full, val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples:   {len(val_dataset)}")
    print(f"Test samples:  {len(test_dataset)}")

    return train_loader, val_loader, test_loader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_root", type=str, required=True)
    parser.add_argument("--test_root", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default="./outputs/stage1")
    parser.add_argument("--image_size", type=int, default=320)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--val_ratio", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=60063)
    args = parser.parse_args()

    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader = build_loaders(
        train_root=args.train_root,
        test_root=args.test_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    model = HGRNetStage1()
    trainer = SegTrainer(
        model=model,
        device=device,
        lr=args.lr,
    )

    os.makedirs(args.save_dir, exist_ok=True)

    latest_ckpt_path = os.path.join(args.save_dir, "latest.pth")
    best_ckpt_path = os.path.join(args.save_dir, "best.pth")

    best_val_f1 = -1.0

    for epoch in range(1, args.epochs + 1):
        train_metrics = trainer.train_one_epoch(train_loader)
        val_metrics = trainer.evaluate(val_loader)

        print(
            f"[Epoch {epoch:03d}/{args.epochs}] "
            f"train_loss={train_metrics['loss']:.4f} "
            f"train_f1={train_metrics['f1']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_f1={val_metrics['f1']:.4f}"
        )

        save_checkpoint(
            save_path=latest_ckpt_path,
            model=trainer.model,
            optimizer=trainer.optimizer,
            epoch=epoch,
            metrics={
                "train": train_metrics,
                "val": val_metrics,
            },
            args=args,
        )

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            save_checkpoint(
                save_path=best_ckpt_path,
                model=trainer.model,
                optimizer=trainer.optimizer,
                epoch=epoch,
                metrics={
                    "train": train_metrics,
                    "val": val_metrics,
                },
                args=args,
            )
            print(f"Saved best checkpoint with val_f1={best_val_f1:.4f}")

    print(f"\nTraining done. Best val_f1={best_val_f1:.4f}")

    load_checkpoint(best_ckpt_path, trainer.model, optimizer=None, map_location=device)
    test_metrics = trainer.evaluate(test_loader)

    print(
        "\n[Final Test] "
        f"test_loss={test_metrics['loss']:.4f} "
        f"test_precision={test_metrics['precision']:.4f} "
        f"test_recall={test_metrics['recall']:.4f} "
        f"test_f1={test_metrics['f1']:.4f}"
    )


if __name__ == "__main__":
    main()