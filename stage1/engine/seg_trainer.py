from typing import Dict

import torch
import torch.nn as nn


def compute_confusion_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
):
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).float()

    tp = (preds * targets).sum().item()
    fp = (preds * (1.0 - targets)).sum().item()
    fn = ((1.0 - preds) * targets).sum().item()

    return tp, fp, fn


def compute_metrics_from_confusion(
    tp: float,
    fp: float,
    fn: float,
    eps: float = 1e-7,
) -> Dict[str, float]:
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


class SegTrainer:
    def __init__(self, model, device, lr: float = 1e-3):
        self.model = model.to(device)
        self.device = device

        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=lr,
            betas=(0.9, 0.999),
        )

    def train_one_epoch(self, loader, threshold: float = 0.5):
        self.model.train()

        total_loss = 0.0
        num_batches = 0

        total_tp = 0.0
        total_fp = 0.0
        total_fn = 0.0

        for batch in loader:
            images = batch["image"].to(self.device, non_blocking=True)
            masks = batch["mask"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad()

            logits = self.model(images)
            loss = self.criterion(logits, masks)
            loss.backward()
            self.optimizer.step()

            tp, fp, fn = compute_confusion_from_logits(
                logits.detach(),
                masks,
                threshold=threshold,
            )

            total_loss += loss.item()
            total_tp += tp
            total_fp += fp
            total_fn += fn
            num_batches += 1

        metrics = compute_metrics_from_confusion(
            tp=total_tp,
            fp=total_fp,
            fn=total_fn,
        )
        metrics["loss"] = total_loss / max(num_batches, 1)

        return metrics

    @torch.no_grad()
    def evaluate(self, loader, threshold: float = 0.5):
        self.model.eval()

        total_loss = 0.0
        num_batches = 0

        total_tp = 0.0
        total_fp = 0.0
        total_fn = 0.0

        for batch in loader:
            images = batch["image"].to(self.device, non_blocking=True)
            masks = batch["mask"].to(self.device, non_blocking=True)

            logits = self.model(images)
            loss = self.criterion(logits, masks)

            tp, fp, fn = compute_confusion_from_logits(
                logits,
                masks,
                threshold=threshold,
            )

            total_loss += loss.item()
            total_tp += tp
            total_fp += fp
            total_fn += fn
            num_batches += 1

        metrics = compute_metrics_from_confusion(
            tp=total_tp,
            fp=total_fp,
            fn=total_fn,
        )
        metrics["loss"] = total_loss / max(num_batches, 1)

        return metrics