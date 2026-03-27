from __future__ import annotations

import os
import random
import io
import time
from typing import Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def accuracy_top1(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == y).float().mean().item()


@torch.no_grad()
def accuracy_topk(logits: torch.Tensor, y: torch.Tensor, k: int = 5) -> float:
    topk = logits.topk(k, dim=1).indices
    correct = topk.eq(y.view(-1, 1)).any(dim=1).float().mean().item()
    return correct


class Cutout:
    def __init__(self, size: int = 8, p: float = 0.5):
        self.size = size
        self.p = p

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return img
        c, h, w = img.shape
        cutout_size = min(self.size, h, w)
        cy = random.randint(0, h - 1)
        cx = random.randint(0, w - 1)
        y1 = max(0, cy - cutout_size // 2)
        y2 = min(h, cy + cutout_size // 2)
        x1 = max(0, cx - cutout_size // 2)
        x2 = min(w, cx + cutout_size // 2)
        img[:, y1:y2, x1:x2] = 0
        return img


def get_data_transforms(augment: str = "basic") -> Tuple[transforms.Compose, transforms.Compose]:
    mean = (0.5071, 0.4867, 0.4408)
    std = (0.2675, 0.2565, 0.2761)

    if augment == "strong":
        train_tfms = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            Cutout(size=8, p=0.5),
        ])
    else:
        train_tfms = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    test_tfms = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    return train_tfms, test_tfms


def build_loaders(
    data_dir: str,
    batch_size: int,
    num_workers: int,
    augment: str = "basic",
) -> Tuple[DataLoader, DataLoader]:
    train_tfms, test_tfms = get_data_transforms(augment=augment)

    train_ds = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=train_tfms)
    test_ds = datasets.CIFAR100(root=data_dir, train=False, download=True, transform=test_tfms)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    return train_loader, test_loader


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_mb(model: torch.nn.Module) -> float:
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.getbuffer().nbytes / (1024 * 1024)


def _cross_entropy_with_smoothing(logits: torch.Tensor, y: torch.Tensor, label_smoothing: float) -> torch.Tensor:
    if label_smoothing <= 0:
        return F.cross_entropy(logits, y)
    log_probs = F.log_softmax(logits, dim=1)
    nll = -log_probs.gather(dim=1, index=y.unsqueeze(1)).squeeze(1)
    smooth = -log_probs.mean(dim=1)
    loss = (1 - label_smoothing) * nll + label_smoothing * smooth
    return loss.mean()


def forward_for_eval(model, x: torch.Tensor) -> torch.Tensor:
    out = model(x)
    if isinstance(out, tuple):
        return out[0]
    return out


def compute_loss_and_logits(
    model,
    x: torch.Tensor,
    y: torch.Tensor,
    label_smoothing: float = 0.0,
    coarse_weight: float = 0.2,
    ovr_bce_weight: float = 0.5,
):
    if getattr(model, "is_hier", False):
        fine_logits, coarse_logits = model(x, return_coarse=True)
        fine_loss = _cross_entropy_with_smoothing(fine_logits, y, label_smoothing)
        coarse_y = model.fine_to_coarse_tensor[y]
        coarse_loss = _cross_entropy_with_smoothing(coarse_logits, coarse_y, label_smoothing)
        loss = fine_loss + coarse_weight * coarse_loss
        return fine_logits, loss

    if getattr(model, "is_ovr", False):
        if model.use_meta:
            meta_logits, raw_logits = model(x, return_raw=True)
            ce_loss = _cross_entropy_with_smoothing(meta_logits, y, label_smoothing)
            targets = F.one_hot(y, num_classes=raw_logits.size(1)).float()
            bce_loss = F.binary_cross_entropy_with_logits(raw_logits, targets)
            loss = ce_loss + ovr_bce_weight * bce_loss
            return meta_logits, loss
        raw_logits = model(x)
        targets = F.one_hot(y, num_classes=raw_logits.size(1)).float()
        loss = F.binary_cross_entropy_with_logits(raw_logits, targets)
        return raw_logits, loss

    logits = model(x)
    loss = _cross_entropy_with_smoothing(logits, y, label_smoothing)
    return logits, loss


@torch.no_grad()
def measure_inference_throughput(model, loader, device, num_batches: int = 20) -> float:
    model.eval()
    total_images = 0
    if device == "cuda":
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        for i, (x, _) in enumerate(loader):
            if i >= num_batches:
                break
            x = x.to(device)
            _ = model(x)
            total_images += x.size(0)
        end.record()
        torch.cuda.synchronize()
        elapsed_ms = start.elapsed_time(end)
    else:
        start_time = time.perf_counter()
        for i, (x, _) in enumerate(loader):
            if i >= num_batches:
                break
            _ = model(x.to(device))
            total_images += x.size(0)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    if total_images == 0 or elapsed_ms <= 0:
        return 0.0
    return total_images / (elapsed_ms / 1000.0)


@torch.no_grad()
def evaluate_topk(model, loader, device, split: str = "Test", topk: Tuple[int, ...] = (1, 5)):
    model.eval()
    total_loss, n = 0.0, 0
    total_correct = {k: 0.0 for k in topk}
    total_coarse = 0.0

    pbar = tqdm(loader, desc=split, leave=False)
    for x, y in pbar:
        x, y = x.to(device), y.to(device)
        if getattr(model, "is_hier", False):
            logits, coarse_logits = model(x, return_coarse=True)
            coarse_y = model.fine_to_coarse_tensor[y]
            total_coarse += (coarse_logits.argmax(dim=1) == coarse_y).float().sum().item()
        else:
            logits = model(x)
        loss = F.cross_entropy(logits, y)

        bs = x.size(0)
        total_loss += loss.item() * bs
        n += bs

        for k in topk:
            preds = logits.topk(k, dim=1).indices
            total_correct[k] += preds.eq(y.view(-1, 1)).any(dim=1).float().sum().item()

        metrics = {f"acc@{k}": total_correct[k] / n for k in topk}
        if getattr(model, "is_hier", False):
            metrics["coarse_acc"] = total_coarse / n
        pbar.set_postfix(loss=total_loss / n, **metrics)

    metrics = {f"acc@{k}": total_correct[k] / n for k in topk}
    if getattr(model, "is_hier", False):
        metrics["coarse_acc"] = total_coarse / n
    metrics["loss"] = total_loss / n
    return metrics


def train_one_epoch(
    model,
    loader,
    optimizer,
    scaler,
    device,
    epoch,
    label_smoothing=0.0,
    coarse_weight: float = 0.2,
    ovr_bce_weight: float = 0.5,
):
    model.train()
    total_loss, total_acc, n = 0.0, 0.0, 0

    pbar = tqdm(loader, desc=f"Train {epoch}", leave=False)
    for x, y in pbar:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type="cuda", enabled=(scaler is not None)):
            logits, loss = compute_loss_and_logits(
                model,
                x,
                y,
                label_smoothing=label_smoothing,
                coarse_weight=coarse_weight,
                ovr_bce_weight=ovr_bce_weight,
            )

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        bs = x.size(0)
        acc = accuracy_top1(logits, y)

        total_loss += loss.item() * bs
        total_acc += acc * bs
        n += bs

        pbar.set_postfix(loss=total_loss / n, acc=total_acc / n)

    return total_loss / n, total_acc / n


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    epoch,
    split="Test",
    label_smoothing: float = 0.0,
    coarse_weight: float = 0.2,
    ovr_bce_weight: float = 0.5,
):
    model.eval()
    total_loss, total_acc, n = 0.0, 0.0, 0

    pbar = tqdm(loader, desc=f"{split} {epoch}", leave=False)
    for x, y in pbar:
        x, y = x.to(device), y.to(device)
        logits, loss = compute_loss_and_logits(
            model,
            x,
            y,
            label_smoothing=label_smoothing,
            coarse_weight=coarse_weight,
            ovr_bce_weight=ovr_bce_weight,
        )
        bs = x.size(0)
        acc = accuracy_top1(logits, y)

        total_loss += loss.item() * bs
        total_acc += acc * bs
        n += bs
        pbar.set_postfix(loss=total_loss / n, acc=total_acc / n)

    return total_loss / n, total_acc / n
