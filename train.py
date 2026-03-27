import time
from dataclasses import dataclass

import torch
import torch.optim as optim
from models import get_model
from utils import build_loaders, count_params, evaluate, set_seed, train_one_epoch


# -------------------------
# 5) Config
# -------------------------
@dataclass
class Config:
    data_dir: str = "./data"
    batch_size: int = 256
    num_workers: int = 8
    epochs: int = 200
    lr: float = 0.1
    weight_decay: float = 5e-4
    momentum: float = 0.9
    label_smoothing: float = 0.0
    seed: int = 0
    use_amp: bool = True
    model_name: str = "resnet18"
    augment: str = "basic"
    coarse_weight: float = 0.2
    ovr_bce_weight: float = 0.5


def main(cfg: Config):
    set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    train_loader, test_loader = build_loaders(
        cfg.data_dir,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        augment=cfg.augment,
    )

    model = get_model(cfg.model_name, num_classes=100).to(device)
    print(f"Model: {cfg.model_name} | params: {count_params(model):,}")

    optimizer = optim.SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
        nesterov=True
    )

    # Cosine schedule is a strong default for CIFAR
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.use_amp and device == "cuda"))

    best_acc = 0.0
    start = time.time()

    for epoch in range(1, cfg.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, optimizer, scaler, device, epoch,
            label_smoothing=cfg.label_smoothing,
            coarse_weight=cfg.coarse_weight,
            ovr_bce_weight=cfg.ovr_bce_weight,
        )
        te_loss, te_acc = evaluate(
            model,
            test_loader,
            device,
            epoch,
            split="Test",
            label_smoothing=cfg.label_smoothing,
            coarse_weight=cfg.coarse_weight,
            ovr_bce_weight=cfg.ovr_bce_weight,
        )
        scheduler.step()

        if te_acc > best_acc:
            best_acc = te_acc
            torch.save(
                {"model": model.state_dict(), "cfg": cfg.__dict__, "best_acc": best_acc},
                f"best_resnet18_cifar100_seed{cfg.seed}.pt"
            )

        print(f"Epoch {epoch:03d} | train acc {tr_acc:.4f} | test acc {te_acc:.4f} | best {best_acc:.4f}")

    elapsed = time.time() - start
    print(f"Done. Best test acc: {best_acc:.4f}. Time: {elapsed/60:.1f} min")


if __name__ == "__main__":
    cfg = Config(
        batch_size=256,
        epochs=200,
        lr=0.1,
        weight_decay=5e-4,
        momentum=0.9,
        label_smoothing=0.0,
        seed=0,
        use_amp=True,
        model_name="resnet18",
        augment="basic",
        coarse_weight=0.2,
        ovr_bce_weight=0.5,
    )
    main(cfg)
