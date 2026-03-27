import argparse
import json
import csv
import time
from dataclasses import asdict, dataclass
from typing import Dict, List

import torch
import torch.optim as optim

from models import get_model, list_models
from utils import (
    build_loaders,
    count_params,
    evaluate_topk,
    measure_inference_throughput,
    model_size_mb,
    set_seed,
    train_one_epoch,
)


@dataclass
class BenchmarkConfig:
    data_dir: str = "./data"
    batch_size: int = 256
    num_workers: int = 8
    epochs: int = 30
    lr: float = 0.1
    weight_decay: float = 5e-4
    momentum: float = 0.9
    label_smoothing: float = 0.0
    seed: int = 0
    use_amp: bool = True
    augment: str = "basic"
    device: str = "auto"
    throughput_batches: int = 20
    coarse_weight: float = 0.2
    ovr_bce_weight: float = 0.5


def _parse_weights(text: str) -> Dict[str, float]:
    weights = {"acc": 0.6, "speed": 0.2, "params": 0.2}
    if not text:
        return weights
    items = text.split(",")
    for item in items:
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        k = k.strip()
        v = float(v.strip())
        if k in weights:
            weights[k] = v
    total = sum(weights.values())
    if total > 0:
        weights = {k: v / total for k, v in weights.items()}
    return weights


def _normalize(values: List[float], higher_better: bool = True) -> List[float]:
    if not values:
        return []
    vmin = min(values)
    vmax = max(values)
    if vmax == vmin:
        return [0.0 for _ in values]
    if higher_better:
        return [(v - vmin) / (vmax - vmin) for v in values]
    return [(vmax - v) / (vmax - vmin) for v in values]


def benchmark_model(cfg: BenchmarkConfig, model_name: str, train_loader, test_loader) -> Dict[str, float]:
    set_seed(cfg.seed)
    device = cfg.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = get_model(model_name, num_classes=100).to(device)
    params = count_params(model)
    size_mb = model_size_mb(model)

    optimizer = optim.SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
        nesterov=True,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.use_amp and device == "cuda"))

    best_acc1 = 0.0
    best_acc5 = 0.0
    best_coarse = 0.0
    total_train_time = 0.0

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            epoch,
            label_smoothing=cfg.label_smoothing,
            coarse_weight=cfg.coarse_weight,
            ovr_bce_weight=cfg.ovr_bce_weight,
        )
        total_train_time += time.perf_counter() - t0
        metrics = evaluate_topk(model, test_loader, device, split=f"Test {epoch}")
        best_acc1 = max(best_acc1, metrics["acc@1"])
        best_acc5 = max(best_acc5, metrics["acc@5"])
        if "coarse_acc" in metrics:
            best_coarse = max(best_coarse, metrics["coarse_acc"])
        scheduler.step()

    throughput = measure_inference_throughput(
        model, test_loader, device, num_batches=cfg.throughput_batches
    )

    result = {
        "model": model_name,
        "best_acc1": best_acc1,
        "best_acc5": best_acc5,
        "params": float(params),
        "size_mb": float(size_mb),
        "train_time_s": float(total_train_time),
        "train_time_per_epoch_s": float(total_train_time / max(1, cfg.epochs)),
        "throughput_img_s": float(throughput),
    }
    if best_coarse > 0:
        result["best_coarse_acc"] = best_coarse
    return result


def main():
    parser = argparse.ArgumentParser(description="Benchmark CIFAR-100 models.")
    parser.add_argument("--models", default="all", help="Comma-separated model names or 'all'.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--amp", dest="use_amp", action="store_true")
    parser.add_argument("--no-amp", dest="use_amp", action="store_false")
    parser.set_defaults(use_amp=True)
    parser.add_argument("--augment", choices=["basic", "strong"], default="basic")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--throughput-batches", type=int, default=20)
    parser.add_argument("--coarse-weight", type=float, default=0.2)
    parser.add_argument("--ovr-bce-weight", type=float, default=0.5)
    parser.add_argument("--score-weights", default="acc=0.6,speed=0.2,params=0.2")
    parser.add_argument("--json-out", default="benchmark_results.json")
    parser.add_argument("--csv-out", default="benchmark_results.csv")
    args = parser.parse_args()

    cfg = BenchmarkConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
        label_smoothing=args.label_smoothing,
        seed=args.seed,
        use_amp=args.use_amp,
        augment=args.augment,
        device=args.device,
        throughput_batches=args.throughput_batches,
        coarse_weight=args.coarse_weight,
        ovr_bce_weight=args.ovr_bce_weight,
    )

    available = [m.name for m in list_models()]
    if args.models.lower() == "all":
        model_names = available
    else:
        model_names = [m.strip() for m in args.models.split(",") if m.strip()]
        missing = [m for m in model_names if m not in available]
        if missing:
            raise ValueError(f"Unknown model(s): {', '.join(missing)}")

    train_loader, test_loader = build_loaders(
        cfg.data_dir,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        augment=cfg.augment,
    )

    results = []
    for name in model_names:
        print(f"\n=== Benchmarking {name} ===")
        results.append(benchmark_model(cfg, name, train_loader, test_loader))

    # Compute overall score.
    weights = _parse_weights(args.score_weights)
    acc_vals = [r["best_acc1"] for r in results]
    speed_vals = [r["throughput_img_s"] for r in results]
    params_vals = [r["params"] for r in results]

    acc_norm = _normalize(acc_vals, higher_better=True)
    speed_norm = _normalize(speed_vals, higher_better=True)
    params_norm = _normalize(params_vals, higher_better=False)

    for i, r in enumerate(results):
        score = (
            weights["acc"] * acc_norm[i]
            + weights["speed"] * speed_norm[i]
            + weights["params"] * params_norm[i]
        )
        r["score"] = float(score)

    best_acc = max(results, key=lambda r: r["best_acc1"])
    best_speed = max(results, key=lambda r: r["throughput_img_s"])
    best_params = min(results, key=lambda r: r["params"])
    best_overall = max(results, key=lambda r: r["score"])

    print("\n=== Best By Metric ===")
    print(f"Best acc@1: {best_acc['model']} ({best_acc['best_acc1']:.4f})")
    print(f"Best speed: {best_speed['model']} ({best_speed['throughput_img_s']:.1f} img/s)")
    print(f"Smallest params: {best_params['model']} ({best_params['params']:.0f})")
    print(f"Overall best (score): {best_overall['model']} ({best_overall['score']:.4f})")

    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump({"config": asdict(cfg), "results": results}, f, indent=2)

    with open(args.csv_out, "w", newline="", encoding="utf-8") as f:
        fieldnames = list(results[0].keys()) if results else []
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    print(f"\nSaved: {args.json_out}, {args.csv_out}")


if __name__ == "__main__":
    main()
