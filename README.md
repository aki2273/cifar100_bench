# CIFAR-100 Bench

Compact PyTorch benchmark suite for comparing multiple image classification models on CIFAR-100.

## Included

- Single-model training entry point in `train.py`
- Multi-model benchmark runner in `benchmark_models.py`
- Model zoo in `models.py`
- Shared data loading, metrics, and throughput utilities in `utils.py`

The dataset is downloaded automatically through `torchvision` into `./data` by default.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train One Model

```bash
python train.py
```

`train.py` defaults to `resnet18` on CIFAR-100 and writes the best checkpoint to `best_resnet18_cifar100_seed0.pt`.

## Benchmark Multiple Models

```bash
python benchmark_models.py --models all --epochs 30 --augment basic
```

Outputs:

- `benchmark_results.json`
- `benchmark_results.csv`

## Notes

- Uses automatic mixed precision when CUDA is available.
- Supports both standard fine-label accuracy and optional coarse-label metrics for hierarchical variants.
- `data/`, checkpoints, and generated benchmark outputs are ignored by git.
