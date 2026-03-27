from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


_CIFAR100_COARSE_LABELS = [
    "aquatic_mammals",
    "fish",
    "flowers",
    "food_containers",
    "fruit_and_vegetables",
    "household_electrical_devices",
    "household_furniture",
    "insects",
    "large_carnivores",
    "large_man-made_outdoor_things",
    "large_natural_outdoor_scenes",
    "large_omnivores_and_herbivores",
    "medium_mammals",
    "non-insect_invertebrates",
    "people",
    "reptiles",
    "small_mammals",
    "trees",
    "vehicles_1",
    "vehicles_2",
]

_CIFAR100_FINE_LABELS = [
    "apple",
    "aquarium_fish",
    "baby",
    "bear",
    "beaver",
    "bed",
    "bee",
    "beetle",
    "bicycle",
    "bottle",
    "bowl",
    "boy",
    "bridge",
    "bus",
    "butterfly",
    "camel",
    "can",
    "castle",
    "caterpillar",
    "cattle",
    "chair",
    "chimpanzee",
    "clock",
    "cloud",
    "cockroach",
    "couch",
    "crab",
    "crocodile",
    "cup",
    "dinosaur",
    "dolphin",
    "elephant",
    "flatfish",
    "forest",
    "fox",
    "girl",
    "hamster",
    "house",
    "kangaroo",
    "computer_keyboard",
    "lamp",
    "lawn_mower",
    "leopard",
    "lion",
    "lizard",
    "lobster",
    "man",
    "maple_tree",
    "motorcycle",
    "mountain",
    "mouse",
    "mushroom",
    "oak_tree",
    "orange",
    "orchid",
    "otter",
    "palm_tree",
    "pear",
    "pickup_truck",
    "pine_tree",
    "plain",
    "plate",
    "poppy",
    "porcupine",
    "possum",
    "rabbit",
    "raccoon",
    "ray",
    "road",
    "rocket",
    "rose",
    "sea",
    "seal",
    "shark",
    "shrew",
    "skunk",
    "skyscraper",
    "snail",
    "snake",
    "spider",
    "squirrel",
    "streetcar",
    "sunflower",
    "sweet_pepper",
    "table",
    "tank",
    "telephone",
    "television",
    "tiger",
    "tractor",
    "train",
    "trout",
    "tulip",
    "turtle",
    "wardrobe",
    "whale",
    "willow_tree",
    "wolf",
    "woman",
    "worm",
]

_FINE_TO_COARSE = {
    "beaver": 0,
    "dolphin": 0,
    "otter": 0,
    "seal": 0,
    "whale": 0,
    "aquarium_fish": 1,
    "flatfish": 1,
    "ray": 1,
    "shark": 1,
    "trout": 1,
    "orchid": 2,
    "poppy": 2,
    "rose": 2,
    "sunflower": 2,
    "tulip": 2,
    "bottle": 3,
    "bowl": 3,
    "can": 3,
    "cup": 3,
    "plate": 3,
    "apple": 4,
    "mushroom": 4,
    "orange": 4,
    "pear": 4,
    "sweet_pepper": 4,
    "clock": 5,
    "computer_keyboard": 5,
    "lamp": 5,
    "telephone": 5,
    "television": 5,
    "bed": 6,
    "chair": 6,
    "couch": 6,
    "table": 6,
    "wardrobe": 6,
    "bee": 7,
    "beetle": 7,
    "butterfly": 7,
    "caterpillar": 7,
    "cockroach": 7,
    "bear": 8,
    "leopard": 8,
    "lion": 8,
    "tiger": 8,
    "wolf": 8,
    "bridge": 9,
    "castle": 9,
    "house": 9,
    "road": 9,
    "skyscraper": 9,
    "cloud": 10,
    "forest": 10,
    "mountain": 10,
    "plain": 10,
    "sea": 10,
    "camel": 11,
    "cattle": 11,
    "chimpanzee": 11,
    "elephant": 11,
    "kangaroo": 11,
    "fox": 12,
    "porcupine": 12,
    "possum": 12,
    "raccoon": 12,
    "skunk": 12,
    "crab": 13,
    "lobster": 13,
    "snail": 13,
    "spider": 13,
    "worm": 13,
    "baby": 14,
    "boy": 14,
    "girl": 14,
    "man": 14,
    "woman": 14,
    "crocodile": 15,
    "dinosaur": 15,
    "lizard": 15,
    "snake": 15,
    "turtle": 15,
    "hamster": 16,
    "mouse": 16,
    "rabbit": 16,
    "shrew": 16,
    "squirrel": 16,
    "maple_tree": 17,
    "oak_tree": 17,
    "palm_tree": 17,
    "pine_tree": 17,
    "willow_tree": 17,
    "bicycle": 18,
    "bus": 18,
    "motorcycle": 18,
    "pickup_truck": 18,
    "train": 18,
    "lawn_mower": 19,
    "rocket": 19,
    "streetcar": 19,
    "tank": 19,
    "tractor": 19,
}

CIFAR100_FINE_TO_COARSE = [_FINE_TO_COARSE[name] for name in _CIFAR100_FINE_LABELS]
CIFAR100_COARSE_TO_FINE = [
    [i for i, c in enumerate(CIFAR100_FINE_TO_COARSE) if c == coarse]
    for coarse in range(len(_CIFAR100_COARSE_LABELS))
]
def _conv3x3(in_ch: int, out_ch: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)


def _conv1x1(in_ch: int, out_ch: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = _conv3x3(in_ch, out_ch, stride=stride)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = _conv3x3(out_ch, out_ch, stride=1)
        self.bn2 = nn.BatchNorm2d(out_ch)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                _conv1x1(in_ch, out_ch, stride=stride),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class PreActBlock(nn.Module):
    expansion = 1

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.conv1 = _conv3x3(in_ch, out_ch, stride=stride)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.conv2 = _conv3x3(out_ch, out_ch, stride=1)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                _conv1x1(in_ch, out_ch, stride=stride),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(x))
        shortcut = self.shortcut(out) if len(self.shortcut) > 0 else x
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        out += shortcut
        return out


class CIFARResNet(nn.Module):
    def __init__(self, block: nn.Module, num_blocks: List[int], num_classes: int = 100, base_width: int = 64):
        super().__init__()
        self.in_ch = base_width
        self.conv1 = _conv3x3(3, base_width, stride=1)
        self.bn1 = nn.BatchNorm2d(base_width)

        self.layer1 = self._make_layer(block, base_width, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, base_width * 2, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, base_width * 4, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, base_width * 8, num_blocks[3], stride=2)

        self.fc = nn.Linear(base_width * 8 * block.expansion, num_classes)

    def _make_layer(self, block: nn.Module, out_ch: int, nblocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (nblocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_ch, out_ch, stride=s))
            self.in_ch = out_ch * block.expansion
        return nn.Sequential(*layers)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, 1)
        out = out.flatten(1)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.forward_features(x)
        out = self.fc(out)
        return out


class CIFARPreActResNet(CIFARResNet):
    def __init__(self, num_blocks: List[int], num_classes: int = 100, base_width: int = 64):
        super().__init__(PreActBlock, num_blocks, num_classes=num_classes, base_width=base_width)


class DepthwiseSeparableBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.dw_bn = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.pw_bn = nn.BatchNorm2d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.dw_bn(self.dw(x)))
        x = F.relu(self.pw_bn(self.pw(x)))
        return x


class CIFARDepthwiseNet(nn.Module):
    def __init__(self, num_classes: int = 100, width_mult: float = 0.75):
        super().__init__()
        ch1 = int(64 * width_mult)
        ch2 = int(128 * width_mult)
        ch3 = int(256 * width_mult)

        self.stem = nn.Sequential(
            _conv3x3(3, ch1, stride=1),
            nn.BatchNorm2d(ch1),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            DepthwiseSeparableBlock(ch1, ch1, stride=1),
            DepthwiseSeparableBlock(ch1, ch2, stride=2),
        )
        self.stage2 = nn.Sequential(
            DepthwiseSeparableBlock(ch2, ch2, stride=1),
            DepthwiseSeparableBlock(ch2, ch3, stride=2),
        )
        self.stage3 = nn.Sequential(
            DepthwiseSeparableBlock(ch3, ch3, stride=1),
        )
        self.head = nn.Linear(ch3, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        x = self.head(x)
        return x


class InvertedResidual(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int, expand_ratio: int):
        super().__init__()
        hidden_dim = in_ch * expand_ratio
        self.use_residual = stride == 1 and in_ch == out_ch

        layers = []
        if expand_ratio != 1:
            layers.append(nn.Conv2d(in_ch, hidden_dim, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))

        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ])

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_residual:
            out = x + out
        return out


class CIFARMobileNetV2(nn.Module):
    def __init__(self, num_classes: int = 100, width_mult: float = 0.5):
        super().__init__()
        def _make_divisible(v: int, divisor: int = 8) -> int:
            return int((v + divisor / 2) // divisor * divisor)

        input_ch = _make_divisible(int(32 * width_mult))
        last_ch = _make_divisible(int(1280 * width_mult)) if width_mult < 1.0 else 1280

        self.stem = nn.Sequential(
            _conv3x3(3, input_ch, stride=1),
            nn.BatchNorm2d(input_ch),
            nn.ReLU6(inplace=True),
        )

        cfg: List[Tuple[int, int, int, int]] = [
            # t, c, n, s
            (1, 16, 1, 1),
            (6, 24, 2, 2),
            (6, 32, 3, 2),
            (6, 64, 4, 2),
            (6, 96, 3, 1),
            (6, 160, 3, 1),
            (6, 320, 1, 1),
        ]

        layers: List[nn.Module] = []
        in_ch = input_ch
        for t, c, n, s in cfg:
            out_ch = _make_divisible(int(c * width_mult))
            for i in range(n):
                stride = s if i == 0 else 1
                layers.append(InvertedResidual(in_ch, out_ch, stride=stride, expand_ratio=t))
                in_ch = out_ch

        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, last_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(last_ch),
            nn.ReLU6(inplace=True),
        )
        self.classifier = nn.Linear(last_ch, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = self.head(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        x = self.classifier(x)
        return x


class SqueezeExcite(nn.Module):
    def __init__(self, ch: int, reduction: int = 16):
        super().__init__()
        hidden = max(8, ch // reduction)
        self.fc1 = nn.Conv2d(ch, hidden, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden, ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = F.adaptive_avg_pool2d(x, 1)
        scale = F.relu(self.fc1(scale))
        scale = torch.sigmoid(self.fc2(scale))
        return x * scale


class SEBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, reduction: int = 16):
        super().__init__()
        self.conv1 = _conv3x3(in_ch, out_ch, stride=stride)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = _conv3x3(out_ch, out_ch, stride=1)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SqueezeExcite(out_ch, reduction=reduction)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                _conv1x1(in_ch, out_ch, stride=stride),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out += self.shortcut(x)
        out = F.relu(out)
        return out


def _channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:
    b, c, h, w = x.size()
    x = x.view(b, groups, c // groups, h, w)
    x = x.transpose(1, 2).contiguous()
    return x.view(b, c, h, w)


class ShuffleNetUnit(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int):
        super().__init__()
        self.stride = stride
        branch_out = out_ch // 2

        if stride == 1:
            self.branch1 = nn.Identity()
            in_ch = in_ch // 2
        else:
            self.branch1 = nn.Sequential(
                nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
                nn.BatchNorm2d(in_ch),
                nn.Conv2d(in_ch, branch_out, kernel_size=1, bias=False),
                nn.BatchNorm2d(branch_out),
                nn.ReLU(inplace=True),
            )

        self.branch2 = nn.Sequential(
            nn.Conv2d(in_ch, branch_out, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_out, branch_out, kernel_size=3, stride=stride, padding=1, groups=branch_out, bias=False),
            nn.BatchNorm2d(branch_out),
            nn.Conv2d(branch_out, branch_out, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride == 1:
            x1, x2 = x.chunk(2, dim=1)
            out = torch.cat((x1, self.branch2(x2)), dim=1)
        else:
            out = torch.cat((self.branch1(x), self.branch2(x)), dim=1)
        out = _channel_shuffle(out, 2)
        return out


class CIFARShuffleNetV2(nn.Module):
    def __init__(self, num_classes: int = 100, width_mult: float = 0.5):
        super().__init__()
        stage_repeats = [4, 8, 4]
        stage_out_channels = {
            0.5: [24, 48, 96, 192],
            1.0: [24, 116, 232, 464],
        }
        if width_mult not in stage_out_channels:
            raise ValueError("width_mult must be 0.5 or 1.0")

        out_channels = stage_out_channels[width_mult]
        input_ch = out_channels[0]

        self.stem = nn.Sequential(
            _conv3x3(3, input_ch, stride=1),
            nn.BatchNorm2d(input_ch),
            nn.ReLU(inplace=True),
        )

        stages = []
        in_ch = input_ch
        for idx, repeats in enumerate(stage_repeats):
            out_ch = out_channels[idx + 1]
            for i in range(repeats):
                stride = 2 if i == 0 else 1
                stages.append(ShuffleNetUnit(in_ch, out_ch, stride=stride))
                in_ch = out_ch
        self.stages = nn.Sequential(*stages)
        self.head = nn.Linear(in_ch, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        x = self.head(x)
        return x


class ConvMixerBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim, bias=False)
        self.dw_bn = nn.BatchNorm2d(dim)
        self.pw = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.pw_bn = nn.BatchNorm2d(dim)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.dw_bn(self.dw(x)))
        x = x + out
        x = self.act(self.pw_bn(self.pw(x)))
        return x


class CIFARConvMixer(nn.Module):
    def __init__(self, num_classes: int = 100, dim: int = 128, depth: int = 6, patch_size: int = 2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*[ConvMixerBlock(dim) for _ in range(depth)])
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        x = self.head(x)
        return x


class HopfieldLayer(nn.Module):
    def __init__(self, dim: int, steps: int = 3, beta: float = 1.0):
        super().__init__()
        self.steps = steps
        self.beta = beta
        self.weight = nn.Parameter(torch.empty(dim, dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        w = 0.5 * (self.weight + self.weight.t())
        w = w - torch.diag(torch.diagonal(w))

        state = torch.tanh(h)
        for _ in range(self.steps):
            state = torch.tanh(self.beta * (state @ w + h + self.bias))
        return state


class HopfieldClassifier(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        feature_dim: int,
        num_classes: int = 100,
        memory_steps: int = 3,
        beta: float = 1.0,
    ):
        super().__init__()
        self.backbone = backbone
        self.field = nn.Linear(feature_dim, feature_dim)
        self.hopfield = HopfieldLayer(feature_dim, steps=memory_steps, beta=beta)
        self.head = nn.Linear(feature_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone.forward_features(x)
        field = self.field(feats)
        state = self.hopfield(field)
        logits = self.head(state)
        return logits


class OneVsRestEnsemble(nn.Module):
    def __init__(self, backbone: nn.Module, feature_dim: int, num_classes: int = 100, use_meta: bool = True):
        super().__init__()
        self.backbone = backbone
        self.num_classes = num_classes
        self.use_meta = use_meta
        self.is_ovr = True
        self.heads = nn.ModuleList([nn.Linear(feature_dim, 1) for _ in range(num_classes)])
        self.meta = nn.Linear(num_classes, num_classes) if use_meta else None

    def forward(self, x: torch.Tensor, return_raw: bool = False):
        feats = self.backbone.forward_features(x)
        raw_logits = torch.cat([head(feats) for head in self.heads], dim=1)
        if self.meta is None:
            return raw_logits
        meta_logits = self.meta(raw_logits)
        if return_raw:
            return meta_logits, raw_logits
        return meta_logits


class HierarchicalCIFAR100(nn.Module):
    def __init__(self, backbone: nn.Module, feature_dim: int):
        super().__init__()
        self.backbone = backbone
        self.coarse_head = nn.Linear(feature_dim, 20)
        self.fine_heads = nn.ModuleList([nn.Linear(feature_dim, 5) for _ in range(20)])
        self.is_hier = True

        self.coarse_to_fine = CIFAR100_COARSE_TO_FINE
        self.fine_to_coarse = CIFAR100_FINE_TO_COARSE
        self.register_buffer(
            "fine_to_coarse_tensor",
            torch.tensor(self.fine_to_coarse, dtype=torch.long),
            persistent=False,
        )

    def forward(self, x: torch.Tensor, return_coarse: bool = False):
        feats = self.backbone.forward_features(x)
        coarse_logits = self.coarse_head(feats)
        coarse_log_probs = F.log_softmax(coarse_logits, dim=1)

        batch = x.size(0)
        fine_logits = feats.new_zeros((batch, 100))

        for coarse_idx, fine_idxs in enumerate(self.coarse_to_fine):
            logits_c = self.fine_heads[coarse_idx](feats)
            logits_c = logits_c + coarse_log_probs[:, coarse_idx : coarse_idx + 1]
            fine_logits[:, fine_idxs] = logits_c

        if return_coarse:
            return fine_logits, coarse_logits
        return fine_logits


class MixtureOfExpertsClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, feature_dim: int, num_classes: int = 100, num_experts: int = 4):
        super().__init__()
        self.backbone = backbone
        self.num_experts = num_experts
        self.is_moe = True
        self.experts = nn.ModuleList([nn.Linear(feature_dim, num_classes) for _ in range(num_experts)])
        self.gate = nn.Linear(feature_dim, num_experts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone.forward_features(x)
        gate_logits = self.gate(feats)
        gate = F.softmax(gate_logits, dim=1)
        expert_logits = torch.stack([expert(feats) for expert in self.experts], dim=1)
        weighted = (expert_logits * gate.unsqueeze(-1)).sum(dim=1)
        return weighted


def resnet18_cifar(num_classes: int = 100) -> nn.Module:
    return CIFARResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)


def resnet20_cifar(num_classes: int = 100) -> nn.Module:
    return CIFARResNet(BasicBlock, [3, 3, 3, 3], num_classes=num_classes, base_width=16)


def resnet32_cifar(num_classes: int = 100) -> nn.Module:
    return CIFARResNet(BasicBlock, [5, 5, 5, 5], num_classes=num_classes, base_width=16)


def resnet56_cifar(num_classes: int = 100) -> nn.Module:
    return CIFARResNet(BasicBlock, [9, 9, 9, 9], num_classes=num_classes, base_width=16)


def preact_resnet18_cifar(num_classes: int = 100) -> nn.Module:
    return CIFARPreActResNet([2, 2, 2, 2], num_classes=num_classes)


def seresnet18_cifar(num_classes: int = 100) -> nn.Module:
    return CIFARResNet(SEBasicBlock, [2, 2, 2, 2], num_classes=num_classes)


def mobilenetv2_cifar(num_classes: int = 100, width_mult: float = 0.5) -> nn.Module:
    return CIFARMobileNetV2(num_classes=num_classes, width_mult=width_mult)


def depthwise_cifar(num_classes: int = 100, width_mult: float = 0.75) -> nn.Module:
    return CIFARDepthwiseNet(num_classes=num_classes, width_mult=width_mult)


def shufflenetv2_cifar(num_classes: int = 100, width_mult: float = 0.5) -> nn.Module:
    return CIFARShuffleNetV2(num_classes=num_classes, width_mult=width_mult)


def convmixer_cifar(num_classes: int = 100, dim: int = 128, depth: int = 6) -> nn.Module:
    return CIFARConvMixer(num_classes=num_classes, dim=dim, depth=depth, patch_size=2)


def hopfield_resnet20_cifar(num_classes: int = 100, memory_steps: int = 3, beta: float = 1.0) -> nn.Module:
    backbone = CIFARResNet(BasicBlock, [3, 3, 3, 3], num_classes=num_classes, base_width=16)
    return HopfieldClassifier(
        backbone,
        backbone.fc.in_features,
        num_classes=num_classes,
        memory_steps=memory_steps,
        beta=beta,
    )


def ovr_resnet20_cifar(num_classes: int = 100, use_meta: bool = True) -> nn.Module:
    backbone = CIFARResNet(BasicBlock, [3, 3, 3, 3], num_classes=num_classes, base_width=16)
    return OneVsRestEnsemble(backbone, backbone.fc.in_features, num_classes=num_classes, use_meta=use_meta)


def hierarchical_resnet20_cifar(num_classes: int = 100) -> nn.Module:
    backbone = CIFARResNet(BasicBlock, [3, 3, 3, 3], num_classes=num_classes, base_width=16)
    return HierarchicalCIFAR100(backbone, backbone.fc.in_features)


def moe_resnet20_cifar(num_classes: int = 100, num_experts: int = 4) -> nn.Module:
    backbone = CIFARResNet(BasicBlock, [3, 3, 3, 3], num_classes=num_classes, base_width=16)
    return MixtureOfExpertsClassifier(backbone, backbone.fc.in_features, num_classes=num_classes, num_experts=num_experts)


@dataclass(frozen=True)
class ModelEntry:
    name: str
    ctor: Callable[..., nn.Module]
    desc: str


_MODEL_REGISTRY: Dict[str, ModelEntry] = {
    "resnet18": ModelEntry("resnet18", resnet18_cifar, "Baseline CIFAR-ResNet18."),
    "resnet20": ModelEntry("resnet20", resnet20_cifar, "Small CIFAR-ResNet20 (base width 16)."),
    "resnet32": ModelEntry("resnet32", resnet32_cifar, "Compact CIFAR-ResNet32 (base width 16)."),
    "resnet56": ModelEntry("resnet56", resnet56_cifar, "Deeper CIFAR-ResNet56 (base width 16)."),
    "preact18": ModelEntry("preact18", preact_resnet18_cifar, "Pre-activation ResNet18 for CIFAR."),
    "seresnet18": ModelEntry("seresnet18", seresnet18_cifar, "SE-ResNet18 for CIFAR."),
    "mobilenetv2_05": ModelEntry("mobilenetv2_05", lambda num_classes=100: mobilenetv2_cifar(num_classes, 0.5), "MobileNetV2 width 0.5."),
    "mobilenetv2_075": ModelEntry("mobilenetv2_075", lambda num_classes=100: mobilenetv2_cifar(num_classes, 0.75), "MobileNetV2 width 0.75."),
    "depthwise_075": ModelEntry("depthwise_075", lambda num_classes=100: depthwise_cifar(num_classes, 0.75), "Depthwise separable CNN width 0.75."),
    "depthwise_05": ModelEntry("depthwise_05", lambda num_classes=100: depthwise_cifar(num_classes, 0.5), "Depthwise separable CNN width 0.5."),
    "shufflenetv2_05": ModelEntry("shufflenetv2_05", lambda num_classes=100: shufflenetv2_cifar(num_classes, 0.5), "ShuffleNetV2 width 0.5."),
    "shufflenetv2_10": ModelEntry("shufflenetv2_10", lambda num_classes=100: shufflenetv2_cifar(num_classes, 1.0), "ShuffleNetV2 width 1.0."),
    "convmixer_tiny": ModelEntry("convmixer_tiny", lambda num_classes=100: convmixer_cifar(num_classes, dim=128, depth=6), "ConvMixer tiny (dim 128, depth 6)."),
    "convmixer_small": ModelEntry("convmixer_small", lambda num_classes=100: convmixer_cifar(num_classes, dim=192, depth=8), "ConvMixer small (dim 192, depth 8)."),
    "hopfield_resnet20": ModelEntry("hopfield_resnet20", hopfield_resnet20_cifar, "Hopfield-style memory layer on a ResNet20 backbone."),
    "ovr_resnet20": ModelEntry("ovr_resnet20", ovr_resnet20_cifar, "One-vs-rest ensemble with meta head (ResNet20 backbone)."),
    "hier_resnet20": ModelEntry("hier_resnet20", hierarchical_resnet20_cifar, "Hierarchical coarse->fine classifier (ResNet20 backbone)."),
    "moe_resnet20_e4": ModelEntry("moe_resnet20_e4", lambda num_classes=100: moe_resnet20_cifar(num_classes, 4), "Mixture-of-experts (4) with ResNet20 backbone."),
    "moe_resnet20_e8": ModelEntry("moe_resnet20_e8", lambda num_classes=100: moe_resnet20_cifar(num_classes, 8), "Mixture-of-experts (8) with ResNet20 backbone."),
}


def list_models() -> List[ModelEntry]:
    return list(_MODEL_REGISTRY.values())


def get_model(name: str, num_classes: int = 100) -> nn.Module:
    key = name.lower()
    if key not in _MODEL_REGISTRY:
        raise KeyError(f"Unknown model '{name}'. Available: {', '.join(_MODEL_REGISTRY.keys())}")
    return _MODEL_REGISTRY[key].ctor(num_classes=num_classes)
