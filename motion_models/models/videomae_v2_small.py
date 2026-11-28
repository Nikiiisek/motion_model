from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import sys
import torch
from torch import nn


class VideoMAEV2Small(nn.Module):
    def __init__(
        self,
        source_dir: Path,
        checkpoint_path: Path,
        num_classes: int = 4,
        *,
        train_last_block: bool = False,
    ):
        super().__init__()

        source_file = source_dir / "models" / "modeling_finetune.py"
        if not source_file.is_file():
            raise FileNotFoundError(source_file)

        module_name = "videomaev2_upstream"
        upstream = sys.modules.get(module_name)
        if upstream is None:
            spec = spec_from_file_location(module_name, source_file)
            upstream = module_from_spec(spec)
            sys.modules[module_name] = upstream
            try:
                spec.loader.exec_module(upstream)
            except Exception:
                del sys.modules[module_name]
                raise

        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
        weights = checkpoint["module"]
        original_classes = weights["head.weight"].shape[0]

        self.model = upstream.vit_small_patch16_224(
            num_classes=original_classes,
            all_frames=16,
            tubelet_size=2,
        )
        self.model.load_state_dict(weights, strict=True)
        self.model.reset_classifier(num_classes)
        self.train_last_block = train_last_block

        self.model.requires_grad_(False)
        self.model.head.requires_grad_(True)

        if self.train_last_block:
            self.model.blocks[-1].requires_grad_(True)

        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        self.model.eval()
        self.model.head.train(mode)

        if self.train_last_block:
            self.model.blocks[-1].train(mode)

        return self

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        # Dataset: [B, T, C, H, W]. VideoMAE: [B, C, T, H, W].
        return self.model(clips.transpose(1, 2))