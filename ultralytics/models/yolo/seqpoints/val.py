# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from types import SimpleNamespace
from typing import Any, Dict

import torch

from ultralytics.engine.validator import BaseValidator
from ultralytics.utils import LOGGER

from .dataset import compute_avg_l2_pixel_error


class SeqPointsValidator(BaseValidator):
    """Validator for ordered sequence-point regression."""

    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks=None) -> None:
        super().__init__(dataloader, save_dir, args, _callbacks)
        self.args.task = "seqpoints"
        self.metrics = SimpleNamespace(keys=["metrics/pixel_error", "fitness"])
        self.total_pixel_error = 0.0
        self.total_batches = 0

    def preprocess(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        batch["img"] = batch["img"].to(self.device, non_blocking=True).float()
        batch["points"] = batch["points"].to(self.device).float()
        batch["valid_mask"] = batch["valid_mask"].to(self.device).float()
        batch["orig_size"] = batch["orig_size"].to(self.device).float()
        return batch

    def init_metrics(self, model: torch.nn.Module) -> None:
        self.names = getattr(model, "names", {0: "seqpoints"})
        self.total_pixel_error = 0.0
        self.total_batches = 0

    def update_metrics(self, preds: torch.Tensor, batch: Dict[str, Any]) -> None:
        pixel_error = compute_avg_l2_pixel_error(preds, batch["points"], batch["valid_mask"], batch["orig_size"])
        self.total_pixel_error += float(pixel_error.item())
        self.total_batches += 1

    def get_stats(self) -> Dict[str, float]:
        pixel_error = self.total_pixel_error / max(1, self.total_batches)
        return {"metrics/pixel_error": pixel_error, "fitness": -pixel_error}

    def print_results(self) -> None:
        pixel_error = self.total_pixel_error / max(1, self.total_batches)
        LOGGER.info(f"{'SeqPoints':>22}{'pixel_error':>14}{pixel_error:>14.4f}")

    def get_desc(self) -> str:
        return ("%22s" + "%14s") % ("SeqPoints", "pixel_error")
