# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from copy import copy
from pathlib import Path
from typing import Any, Dict, Optional, Union

from torch.utils.data import DataLoader

from ultralytics.engine.trainer import BaseTrainer
from ultralytics.nn.tasks import SeqPointsModel
from ultralytics.utils import DEFAULT_CFG

from .dataset import SequencePointDataset, load_seqpoints_data, seqpoints_collate_fn
from .val import SeqPointsValidator


class SeqPointsTrainer(BaseTrainer):
    """Trainer for the first-class `seqpoints` task."""

    def __init__(self, cfg=DEFAULT_CFG, overrides: Optional[Dict[str, Any]] = None, _callbacks=None):
        if overrides is None:
            overrides = {}
        overrides["task"] = "seqpoints"
        super().__init__(cfg, overrides, _callbacks)

    def get_dataset(self) -> Dict[str, Any]:
        return load_seqpoints_data(self.args.data)

    def build_dataset(self, img_path, mode: str = "train", batch: Optional[int] = None):
        return SequencePointDataset(
            images_dir=img_path["images"],
            labels_dir=img_path["labels"],
            target_size=(self.args.imgsz, self.args.imgsz) if isinstance(self.args.imgsz, int) else tuple(self.args.imgsz),
            num_points=self.data["num_points"],
            augment=mode == "train",
        )

    def get_dataloader(self, dataset_path, batch_size: int = 16, rank: int = 0, mode: str = "train"):
        dataset = self.build_dataset(dataset_path, mode, batch_size)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=mode == "train",
            num_workers=self.args.workers,
            collate_fn=seqpoints_collate_fn,
        )

    def preprocess_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        batch["img"] = batch["img"].to(self.device, non_blocking=True).float()
        batch["points"] = batch["points"].to(self.device).float()
        batch["valid_mask"] = batch["valid_mask"].to(self.device).float()
        batch["orig_size"] = batch["orig_size"].to(self.device).float()
        return batch

    def get_model(
        self,
        cfg: Optional[Union[str, Path, Dict[str, Any]]] = None,
        weights: Optional[Union[str, Path]] = None,
        verbose: bool = True,
    ) -> SeqPointsModel:
        model = SeqPointsModel(
            cfg,
            nc=self.data["nc"],
            ch=self.data["channels"],
            data_seq_shape=self.data["seq_shape"],
            hidden_dim=self.data["hidden_dim"],
            verbose=verbose,
        )
        if weights:
            model.load(weights)
        return model

    def set_model_attributes(self):
        self.model.names = self.data["names"]
        self.model.args = self.args
        self.model.seq_shape = self.data["seq_shape"]

    def get_validator(self):
        self.loss_names = "coord_loss", "diff_loss", "curv_loss"
        return SeqPointsValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)

    def label_loss_items(self, loss_items=None, prefix: str = "train"):
        keys = [f"{prefix}/{name}" for name in self.loss_names]
        if loss_items is not None:
            loss_items = [round(float(item), 5) for item in loss_items]
            return dict(zip(keys, loss_items))
        return keys

    def progress_string(self):
        return ("\n" + "%11s" * (4 + len(self.loss_names))) % (
            "Epoch",
            "GPU_mem",
            *self.loss_names,
            "Instances",
            "Size",
        )
