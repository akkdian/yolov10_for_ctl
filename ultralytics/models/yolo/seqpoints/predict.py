# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import torch

from ultralytics.engine.predictor import BasePredictor
from ultralytics.engine.results import Results
from ultralytics.utils import ops


class SeqPointsPredictor(BasePredictor):
    """Predictor for normalized ordered sequence points."""

    def postprocess(self, preds, img, orig_imgs, **kwargs):
        if not isinstance(orig_imgs, list):
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)

        results = []
        for pred, orig_img, img_path in zip(preds, orig_imgs, self.batch[0]):
            h, w = orig_img.shape[:2]
            keypoints = pred.detach().clone()
            keypoints[:, 0] *= w
            keypoints[:, 1] *= h
            results.append(
                Results(
                    orig_img,
                    path=img_path,
                    names=self.model.names,
                    keypoints=keypoints.unsqueeze(0).to(torch.float32),
                )
            )
        return results
