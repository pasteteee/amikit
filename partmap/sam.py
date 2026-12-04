"""Prompted masks with SAM 2.1 (hiera-tiny, ONNX, CPU): a box and a few points in, a clean part mask out.

The model (~155 MB) downloads once from Hugging Face (onnx-community/sam2.1-hiera-tiny-ONNX) into
$AMIKIT_MODELS or ~/.cache/amikit/sam2.1-hiera-tiny. Needs onnxruntime.
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

REPO = "https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/main/onnx/"
FILES = ("vision_encoder.onnx", "vision_encoder.onnx_data",
         "prompt_encoder_mask_decoder.onnx", "prompt_encoder_mask_decoder.onnx_data")
SIZE = 1024
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def model_dir() -> Path:
    d = Path(os.environ.get("AMIKIT_MODELS", Path.home() / ".cache" / "amikit")) / "sam2.1-hiera-tiny"
    d.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        if not (d / f).exists():
            tmp = d / (f + ".part")
            urllib.request.urlretrieve(REPO + f, tmp)
            tmp.rename(d / f)
    return d


class Sam:
    """One image at a time: set_image() runs the encoder once, mask() runs the light decoder per prompt."""

    def __init__(self):
        import onnxruntime as ort
        d = model_dir()
        self.enc = ort.InferenceSession(str(d / "vision_encoder.onnx"), providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(str(d / "prompt_encoder_mask_decoder.onnx"), providers=["CPUExecutionProvider"])
        self.emb = None

    def set_image(self, rgb: np.ndarray) -> None:
        h, w = rgb.shape[:2]
        self.h, self.w = h, w
        self.scale = SIZE / max(h, w)
        nh, nw = round(h * self.scale), round(w * self.scale)
        im = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR), np.float32) / 255.0
        x = np.zeros((SIZE, SIZE, 3), np.float32)
        x[:nh, :nw] = (im - MEAN) / STD
        self.nh, self.nw = nh, nw
        self.emb = self.enc.run(None, {"pixel_values": x.transpose(2, 0, 1)[None]})

    def mask(self, box=None, pos=(), neg=()) -> tuple[np.ndarray, float]:
        """Best of SAM's three candidate masks for the prompt, at image size; with its predicted IoU."""
        pts = [*pos, *neg]
        labels = [1] * len(pos) + [0] * len(neg)
        if not pts:  # the decoder wants at least one point: a padding point (label -1) is ignored
            pts, labels = [[0.0, 0.0]], [-1]
        s = self.scale
        feeds = {
            "image_embeddings.0": self.emb[0], "image_embeddings.1": self.emb[1], "image_embeddings.2": self.emb[2],
            "input_points": (np.array(pts, np.float32) * s).reshape(1, 1, -1, 2),
            "input_labels": np.array(labels, np.int64).reshape(1, 1, -1),
            "input_boxes": (np.array(box if box is not None else [0, 0, self.w, self.h], np.float32) * s).reshape(1, 1, 4),
        }
        iou, masks, _ = self.dec.run(None, feeds)
        best, best_score, best_iou = None, -1.0, 0.0
        for k in range(masks.shape[2]):
            low = masks[0, 0, k]  # logits at SIZE/4
            up = np.asarray(Image.fromarray(low.astype(np.float32), "F").resize((SIZE, SIZE), Image.BILINEAR))
            up = up[: self.nh, : self.nw]
            m = np.asarray(Image.fromarray(up, "F").resize((self.w, self.h), Image.BILINEAR)) > 0
            # SAM's own quality guess, times how well the mask fills the labeller's box (a part fills its box)
            score = float(iou[0, 0, k]) * (_box_agreement(m, box) if box is not None else 1.0)
            if score > best_score:
                best, best_score, best_iou = m, score, float(iou[0, 0, k])
        return best, best_iou


def _box_agreement(m: np.ndarray, box) -> float:
    """IoU of the mask's bounding box with the prompt box."""
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return 0.0
    a = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    b = box
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0
