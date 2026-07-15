"""
paddle_lattice.py — Per-timestep CTC posteriors from the PP-OCRv5 rec model.

The PaddleOCR pipeline API only returns decoded strings and scalar scores,
which is exactly the information bottleneck GCLD removes. Here the underlying
inference model (en_PP-OCRv5_mobile_rec) is driven directly with paddle
inference, giving the full [T, C] posterior grid ("the lattice") that the
grammar-constrained CTC beam search consumes.

The 437+ engine classes are projected onto the plate alphabet (A-Z, 0-9):
upper/lowercase probabilities are summed per letter (plates are uppercase;
case is glyph noise), the CTC blank is kept, everything else (punctuation,
CJK, space) is dropped and the distribution renormalised.

Output convention matches gcd/ctc_decoder.py: charset[0] = blank.
"""
import os
from typing import List, Tuple

import cv2
import numpy as np
import yaml

MODEL_DIR = os.path.expanduser("~/.paddlex/official_models/en_PP-OCRv5_mobile_rec")
GCD_CHARSET = ["-"] + list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")  # 0 = blank


class PaddleRecLattice:
    def __init__(self, model_dir: str = MODEL_DIR, img_shape=(3, 48, 320)):
        from paddle.inference import Config, create_predictor
        model_file = os.path.join(model_dir, "inference.json")
        if not os.path.exists(model_file):
            model_file = os.path.join(model_dir, "inference.pdmodel")
        cfg = Config(model_file, os.path.join(model_dir, "inference.pdiparams"))
        cfg.disable_gpu()
        cfg.disable_glog_info()
        self.predictor = create_predictor(cfg)
        self.input_name = self.predictor.get_input_names()[0]
        self.output_name = self.predictor.get_output_names()[0]
        self.c, self.h, self.w = img_shape

        y = yaml.safe_load(open(os.path.join(model_dir, "inference.yml")))
        chars = [str(c) for c in y["PostProcess"]["character_dict"]]
        # CTCLabelDecode: blank prepended at 0; a space class may be appended —
        # resolved lazily from the first output's class dimension.
        self.engine_chars = chars
        self._proj = None  # built on first call once C is known

    # ------------------------------------------------------------------
    def _build_projection(self, num_classes: int) -> np.ndarray:
        """[num_engine_classes -> len(GCD_CHARSET)] column-index map matrix."""
        proj = np.zeros((num_classes, len(GCD_CHARSET)), dtype=np.float32)
        proj[0, 0] = 1.0  # blank -> blank
        for ei, ch in enumerate(self.engine_chars, start=1):
            if ei >= num_classes:
                break
            up = ch.upper()
            if up in GCD_CHARSET:
                proj[ei, GCD_CHARSET.index(up)] = 1.0
        return proj

    def _preprocess(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        ratio = w / float(h)
        rw = min(self.w, max(8, int(np.ceil(self.h * ratio))))
        img = cv2.resize(bgr, (rw, self.h)).astype(np.float32)
        img = (img / 255.0 - 0.5) / 0.5
        img = img.transpose(2, 0, 1)
        padded = np.zeros((self.c, self.h, self.w), dtype=np.float32)
        padded[:, :, :rw] = img
        return padded[None]

    # ------------------------------------------------------------------
    def posteriors(self, bgr: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        """Returns ([T, C'] log-posteriors over GCD_CHARSET, GCD_CHARSET)."""
        x = self._preprocess(bgr)
        inp = self.predictor.get_input_handle(self.input_name)
        inp.reshape(x.shape)
        inp.copy_from_cpu(x)
        self.predictor.run()
        out = self.predictor.get_output_handle(self.output_name).copy_to_cpu()
        probs = out[0]  # [T, C]
        if probs.min() < 0 or probs.max() > 1.0 + 1e-3:
            probs = np.exp(probs - probs.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
        if self._proj is None or self._proj.shape[0] != probs.shape[1]:
            self._proj = self._build_projection(probs.shape[1])
        merged = probs @ self._proj                    # [T, C']
        merged = np.clip(merged, 1e-12, None)
        merged /= merged.sum(axis=1, keepdims=True)    # renormalise over plate alphabet
        return np.log(merged), GCD_CHARSET

    def greedy(self, bgr: np.ndarray) -> str:
        lp, cs = self.posteriors(bgr)
        best = lp.argmax(axis=1)
        out, prev = [], -1
        for i in best:
            if i != prev and i != 0:
                out.append(cs[i])
            prev = i
        return "".join(out)
