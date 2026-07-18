"""
run_model.py — run one recognizer over every crop in ANPR_DATASET.csv.

Usage:  python benchmark_analysis/run_model.py --model parseq_tiny [--limit N]

Models:
  parseq_tiny, parseq_base           torch.hub baudm/parseq, greedy decode
  parseq_tiny_gcld, parseq_base_gcld grammar-constrained lattice decoding (gcd/)
  easyocr                            EasyOCR en, alphanumeric allowlist
  rapidocr                           RapidOCR (PP-OCRv4 ONNX = PaddleOCR models)
  trocr_small, trocr_base            microsoft/trocr-{small,base}-printed
  tesseract                          pytesseract --psm 7 (if binary available)

Every model sees the *same* raw crop (no model-specific preprocessing) so the
comparison is controlled. Post-hoc repair / ensemble variants are derived from
the saved raw outputs by compute_metrics.py.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from bench_lib import run_engine, BASE  # noqa: E402


def build_parseq(arch):
    import torch
    from PIL import Image
    from torchvision import transforms as T
    model = torch.hub.load("baudm/parseq", arch, pretrained=True, trust_repo=True)
    model = model.eval()
    tf = T.Compose([T.Resize((32, 128), T.InterpolationMode.BICUBIC),
                    T.ToTensor(), T.Normalize(0.5, 0.5)])

    @torch.no_grad()
    def read(path):
        img = Image.open(path).convert("RGB")
        x = tf(img).unsqueeze(0)
        logits = model(x)
        text, probs = model.tokenizer.decode(logits.softmax(-1))
        conf = float(probs[0].prod()) if len(probs[0]) else 0.0
        return text[0].upper(), conf
    return read


def build_parseq_gcld(arch):
    from PIL import Image
    from gcd.parseq_gcd import GCDParseq
    dec = GCDParseq(arch, ckpt=None, device="cpu", lambda_g=1.0, beam_width=8)

    def read(path):
        img = Image.open(path).convert("RGB")
        hyps = dec.read([img], constrained=True)
        if not hyps:
            return "", 0.0
        return hyps[0].text, hyps[0].score
    return read


def build_easyocr():
    import easyocr
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    ALLOW = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

    def read(path):
        res = reader.readtext(path, allowlist=ALLOW, detail=1, paragraph=False)
        if not res:
            return "", 0.0
        # sort top-to-bottom then left-to-right (two-line plates)
        def key(item):
            box = item[0]
            ys = sum(p[1] for p in box) / 4
            xs = min(p[0] for p in box)
            return (round(ys / 20), xs)
        res.sort(key=key)
        text = "".join(r[1] for r in res)
        conf = sum(r[2] for r in res) / len(res)
        return text, float(conf)
    return read


def build_rapidocr():
    from rapidocr_onnxruntime import RapidOCR
    engine = RapidOCR()

    def read(path):
        result, _ = engine(path)
        if not result:
            return "", 0.0
        rows = []
        for box, text, score in result:
            ys = sum(p[1] for p in box) / 4
            xs = min(p[0] for p in box)
            rows.append((round(ys / 20), xs, text, float(score)))
        rows.sort(key=lambda r: (r[0], r[1]))
        text = "".join(r[2] for r in rows)
        conf = sum(r[3] for r in rows) / len(rows)
        return text, conf
    return read


def build_trocr(size):
    import torch
    from PIL import Image
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    name = f"microsoft/trocr-{size}-printed"
    processor = TrOCRProcessor.from_pretrained(name)
    model = VisionEncoderDecoderModel.from_pretrained(name).eval()

    @torch.no_grad()
    def read(path):
        img = Image.open(path).convert("RGB")
        pixel = processor(img, return_tensors="pt").pixel_values
        out = model.generate(pixel, max_length=16, num_beams=1,
                             output_scores=True, return_dict_in_generate=True)
        text = processor.batch_decode(out.sequences, skip_special_tokens=True)[0]
        conf = 0.5
        if getattr(out, "sequences_scores", None) is not None:
            conf = float(torch.exp(out.sequences_scores).item())
        return text.strip().upper(), conf
    return read


def build_tesseract():
    import pytesseract
    from PIL import Image
    exe = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.exists(exe):
        pytesseract.pytesseract.tesseract_cmd = exe
    cfg = "--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

    def read(path):
        img = Image.open(path).convert("L")
        text = pytesseract.image_to_string(img, config=cfg)
        return text.strip().upper(), 0.5
    return read


BUILDERS = {
    "parseq_tiny": lambda: build_parseq("parseq_tiny"),
    "parseq_base": lambda: build_parseq("parseq"),
    "parseq_tiny_gcld": lambda: build_parseq_gcld("parseq_tiny"),
    "parseq_base_gcld": lambda: build_parseq_gcld("parseq"),
    "easyocr": build_easyocr,
    "rapidocr": build_rapidocr,
    "trocr_small": lambda: build_trocr("small"),
    "trocr_base": lambda: build_trocr("base"),
    "tesseract": build_tesseract,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(BUILDERS))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    os.chdir(BASE)
    print(f"Building {args.model} ...", flush=True)
    read_fn = BUILDERS[args.model]()
    print("Model ready, running ...", flush=True)
    run_engine(args.model, read_fn, limit=args.limit)


if __name__ == "__main__":
    main()
