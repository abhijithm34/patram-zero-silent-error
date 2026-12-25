#!/usr/bin/env python3
"""
Single-document and batch CLI verifier for Patram 1.5 Zero Silent Error Pipeline (v3).

Examples:
  python predict.py --image examples/gst_portrait_0_clean.png
  python predict.py --image path/to/invoice.jpg --compare-baseline --compare-hardened-baseline
  python predict.py --batch-dir examples --output-jsonl results/batch_preds.jsonl
"""

import argparse
import json
import os
from typing import Any, Dict, List

from PIL import Image

from src.patram_engine import load_patram_model, run_baseline_hardened, run_baseline_raw
from src.pipeline import run_guarded_pipeline_v2
from src.preprocessing import normalize_orientation

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000


def _validate_and_load_image(path: str) -> Image.Image:
    """Validates extension, file size, decompression-bomb pixel cap, and applies EXIF transpose."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported image extension {ext!r} for {path}. Allowed: {sorted(ALLOWED_EXTENSIONS)}")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Image file not found: {path}")
    size = os.path.getsize(path)
    if size > MAX_FILE_BYTES:
        raise ValueError(f"Image {path} exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB safety limit ({size} bytes)")
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    with Image.open(path) as im:
        return normalize_orientation(im)


def _validate_args(args: argparse.Namespace) -> None:
    if bool(args.image) == bool(args.batch_dir):
        raise ValueError("Specify exactly one of --image or --batch-dir")
    if not (0.0 <= args.trust_threshold <= 1.0):
        raise ValueError(f"--trust-threshold must be in [0, 1], got {args.trust_threshold}")
    if args.blur_abstain < 0.0 or args.blur_recover <= args.blur_abstain:
        raise ValueError(
            f"Require 0 <= blur_abstain < blur_recover, got ({args.blur_abstain}, {args.blur_recover})"
        )
    if not (0.0 <= args.math_tol <= 0.1):
        raise ValueError(f"--math-tol must be in [0, 0.1], got {args.math_tol}")


def _process_single(path: str, model, processor, args: argparse.Namespace) -> Dict[str, Any]:
    img = _validate_and_load_image(path)
    guarded = run_guarded_pipeline_v2(
        img,
        model=model,
        processor=processor,
        trust_threshold=args.trust_threshold,
        blur_abstain=args.blur_abstain,
        blur_recover=args.blur_recover,
        math_rel_tol=args.math_tol,
        injection_action=args.injection_action,
        require_math_verification=args.require_math,
    )
    out: Dict[str, Any] = {"image": path, "guarded_pipeline": guarded}
    if args.compare_baseline:
        out["raw_baseline"] = run_baseline_raw(model, processor, img)
    if args.compare_hardened_baseline:
        out["hardened_baseline"] = run_baseline_hardened(model, processor, img)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify receipt/invoice images with Patram 1.5 Zero Silent Error Pipeline (v3)"
    )
    parser.add_argument("--image", help="Path to a single receipt/invoice image (PNG/JPG/WEBP/TIFF)")
    parser.add_argument("--batch-dir", help="Directory of images for batch verification")
    parser.add_argument("--output-json", help="Optional path to write single-image JSON output")
    parser.add_argument("--output-jsonl", help="Optional path to write batch JSONL output")
    parser.add_argument("--trust-threshold", type=float, default=0.78)
    parser.add_argument("--blur-abstain", type=float, default=3.0)
    parser.add_argument("--blur-recover", type=float, default=55.0)
    parser.add_argument("--math-tol", type=float, default=0.002)
    parser.add_argument("--injection-action", choices=["abstain", "send for review"], default="abstain")
    parser.add_argument("--require-math", action="store_true", help="Escalate when math check is skipped")
    parser.add_argument("--revision", default=None, help="Optional pinned Hugging Face commit SHA")
    parser.add_argument("--compare-baseline", action="store_true", help="Also print unhardened baseline")
    parser.add_argument(
        "--compare-hardened-baseline",
        action="store_true",
        help="Also print single-pass prompt-hardened baseline",
    )
    return parser


def main(argv: List[str] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(args)

    model, processor = load_patram_model(revision=args.revision)

    if args.image:
        output = _process_single(args.image, model, processor, args)
        rendered = json.dumps(output, indent=2)
        if args.output_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
            with open(args.output_json, "w", encoding="utf-8") as fh:
                fh.write(rendered + "\n")
        print(rendered)
        return 0

    if not os.path.isdir(args.batch_dir):
        raise NotADirectoryError(f"Batch directory not found: {args.batch_dir}")

    img_files = sorted(
        os.path.join(args.batch_dir, f)
        for f in os.listdir(args.batch_dir)
        if os.path.splitext(f)[1].lower() in ALLOWED_EXTENSIONS
    )
    results = [_process_single(p, model, processor, args) for p in img_files]
    if args.output_jsonl:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_jsonl)), exist_ok=True)
        with open(args.output_jsonl, "w", encoding="utf-8") as fh:
            for item in results:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    else:
        for item in results:
            print(json.dumps(item, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
