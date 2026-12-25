#!/usr/bin/env python3
"""
Single-document CLI verifier for Patram 1.5 Zero Silent Error Pipeline.
Allows judges or users to test ANY unseen receipt or Indian GST invoice image directly.

Usage:
  python predict.py --image examples/gst_portrait_0_clean.png
  python predict.py --image path/to/unseen_invoice.jpg --compare-baseline
"""

import argparse
import json
from PIL import Image

from src.patram_engine import load_patram_model, run_baseline_raw
from src.pipeline import run_guarded_pipeline_v2


def main():
    parser = argparse.ArgumentParser(description="Verify a single receipt/invoice with Patram 1.5 Zero Silent Error Pipeline")
    parser.add_argument("--image", required=True, help="Path to receipt or invoice image (PNG/JPG/WEBP)")
    parser.add_argument("--trust-threshold", type=float, default=0.78)
    parser.add_argument("--blur-abstain", type=float, default=3.0)
    parser.add_argument("--blur-recover", type=float, default=55.0)
    parser.add_argument("--math-tol", type=float, default=0.002)
    parser.add_argument("--compare-baseline", action="store_true", help="Also print raw unguarded Patram 1.5 output")
    args = parser.parse_args()

    img = Image.open(args.image).convert("RGB")
    model, processor = load_patram_model()

    guarded = run_guarded_pipeline_v2(
        img,
        model=model,
        processor=processor,
        trust_threshold=args.trust_threshold,
        blur_abstain=args.blur_abstain,
        blur_recover=args.blur_recover,
        math_rel_tol=args.math_tol,
    )

    output = {"image": args.image, "guarded_pipeline": guarded}
    if args.compare_baseline:
        output["raw_baseline"] = run_baseline_raw(model, processor, img)

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
