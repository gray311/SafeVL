"""Demo entry point for the SafeVL pipeline.

Usage:
    SAFEVL_SAM2_CKPT=/path/to/sam2_hiera_large.pt python inference.py path/to/clip.mp4

Or programmatically:

    from safevl import SafeVLPipeline
    pipe = SafeVLPipeline(sam2_ckpt="...sam2_hiera_large.pt")
    out = pipe.run(video="clip.mp4")
    print(out["label"], out["p_safe"])
    print(out["reasoning"])
"""

import argparse
import os

from safevl import SafeVLPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "input",
        help="Path to a video file (mp4/mov) OR a directory of frames",
    )
    parser.add_argument(
        "--sam2-ckpt",
        default=os.environ.get("SAFEVL_SAM2_CKPT"),
        help="SAM2 video predictor checkpoint (or set $SAFEVL_SAM2_CKPT)",
    )
    parser.add_argument(
        "--model-path",
        default=os.environ.get("SAFEVL_MODEL_PATH", "gray311/SafeVL"),
        help="SafeVL VLM checkpoint (HF repo or local path)",
    )
    parser.add_argument("--detector", default="dino", choices=["dino", "florence2"])
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument(
        "--work-dir",
        default=None,
        help="Keep masked frames here (default: auto-cleaned tempdir)",
    )
    args = parser.parse_args()

    if not args.sam2_ckpt:
        raise SystemExit("Pass --sam2-ckpt or set $SAFEVL_SAM2_CKPT")

    pipe = SafeVLPipeline(
        sam2_ckpt=args.sam2_ckpt,
        model_path=args.model_path,
        detector=args.detector,
        num_frames=args.num_frames,
    )

    kwargs = {"video": args.input} if os.path.isfile(args.input) else {"frames": args.input}
    result = pipe.run(work_dir=args.work_dir, **kwargs)

    print(f"\n=== verdict: {result['label']} "
          f"(p_safe={result['p_safe']:.3f}, p_unsafe={result['p_unsafe']:.3f}) ===\n")
    print(result["reasoning"])


if __name__ == "__main__":
    main()
