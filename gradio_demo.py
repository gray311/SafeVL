"""Gradio web demo for the SafeVL pipeline.

Launch:
    python gradio_demo.py --sam2-ckpt /path/to/sam2.1_hiera_large.pt

The pipeline is loaded once at startup; each request reuses the same in-memory
models, so per-clip latency is ~20 s on an L40S.
"""

import argparse
import os
import re
import shutil
import tempfile
from typing import Optional

import gradio as gr

from safevl import SafeVLPipeline


_PIPE: Optional[SafeVLPipeline] = None


def _strip_think(text: str) -> tuple[str, str]:
    """Split SafeVL output into (reasoning_inside_think, final_verdict_text)."""
    m = re.search(r"<think>(.*?)</think>(.*)", text, flags=re.S)
    if not m:
        return text.strip(), ""
    return m.group(1).strip(), m.group(2).strip()


def _gather_frame_paths(image_files) -> list[str]:
    """gradio File component returns either a list of paths or a list of objects
    with a ``.name`` attribute. We accept both."""
    if not image_files:
        return []
    out = []
    for f in image_files:
        p = f if isinstance(f, str) else getattr(f, "name", None) or str(f)
        if p:
            out.append(p)
    return sorted(out)


def predict_images(image_files):
    paths = _gather_frame_paths(image_files)
    print(f"[gradio] received {len(paths)} frame(s):", flush=True)
    for p in paths[:12]:
        print(f"  {p}", flush=True)
    if len(paths) < 2:
        raise gr.Error(
            f"Need ≥ 2 frames in temporal order (got {len(paths)}). "
            "8 frames are recommended — filenames are sorted alphabetically."
        )
    work_dir = tempfile.mkdtemp(prefix="safevl_gradio_")
    try:
        out = _PIPE.run(frames=paths, work_dir=work_dir)
    except Exception as e:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise gr.Error(f"Pipeline failed: {e}")
    return _format_outputs(out, work_dir)


def predict_video(video_path):
    if not video_path:
        raise gr.Error("Please upload a video first.")
    work_dir = tempfile.mkdtemp(prefix="safevl_gradio_")
    try:
        out = _PIPE.run(video=video_path, work_dir=work_dir)
    except Exception as e:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise gr.Error(f"Pipeline failed: {e}")
    return _format_outputs(out, work_dir)


def predict_images(image_files):
    paths = _gather_frame_paths(image_files)
    if len(paths) < 2:
        raise gr.Error(
            "Please upload at least 2 frames (8 frames recommended) "
            "in temporal order — filenames are sorted alphabetically."
        )
    work_dir = tempfile.mkdtemp(prefix="safevl_gradio_")
    try:
        out = _PIPE.run(frames=paths, work_dir=work_dir)
    except Exception as e:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise gr.Error(f"Pipeline failed: {e}")
    return _format_outputs(out, work_dir)


def _format_outputs(out: dict, work_dir: str):
    reasoning, verdict_text = _strip_think(out["reasoning"])
    label = out["label"]
    color = "#dc2626" if label == "unsafe" else "#16a34a"
    label_html = (
        f"<div style='font-size:1.8em;font-weight:700;color:{color};"
        f"padding:0.5em 0;'>{label.upper()}</div>"
    )
    gallery = [(p, os.path.basename(p)) for p in out["masked_frames"] if os.path.exists(p)]
    return label_html, reasoning, verdict_text, gallery


def build_ui():
    with gr.Blocks(title="SafeVL Demo") as demo:
        gr.Markdown(
            """
            # SafeVL — Driving Safety Reasoning Demo

            Upload a **dashcam video** *or* a sequence of **frames** from a single clip.
            The pipeline will:

            1. Detect & track traffic objects (Grounding-DINO + SAM2)
            2. Run a 4-step chain-of-thought reasoning (Qwen2.5-VL-7B fine-tune)
            3. Return a calibrated `safe` / `unsafe` verdict with probability

            Latency ≈ 20 s/clip on an L40S after warm-up.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                with gr.Tabs():
                    with gr.Tab("Video"):
                        video_in = gr.Video(
                            label="Dashcam clip (mp4/mov)",
                            sources=["upload"],
                        )
                        video_btn = gr.Button("Analyze video", variant="primary")
                    with gr.Tab("Frames"):
                        image_in = gr.File(
                            label="Upload 2–8 frames (sorted alphabetically by filename)",
                            file_count="multiple",
                            file_types=["image"],
                            type="filepath",
                        )
                        image_btn = gr.Button("Analyze frames", variant="primary")

            with gr.Column(scale=1):
                label_out = gr.HTML(label="Verdict")

        with gr.Row():
            with gr.Column():
                reasoning_out = gr.Textbox(
                    label="4-step reasoning",
                    lines=14,
                )
                verdict_text_out = gr.Textbox(
                    label="Raw verdict token (post-reasoning)",
                    lines=1,
                )
            with gr.Column():
                gallery_out = gr.Gallery(
                    label="Annotated frames (Grounding-DINO + SAM2)",
                    columns=4,
                    height=420,
                )

        out_components = [
            label_out,
            reasoning_out,
            verdict_text_out,
            gallery_out,
        ]
        video_btn.click(predict_video, inputs=[video_in], outputs=out_components)
        image_btn.click(predict_images, inputs=[image_in], outputs=out_components)

        gr.Markdown(
            """
            ---
            **Tips.** `num_frames=8` is what the model was fine-tuned on — pass 8 frames
            in temporal order for best results.  The model is recall-leaning
            (over-flags unsafe in adverse weather / night); see the paper for
            cross-domain numbers.
            """
        )
    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sam2-ckpt",
        default=os.environ.get("SAFEVL_SAM2_CKPT"),
        help="SAM2 video predictor checkpoint (.pt). Or set $SAFEVL_SAM2_CKPT.",
    )
    parser.add_argument(
        "--model-path",
        default=os.environ.get("SAFEVL_MODEL_PATH", "gray311/SafeVL"),
    )
    parser.add_argument("--detector", default="dino", choices=["dino", "florence2"])
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--share", action="store_true", help="Create a public gradio link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    if not args.sam2_ckpt:
        raise SystemExit("Pass --sam2-ckpt or set $SAFEVL_SAM2_CKPT")

    global _PIPE
    print("[gradio] loading SafeVL pipeline (this takes ~30s)...", flush=True)
    _PIPE = SafeVLPipeline(
        sam2_ckpt=args.sam2_ckpt,
        model_path=args.model_path,
        detector=args.detector,
        num_frames=args.num_frames,
    )
    print(f"[gradio] ready on device={_PIPE.device}", flush=True)

    demo = build_ui()
    demo.queue().launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
