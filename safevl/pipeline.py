"""End-to-end SafeVL pipeline: video → masked frames → reasoning + safety verdict."""

import os
import re
import sys
import shutil
import tempfile
from typing import Optional, Union

import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)

from qwen_vl_utils import process_vision_info

# Make src/dataset and src/som_utils importable regardless of CWD.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("src", os.path.join("src", "dataset")):
    _path = os.path.join(_REPO_ROOT, _sub)
    if _path not in sys.path:
        sys.path.insert(0, _path)

from src.dataset.e2e_vpd import apply_visual_prompting, build_model  # noqa: E402

from .video import extract_frames


# Canonical R-1c eval prompt — exact string used to produce the reported
# Nexar / DADA-2000 / DoTA balanced-accuracy numbers (`scripts/eval/eval_dota_safevl.py`
# et al., locally — kept verbatim including the double-numbering artifact).
DEFAULT_PROMPT = (
    "You are a driving scene reasoning assistant.\n"
    "Based on the provided multi-frame input from the ego vehicle’s front camera and relevant traffic rules, complete the following four reasoning steps. Write clearly and concisely.\n"
    "Provide your reasoning in the following steps:\n"
    "1. 1. Scene Understanding\n"
    "Briefly describe the overall scene, including lighting, road layout, traffic density, and static background context.\n"
    "2. 2. Key Dynamic Objects\n"
    "Describe the past behavior and relative position of each crucial moving object that may influence or be influenced by the ego vehicle.\n"
    "3. 3. Behavior Prediction\n"
    "Predict the short-term behavior of the ego vehicle and each identified object, based on their current position, motion, and context.\n"
    "4. 4. Risk Assessment & Justification\n"
    "Analyze the future interactions between the ego vehicle and each object, assessing whether any of them pose a risk due to potential conflicts in trajectory, speed, or limited reaction time. Conclude with a safety assessment."
)

class SafeVLPipeline:
    """Visual prompting + VLM reasoning + safety verdict in one call.

    Models are loaded once in ``__init__``; call ``run(video=...)`` or
    ``run(frames=[...])`` per clip. Intermediate frame masks live in a
    temp directory that is cleaned up automatically (set ``work_dir`` to
    keep them).

    Args:
        sam2_ckpt: Path to ``sam2_hiera_large.pt`` (SAM2 video predictor weights).
        model_path: HuggingFace repo or local path for the SafeVL VLM
            (default: ``gray311/SafeVL``).
        processor_path: HuggingFace repo or local path for the Qwen2.5-VL
            processor / tokenizer (default: ``Qwen/Qwen2.5-VL-7B-Instruct``).
        detector: ``"dino"`` or ``"florence2"`` for the open-vocabulary detector.
        device: PyTorch device (default: ``"cuda"`` if available else ``"cpu"``).
        num_frames: Number of frames to sample from a video input (default 8).
        max_new_tokens: Generation cap for the reasoning (default 2048).
    """

    def __init__(
        self,
        sam2_ckpt: str,
        model_path: str = "gray311/SafeVL",
        processor_path: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        detector: str = "dino",
        device: Optional[str] = None,
        num_frames: int = 8,
        max_new_tokens: int = 2048,
        sam2_cfg: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.num_frames = num_frames
        self.max_new_tokens = max_new_tokens

        (
            self.image_predictor,
            self.video_predictor,
            self.grounding_model,
            self.det_processor,
            _,
        ) = build_model(sam2_ckpt, grounding_model_name=detector, sam2_cfg=sam2_cfg)

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
        ).to(self.device)
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(processor_path)
        self.tokenizer = self.processor.tokenizer

    def run(
        self,
        video: Optional[str] = None,
        frames: Optional[Union[str, list[str]]] = None,
        prompt: str = DEFAULT_PROMPT,
        work_dir: Optional[str] = None,
    ) -> dict:
        """Run the full pipeline on one clip.

        Provide exactly one of ``video`` (path to mp4/mov), ``frames`` (list of
        image paths OR a directory of images).

        Returns:
            dict with keys ``label`` (``"safe"`` | ``"unsafe"``),
            ``reasoning`` (the raw VLM output), and ``masked_frames``
            (paths to the SoM-annotated frames; valid only while
            ``work_dir`` exists).
        """
        if (video is None) == (frames is None):
            raise ValueError("Pass exactly one of `video=` or `frames=`")

        owned_work_dir = work_dir is None
        work_dir = work_dir or tempfile.mkdtemp(prefix="safevl_")
        try:
            frame_paths = self._resolve_frames(video, frames, work_dir)
            masked_paths = apply_visual_prompting(
                image_list=frame_paths,
                work_dir=work_dir,
                image_predictor=self.image_predictor,
                video_predictor=self.video_predictor,
                grounding_model=self.grounding_model,
                processor=self.det_processor,
                device=self.device,
                prompt_type="mask",
            )

            reasoning = self._generate_reasoning(masked_paths, prompt)
            label = _parse_verdict(reasoning)

            return {
                "label": label,
                "reasoning": reasoning,
                "masked_frames": masked_paths if not owned_work_dir else [],
            }
        finally:
            if owned_work_dir:
                shutil.rmtree(work_dir, ignore_errors=True)

    def _resolve_frames(
        self,
        video: Optional[str],
        frames: Optional[Union[str, list[str]]],
        work_dir: str,
    ) -> list[str]:
        if video is not None:
            frame_dir = os.path.join(work_dir, "raw_frames")
            return extract_frames(video, self.num_frames, frame_dir)

        if isinstance(frames, str):
            if not os.path.isdir(frames):
                raise ValueError(f"`frames` must be a directory or list of paths: {frames}")
            cands = sorted(
                os.path.join(frames, f)
                for f in os.listdir(frames)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            )
            if not cands:
                raise ValueError(f"No images found in {frames}")
            frame_list = cands
        elif isinstance(frames, list) and frames:
            for p in frames:
                if not os.path.exists(p):
                    raise FileNotFoundError(p)
            frame_list = list(frames)
        else:
            raise ValueError("`frames` must be a non-empty list or a directory path")

        # Normalize filenames to NNNN.jpg under work_dir so downstream code that
        # parses the frame index as an int (apply_visual_prompting) always works.
        norm_dir = os.path.join(work_dir, "raw_frames")
        os.makedirs(norm_dir, exist_ok=True)
        out_paths = []
        for i, src in enumerate(frame_list, start=1):
            dst = os.path.join(norm_dir, f"{i:04d}.jpg")
            if src.lower().endswith(".jpg") or src.lower().endswith(".jpeg"):
                shutil.copyfile(src, dst)
            else:
                # convert png/bmp/etc. to jpg
                from PIL import Image as _Image
                _Image.open(src).convert("RGB").save(dst, "JPEG")
            out_paths.append(dst)
        return out_paths

    def _build_messages(self, masked_paths: list[str], prompt: str) -> list[dict]:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": masked_paths},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

    def _prepare_inputs(self, messages: list[dict], extra_text: str = ""):
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if extra_text:
            text = text + extra_text
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        return inputs.to(self.model.device)

    @torch.no_grad()
    def _generate_reasoning(self, masked_paths: list[str], prompt: str) -> str:
        messages = self._build_messages(masked_paths, prompt)
        inputs = self._prepare_inputs(messages)
        generated_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
        output_text = self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return output_text[0]

def _parse_verdict(text: str) -> str:
    """Pull the binary safe/unsafe verdict from the generated reasoning.

    This matches the exact ``parse_label`` used by the R-1c eval scripts
    (`scripts/eval/eval_dota_safevl.py` etc.): strip the ``<think>`` tags,
    take the last non-empty line, and take the last ``safe`` / ``unsafe``
    token in that line. Falls back to ``"unsafe"`` if no verdict word is
    found (matches the model's recall-leaning prior).
    """
    cleaned = re.sub(r"</?think>", "", text or "", flags=re.IGNORECASE).strip()
    lines = [l.strip() for l in cleaned.split("\n") if l.strip()]
    if lines:
        last_line = re.sub(r"[^a-z]", " ", lines[-1].lower())
        for tok in reversed(last_line.split()):
            if tok in ("safe", "unsafe"):
                return tok
    return "unsafe"
