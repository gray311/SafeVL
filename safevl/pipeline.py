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


DEFAULT_PROMPT = (
    "You are a driving scene reasoning assistant.\n"
    "based on the provided multi-frame input from the ego vehicle's front camera "
    "and relevant traffic rules, complete the following reasoning steps:\n"
    "1. scene understanding\n"
    "briefly describe the overall scene, including lighting, road layout, traffic density, and static background context.\n"
    "2. key dynamic objects\n"
    "describe the past behavior and relative position of each crucial moving object [id] that may influence or be influenced by the ego vehicle.\n"
    "3. behavior prediction\n"
    "predict the short-term behavior of the ego vehicle and each identified object, based on their current position, motion, and context.\n"
    "4. risk assessment & justification\n"
    "analyze the future interactions between the ego vehicle and each object, assessing whether any of them pose a risk due to potential conflicts in trajectory, speed, or limited reaction time. conclude with a safety assessment."
)

VERDICT_SUFFIX = (
    "\n\nBased on the reasoning above, the final binary safety verdict for the "
    "ego vehicle (one word — either 'safe' or 'unsafe') is:"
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

        self._safe_token_ids, self._unsafe_token_ids = self._resolve_verdict_token_ids()

    def _resolve_verdict_token_ids(self) -> tuple[list[int], list[int]]:
        """Find candidate token ids for 'safe' / 'unsafe' under various spacings."""
        def encode(s: str) -> int:
            ids = self.tokenizer.encode(s, add_special_tokens=False)
            return ids[0] if ids else None

        safe_variants = [" safe", "safe", " Safe", "Safe"]
        unsafe_variants = [" unsafe", "unsafe", " Unsafe", "Unsafe"]
        safe_ids = [tid for tid in (encode(v) for v in safe_variants) if tid is not None]
        unsafe_ids = [tid for tid in (encode(v) for v in unsafe_variants) if tid is not None]
        if not safe_ids or not unsafe_ids:
            raise RuntimeError("Tokenizer did not yield ids for 'safe' / 'unsafe'")
        return safe_ids, unsafe_ids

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
            dict with keys ``label`` (``"safe"`` | ``"unsafe"``), ``p_safe``,
            ``p_unsafe``, ``reasoning`` (the raw VLM output), and
            ``masked_frames`` (paths to the SoM-annotated frames; valid only
            while ``work_dir`` exists).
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
            p_safe, p_unsafe = self._verdict_logprobs(masked_paths, prompt, reasoning)

            label = "safe" if p_safe >= p_unsafe else "unsafe"
            return {
                "label": label,
                "p_safe": float(p_safe),
                "p_unsafe": float(p_unsafe),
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
            return cands

        if not isinstance(frames, list) or not frames:
            raise ValueError("`frames` must be a non-empty list or a directory path")
        for p in frames:
            if not os.path.exists(p):
                raise FileNotFoundError(p)
        return list(frames)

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

    @torch.no_grad()
    def _verdict_logprobs(
        self, masked_paths: list[str], prompt: str, reasoning: str
    ) -> tuple[float, float]:
        """Re-prompt the model with the reasoning + a verdict-elicitation suffix
        and read next-token logits restricted to safe/unsafe token ids."""
        messages = self._build_messages(masked_paths, prompt)
        suffix = reasoning.rstrip() + VERDICT_SUFFIX
        inputs = self._prepare_inputs(messages, extra_text=suffix)
        outputs = self.model(**inputs)
        next_logits = outputs.logits[0, -1]

        safe_logit = torch.logsumexp(next_logits[self._safe_token_ids], dim=0)
        unsafe_logit = torch.logsumexp(next_logits[self._unsafe_token_ids], dim=0)
        probs = torch.softmax(torch.stack([safe_logit, unsafe_logit]), dim=0)
        return probs[0].item(), probs[1].item()


def _quick_label_from_text(text: str) -> Optional[str]:
    """Backup heuristic: scan generated text for an explicit safe/unsafe verdict."""
    m = re.search(r"\b(unsafe|safe)\b", text.lower())
    return m.group(1) if m else None
