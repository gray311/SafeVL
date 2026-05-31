"""SafeVL — visual-prompting driving safety pipeline.

Top-level API:

    from safevl import SafeVLPipeline

    pipe = SafeVLPipeline(sam2_ckpt="checkpoints/sam2_hiera_large.pt")
    result = pipe.run(video="clip.mp4")
    print(result["label"], result["p_safe"], result["p_unsafe"])
    print(result["reasoning"])
"""

from .pipeline import SafeVLPipeline

__all__ = ["SafeVLPipeline"]
