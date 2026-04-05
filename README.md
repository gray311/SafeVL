# SafeVL

SafeVL is a visual prompting-based driving safety reasoning framework. It leverages SAM2 and Grounding DINO to detect and track objects in driving video frames, then uses a vision-language model (Qwen2.5-VL) to perform safety-aware scene understanding and risk assessment.

## Pipeline Overview

1. **Visual Prompting (VPD)**: Use Grounding DINO for object detection and SAM2 for segmentation & tracking across video frames, generating annotated frames with object masks and IDs.
2. **Inference**: Feed the visually prompted frames into a fine-tuned Qwen2.5-VL model for driving scene reasoning, including scene understanding, object behavior prediction, and risk assessment.

## Installation

### 1. Environment Setup

```bash
conda create -n safevl python=3.10 -y
conda activate safevl
pip install -r requirements.txt
```

### 2. Install Grounded-SAM-2

```bash
git clone https://github.com/IDEA-Research/Grounded-SAM-2.git
cd Grounded-SAM-2
pip install -e .
cd ..
```

### 3. Install Detectron2

```bash
python -m pip install 'git+https://github.com/facebookresearch/detectron2.git'
```

### 4. Download SAM2 Checkpoint

Download `sam2_hiera_large.pt` from the [SAM2 repository](https://github.com/facebookresearch/sam2#download-checkpoints) and place it in your preferred directory (e.g., `./checkpoints/sam2_hiera_large.pt`).

## Usage

### Step 1: Prepare Data

Prepare a JSON file describing your video frames. Each entry should contain a list of sequential frame paths:

```json
[
    {
        "id": "test-00001",
        "image": [
            "/path/to/frame1.jpg",
            "/path/to/frame2.jpg",
            "/path/to/frame3.jpg",
            "/path/to/frame4.jpg"
        ],
        "source": "test",
        "label": "unsafe"
    }
]
```

### Step 2: Visual Prompting

Run the visual prompting pipeline to detect, segment, and track objects across frames:

```bash
python -m dataset.e2e_vpd \
    --data_file /path/to/your/data.json \
    --root_dir /path/to/your/images \
    --seg_ckpt /path/to/sam2_hiera_large.pt \
    --det_ckpt dino
```

- `--data_file`: Path to the JSON file describing video frames.
- `--root_dir`: Root directory containing the frame images.
- `--seg_ckpt`: Path to the SAM2 checkpoint (`sam2_hiera_large.pt`).
- `--det_ckpt`: Detection model to use (`dino` or `florence2`).

This will generate annotated frames with object masks and tracking IDs under each frame directory's `masked/` folder.

### Step 3: Inference

Run inference with the fine-tuned VL model:

```bash
python inference.py
```

The inference script loads a fine-tuned Qwen2.5-VL model (`Qwen2.5-VL_VPD-SFT`) and performs multi-step driving scene reasoning:
1. **Scene Understanding** - Describes overall scene context (lighting, road layout, traffic).
2. **Key Dynamic Objects** - Identifies and describes critical moving objects.
3. **Behavior Prediction** - Predicts short-term behavior of the ego vehicle and surrounding objects.
4. **Risk Assessment** - Analyzes potential trajectory conflicts and safety risks.

## Project Structure

```
SafeVL/
├── src/
│   ├── dataset/          # Data processing & visual prompting pipeline
│   │   └── e2e_vpd.py    # End-to-end visual prompting with detection + SAM2
│   ├── som_utils/        # Utilities for mask tracking & visualization
│   ├── sft/              # Supervised fine-tuning scripts
│   ├── rft/              # Reinforcement fine-tuning scripts (GRPO)
│   └── eval/             # Evaluation scripts
├── api/                  # API model configs & templates
├── blg/                  # BLG scenario generation tools
├── config/               # Model & training configurations
├── dataset/              # Dataset utilities (nuPlan, nuScenes, etc.)
├── inference.py          # VL model inference script
├── test.py               # Testing & evaluation script
└── requirements.txt      # Python dependencies
```

## Acknowledgements

This project builds upon the following works:
- [SAM2](https://github.com/facebookresearch/sam2) - Segment Anything Model 2
- [Grounded-SAM-2](https://github.com/IDEA-Research/Grounded-SAM-2) - Grounding DINO + SAM2
- [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) - Vision-Language Model
- [Detectron2](https://github.com/facebookresearch/detectron2) - Object Detection Framework
