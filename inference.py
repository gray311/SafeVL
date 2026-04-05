from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch
from huggingface_hub import hf_hub_download
import json
import os
from PIL import Image

model_path = "dadsdasdsa/Qwen2.5-VL_VPD-SFT"
media_type = "image"

# We recommend enabling flash_attention_2 for better acceleration and memory saving, especially in multi-image and video scenarios.
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    # attn_implementation="flash_attention_2",
    # device_map="auto",
)
model.cuda()

# default processer
processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

with open("videos/demo.json", "r") as f:
    data = json.load(f)
    
# you can set your own prompt for testing
prompt = f"""You are a driving scene reasoning assistant.
based on the provided multi-frame input from the ego vehicle’s front camera and relevant traffic rules, complete the following reasoning steps:
1. scene understanding
briefly describe the overall scene, including lighting, road layout, traffic density, and static background context.
2. key dynamic objects
describe the past behavior and relative position of each crucial moving object [id] that may influence or be influenced by the ego vehicle.
3. behavior prediction
predict the short-term behavior of the ego vehicle and each identified object, based on their current position, motion, and context.
4. risk assessment & justification
analyze the future interactions between the ego vehicle and each object, assessing whether any of them pose a risk due to potential conflicts in trajectory, speed, or limited reaction time. conclude with a safety assessment."""


for line in data:
    image_list = line['image']

    frame_path = image_list[-1].split(".")[0] + "/masked"
    video_path = [os.path.join(frame_path, item.split("/")[-1]) for item in image_list]
    if "foggy" not in frame_path:
        continue
    print(video_path)

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": video_path,
                },
                {
                    "type": "text",
                    "text": prompt
                },
            ],
        },
    ]

    # Preparation for inference
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    print(text)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )


    inputs = inputs.to(model.device)
    generated_ids = model.generate(**inputs, max_new_tokens=2048)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    print(output_text[0])

    break


        



