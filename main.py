from diffusers import StableDiffusionPipeline
import torch
import os

# -------------------------
# DEVICE
# -------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

dtype = torch.float16 if device == "cuda" else torch.float32

# -------------------------
# MODEL
# -------------------------

model_id = "SG161222/Realistic_Vision_V5.1_noVAE"

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=dtype,
    safety_checker=None
)

pipe = pipe.to(device)

# -------------------------
# MEMORY OPTIMIZATION
# -------------------------

pipe.enable_attention_slicing()

# -------------------------
# PROMPT
# -------------------------

prompt = input("Enter your prompt: ")

negative_prompt = """
low quality,
worst quality,
blurry,
bad anatomy,
extra fingers,
deformed face,
ugly,
cropped
"""

# -------------------------
# GENERATE
# -------------------------

image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    guidance_scale=8,
    num_inference_steps=35,
    height=768,
    width=768
).images[0]

# -------------------------
# SAVE
# -------------------------

import os
from datetime import datetime

os.makedirs("outputs", exist_ok=True)

filename = datetime.now().strftime("%Y%m%d_%H%M%S.png")

image.save(f"outputs/{filename}")

print(f"✅ Image saved as outputs/{filename}")