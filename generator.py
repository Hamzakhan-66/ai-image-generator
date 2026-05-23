from sd_model import load_text2image_model
from PIL import Image

text_pipe = load_text2image_model()

NEGATIVE_PROMPT = """
low quality,
worst quality,
blurry,
pixelated,
jpeg artifacts,
deformed face,
bad anatomy,
extra fingers,
mutated hands,
ugly,
cropped,
duplicate
"""


def generate_from_text(prompt: str):

    image = text_pipe(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,

        # 🔥 QUALITY SETTINGS
        guidance_scale=8.5,
        num_inference_steps=50,
        height=768,
        width=768

    ).images[0]

    return image
