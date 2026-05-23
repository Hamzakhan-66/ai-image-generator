from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline
import torch

Model_Id = "SG161222/Realistic_Vision_V5.1_noVAE"

device = "cuda" if torch.cuda.is_available() else "cpu"

def load_text2image_model():
    pipe = StableDiffusionPipeline.from_pretrained(Model_Id, torch_dtype = torch.float16 if device == "cuda" else torch.float32)
    pipe = pipe.to(device)
    return pipe
