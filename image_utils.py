import os

def save_image(image, path):
    os.makedirs(os.path.dirname(path),exist_ok=True)
    image.save(path)