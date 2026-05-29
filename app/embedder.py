import os
import torch
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

class Embedder:
    def __init__(self):
        model_name = "openai/clip-vit-base-patch32"
        # use clip model to generate embeddings for text and images in the same space
        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        # set model to eval directly as we dont need to train
        self.model.eval()
    

    def embed_text(self, chunks):
        text_chunks = [c for c in chunks if c["type"] == "text"]
        print(f"embedding {len(text_chunks)} text chunks...")
        
        embeddings = []
        for chunk in text_chunks:
            # CLIP text input has a 77 token limit, so we truncate
            inputs = self.processor(
                text=chunk["content"],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77
            )
            with torch.no_grad():
                text_out = self.model.text_model(**inputs)
                # pooler_output is the CLS/EOS token, then project to 512-dim CLIP space
                embedding = self.model.text_projection(text_out.pooler_output)
            embeddings.append(embedding[0].detach().numpy())

        return np.array(embeddings)


    def embed_images(self, chunks):
        image_chunks = [c for c in chunks if c["type"] == "image"]
        print(f"embedding {len(image_chunks)} images...")

        embeddings = []
        for chunk in image_chunks:
            image = Image.open(chunk["content"]).convert("RGB")
            inputs = self.processor(images=image, return_tensors="pt")

            with torch.no_grad():
                vision_out = self.model.vision_model(**inputs)
                # pooler_output is the CLS token, then project to 512-dim CLIP space
                embedding = self.model.visual_projection(vision_out.pooler_output)
            embeddings.append(embedding[0].detach().numpy())

        return np.array(embeddings)


    def embed_all(self, chunks):
        text_embeddings = self.embed_text(chunks)
        image_embeddings = self.embed_images(chunks)

        print(f"text embeddings shape: {text_embeddings.shape}")
        print(f"image embeddings shape: {image_embeddings.shape}")

        return text_embeddings, image_embeddings
