"""
Vision encoder decoder

VİT : Vision Transformer
"""

# import libraries
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer # model, gorsel processer ve tokenizer
from PIL import Image
import requests # internetten gorsel indirmek icin
import torch # pytorch modelin calismasi icin

# model, processor ve tokenizer yukle
model = VisionEncoderDecoderModel.from_pretrained("nlpconnect/vit-gpt2-image-captioning") # encoder: vision transformer (vit) - decoder: gpt2

# ViT processor
processor = ViTImageProcessor.from_pretrained("nlpconnect/vit-gpt2-image-captioning") # gorseli normalize etmek, yeniden boyutlandirmak ve tensore cevirmek

# auto tokenizer
tokenizer = AutoTokenizer.from_pretrained("nlpconnect/vit-gpt2-image-captioning") # gpt2 decoder tarafindan olusturulan tokenlari metne cevirmek icin kullanilir

# gorsel url and request
img_url = "https://images.pexels.com/photos/2176593/pexels-photo-2176593.jpeg"
image = Image.open(requests.get(img_url, stream = True).raw).convert("RGB")

# gorseli modele uygun hale getir
pixel_values = processor(images = image, return_tensors = "pt").pixel_values

# modeli uygun cihaza gonder
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
pixel_values = pixel_values.to(device)

# modeli calistiralim
output_ids = model.generate(pixel_values, max_length = 32)

# sonuclari ekrana yazdir
caption = tokenizer.decode(output_ids[0], skip_special_tokens = True)
print("VİT-GPT2 aciklamasi : ",caption)
