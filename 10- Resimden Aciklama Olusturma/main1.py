"""
Problem tanimi: resim -> aciklama yapmak
BLIP Model (Bootstrapping Language-Image Pretraining): Otomatik alt yazi uretme (from hugging face)
- multi modal
- caption uretme
- input = image, output = text
- Mimari:
    - gorsel encoder: Vision transformer
    - dil decoder:  transformer tabanli dil modeli
    - cross attention: gorsel ve metin arasindaki bilgi alisverisini saglar

"""
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image # python image library
import requests
import torch

# model yukle
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base") # gorseli modele uygun girdi tensorlerine cevirir
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base") # gorsel girdisinden metin uretebilen BLIP modelinin captioning surumu

# test gorseli indir
img_url = "https://storage.googleapis.com/sfr-vision-language-research/BLIP/demo.jpg"
image = Image.open(requests.get(img_url, stream=True).raw).convert("RGB")

# gorseli tensore donustur
inputs = processor(image, return_tensors="pt") # gorseli normalize et ve pytorch tensorune cevir -> processor. "pt" = pytorch

# caption metin uretimi
with torch.no_grad(): # yalnızca inference(çıkarım: output uretmek) icin, training yapilmaz.
    output = model.generate(**inputs) # BLIP gorselden cikti uretme

# tokenlari insan okumasi icin duzenle
caption = processor.decode(output[0], skip_special_tokens = True)
print(f"Uretilen metin : {caption}")

