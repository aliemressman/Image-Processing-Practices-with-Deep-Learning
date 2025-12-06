"""
problem tanimi: stil transferi
  - content (icerik) fotografi
  - style (stil) fotografi
  - amac: content görüntüsünü style görüntüsünün boyama/stil dokusuyla yeniden oluşturmak
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torchvision.models import VGG19_Weights
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================================================================
# 1) GÖRSELİ YÜKLE + ÖN İŞLEME
# =====================================================================
def load_image(image_path, max_size=400, shape=None):
    """
    - Görseli okur (content veya style)
    - Maksimum boyut sınırı uygular (performance için)
    - Normalizasyon ve tensöre dönüştürme yapılır
    - Çıktı: (1, 3, H, W) tensörü
    """

    image = Image.open(image_path).convert("RGB")  # resmi oku ve RGB formata getir

    # boyut belirleme
    if shape is not None:
        size = shape  # stil görüntüsünü content ile aynı H*W yapıyoruz
    else:
        size = max(image.size)
        if size > max_size:  # çok büyükse küçült
            size = max_size

    # PyTorch'un VGG19 için beklediği normalize değerlerle preprocess
    in_transform = transforms.Compose([
        transforms.Resize(size if isinstance(size, tuple) else (size, size)),  # yeniden boyutlandır
        transforms.ToTensor(),  # 0-1 aralığına çevir
        transforms.Normalize(   # ImageNet mean/std
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    image = in_transform(image)[:3, :, :].unsqueeze(0)  # (3,H,W) -> (1,3,H,W)
    return image.to(device)


# =====================================================================
# 2) TENSOR → GÖRÜNTÜYE GERİ DÖNÜŞTÜRME (DISPLAY)
# =====================================================================
def im_convert(tensor):
    """
    - Modelden çıkan tensörü tekrar 0–1 aralığına ve (H,W,3) formatına getirir
    - Görselleştirme için gereklidir
    """

    image = tensor.clone().detach().cpu().squeeze(0)

    # ters normalizasyon
    image = image * torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
    image = image + torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)

    image = image.clamp(0, 1)  # değerleri sınırlama
    return image.permute(1, 2, 0).numpy()  # (3,H,W) -> (H,W,3)


# =====================================================================
# 3) GRAM MATRİSİ (STİL BENZERLİĞİ)
# =====================================================================
def gram_matrix(tensor):
    """
    Stil kaybını hesaplamak için kullanılan Gram matrisi:
       (C,H,W) -> (C, H*W) = A
       Gram = A * A.T
    Bu, kanallar arasındaki korelasyonu ölçer → stil bilgisi
    """

    _, c, h, w = tensor.size()
    tensor = tensor.view(c, h * w)
    return torch.mm(tensor, tensor.t())


# =====================================================================
# 4) VGG19 Özellik Çıkarıcı (CONTENT + STYLE Katmanları)
# =====================================================================
class VGGFeatures(nn.Module):
    """
    - ImageNet ile eğitilmiş VGG19 modelinin ilk 29 katmanını kullanıyoruz.
    - Bu katmanlar hem content hem de style bilgisini taşır.
    - Modelin parametrelerini donduruyoruz → eğitim yapılmaz.
    """

    def __init__(self):
        super(VGGFeatures, self).__init__()

        # VGG19'un ilk feature katmanları (conv5_1'e kadar)
        self.vgg = models.vgg19(weights=VGG19_Weights.DEFAULT).features[:29].to(device).eval()

        # parametreleri dondur
        for param in self.vgg.parameters():
            param.requires_grad = False

        # hangi index hangi katmanın çıktısı?
        self.layers = {
            0:  "conv1_1",
            5:  "conv2_1",
            10: "conv3_1",
            19: "conv4_1",
            21: "conv4_2",   # CONTENT LOSS için kullanılacak katman
            28: "conv5_1"
        }

    def forward(self, x):
        """
        Modelden geçerken ilgili katmanların çıktısını saklar
        """

        features = {}
        for idx, layer in enumerate(self.vgg):
            x = layer(x)
            if idx in self.layers:  # ilgilenilen katmansa
                features[self.layers[idx]] = x
        return features


# =====================================================================
# 5) STİL TRANSFERİ ANA DÖNGÜSÜ
# =====================================================================
def run_style_transfer(content_img,
                       style_img,
                       steps=2000,
                       style_weight=1e7,
                       content_weight=1):

    # optimize edilecek olan şey model değil, hedef görüntü!
    target = content_img.clone().requires_grad_(True).to(device)

    optimizer = optim.Adam([target], lr=0.003)
    model = VGGFeatures()  # sabit feature extractör

    for step in tqdm(range(steps)):

        # model üzerinden feature çıkar
        target_features = model(target)
        content_features = model(content_img)
        style_features = model(style_img)

        # ----------------------------
        # CONTENT LOSS
        # ----------------------------
        content_loss = torch.mean((target_features["conv4_2"] -
                                   content_features["conv4_2"]) ** 2)

        # ----------------------------
        # STYLE LOSS (GRAM MATRİSİ)
        # ----------------------------
        style_loss = 0

        # birden fazla katmanın stil bilgisini topluyoruz
        for layer in ["conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1"]:
            target_f = target_features[layer]
            style_f = style_features[layer]

            # gram matrisi
            target_gram = gram_matrix(target_f)
            style_gram = gram_matrix(style_f)

            layer_loss = torch.mean((target_gram - style_gram) ** 2)
            style_loss += layer_loss

        # ----------------------------
        # TOPLAM KAYIP
        # ----------------------------
        total_loss = content_weight * content_loss + style_weight * style_loss

        optimizer.zero_grad()
        total_loss.backward()        # hedef görüntünün piksel değerlerini güncelle
        optimizer.step()

        if step % 500 == 0:
            print(f"Step {step}, Total Loss: {total_loss.item():.2f}")

    return target


# =====================================================================
# 6) UYGULAMA
# =====================================================================

# content görüntüsü
content = load_image("content.jpg")

# style görüntüsünü content ile aynı boyuta getir
h, w = content.shape[-2:]
style = load_image("style.png", shape=(h, w))

# stil transferini başlat
output = run_style_transfer(content, style)

# sonuç görseli
plt.figure(figsize=(10, 5))
plt.imshow(im_convert(output))
plt.axis("off")
plt.title("Stil Transfer Sonucu")
plt.show()
