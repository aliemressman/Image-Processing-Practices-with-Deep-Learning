"""
MNIST veri seti:
      rakamlama: 0-9 arasındaki el yazısı rakamları toplamda 10 sınıf var.
      28x28 piksel boyutunda griscale (siyah beyaz) görüntülerden oluşur.
      60000 eğitim örneği ve 10000 test verisi içerir.
      amacımız: Ann ile bu resimleri tanımlamak ve sınıflandırmaktır.

Image processing:
        Histogram eşitleme: Görüntünün kontrastını artırmak (iyileştirmek) 
        Gaussian Blur : Görüntüdeki gürültüyü azaltmak
        Canny Edge Detection: Görüntüdeki kenarların tespiti.

ANN (Artificial Neural Network) ile MNIST veri setinin sınıflandırılma        

libraries:
    tensorflow: keras ile ANN modeli oluşturmak ve eğitmek
    matplotlib: görselleştirme
    cv2: opencv image processing
"""


# import libraries
import cv2
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist # MNIST veri seti
from tensorflow.keras.models import Sequential # ANN modeli 
from tensorflow.keras.layers import Dense, Dropout # ANN katmanları
from tensorflow.keras.optimizers import Adam # Optimizasyon algoritması

# load MNIST dataset
(X_train,y_train),(X_test,y_test) = mnist.load_data()
print(f"X_train shape: {X_train.shape}")
print(f"y_train shape: {y_train.shape}")

"""
X_train shape: (60000, 28, 28)  -> 60000 adet 28x28 boyutunda görüntü var.
y_train shape: (60000,) -> 60000 adet etiket var (0-9 arasında rakamlar). Virgül sonrası tek boyutlu dizi.

"""

# image preprocessing
img = X_train[0] # ilk görüntüyü alalım

stages = {"original": img}

# histogram eşitleme
eq = cv2.equalizeHist(img)
stages["Histogram Eşitleme"] = eq

# Gaussian Blur : gürültü azaltma
blur = cv2.GaussianBlur(eq, (5,5),0)
stages["Gaussian Blur"] = blur

# Canny ile kenar tespiti
edges = cv2.Canny(blur,50,150) # kenar tespiti
stages["canny kenarlari"] = edges

# görselleştirme
fig, axes = plt.subplots(2,2, figsize = (6,6)) # 2 satır 2 sütun şeklinde 4 tane alt grafik oluştur
axes = axes.flat
for axes, (title, image) in zip(axes, stages.items()):
    axes.imshow(image, cmap = "gray")
    axes.set_title(title)
    axes.axis("off")

plt.suptitle("MNIST Görüntü İşleme Adımları")
plt.tight_layout()
plt.show()

# preprocessing fonksiyonu
def preprocess_images(images):
    """
    - Histogram eşitleme
    - Gaussian Blur
    - Canny ile edge detection
    - Flattening : 28x28  boyutundaki görüntüyü 784 boyutlu vektöre dönüştürme
    - normalizasyon: 0-255 arasindan 0-1 aralığına getirme
    """
    img_eq = cv2.equalizeHist(images) # histogram eşitleme
    img_blur = cv2.GaussianBlur(img_eq, (5,5),0) # Gaussian Blur
    img_edges = cv2.Canny(img_blur,50,150) # canny edge detection
    features = img_edges.flatten() / 255.0 # flattening ve normalizasyon
    return features

X_train = np.array([preprocess_images(img) for img in X_train])
# y_train_subset = y_train

X_test = np.array([preprocess_images(img) for img in X_test])
# y_test_subset = y_test

# ann model creation
model = Sequential([
    Dense(128, activation = "relu", input_shape = (784,)), # ilk katman, 128 nöron 28x28 = 784 boyutunda
    Dropout(0.5), # dropout katmanı, overfitting'i azaltmak için, %50 nöron devre dışı bırakılır
    Dense(64, activation = "relu"), # ikinci katman, 64 nöron
    Dense(10, activation = "softmax") # çıkış katmanı, 10 sınıf (nöron) 0-9 rakamları için
])

# compile the model
model.compile(optimizer = Adam(learning_rate=0.001), # optimizasyon algoritması
              loss = "sparse_categorical_crossentropy", # kayıp fonksiyonu
              metrics = ["accuracy"]) # değerlendirme metriği

print(model.summary()) # model özeti

# ann model training
history = model.fit(
    X_train, y_train,
    validation_data = (X_test, y_test),
    epochs = 50,
    batch_size = 32,
    verbose = 2
)

# model evaluation
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"Test loss: {test_loss:.4f}, Test accuracy: {test_acc:.4f}")

# plot training history
plt.figure(figsize=(12,5))

plt.subplot(1,2,1) # 1 satır 2 sütun, ilk grafik
plt.plot(history.history['loss'], label = 'Training Loss')
plt.plot(history.history['val_loss'], label = 'Validation Loss')
plt.title('Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend() # label gösterimi

plt.subplot(1,2,2) # 1 satır 2 sütun, ikinci grafik
plt.plot(history.history['accuracy'],label = 'Training Accuracy')
plt.plot(history.history['val_accuracy'], label = 'Validation Accuracy')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend() # label gösterimi

plt.tight_layout() # grafiklerin düzenli görünmesi için
plt.show()