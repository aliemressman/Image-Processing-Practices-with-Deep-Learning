"""
problem tanimi: Kemik yasi tahmini, regresyon problemi, insan eline ait farkli goruntuler, goruntu isleme problemi

veri seti: https://www.kaggle.com/datasets/kmader/rsna-bone-age
"""

# import libraries
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import minmax_scale
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import MeanAbsoluteError

# veri seti yukleme ve temizleme
df = pd.read_csv("boneage-training-dataset.csv")

# klasorde gorseli gercekten var olan resimleri alalim
image_folder = "boneage-training-dataset"
available_files = set(os.listdir(image_folder))
available_ids = set(f.replace(".png", "") for f in available_files if f.endswith(".png"))
df = df[df["id"].astype(str).isin(available_ids)].reset_index(drop=True)

# kemik yasini normalization
df["boneage"] = df["boneage"] / 240.0
df["path"] = df["id"].apply(lambda x : os.path.join(image_folder, f"{x}.png"))

print(df.head())

# yas dagilimi
plt.hist(df["boneage"]*240, bins = 50)
plt.xlabel("kemik Yasi (Ay)")
plt.ylabel("Frekans")
plt.title("Kemik Yasi Dagilimi")
plt.tight_layout()
plt.show()

# goruntuleri okuma ve on isleme
def load_images(df, img_size = 128):
    images = []
    valid_indices = []

    for i, path in enumerate(df["path"]):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print("Uyari")
            continue
        img = cv2.resize(img, (img_size, img_size))
        img = img / 255.0
        images.append(img)
        valid_indices.append(i)
    new_df = df.iloc[valid_indices].reset_index(drop = True)
    return np.array(images).reshape(-1, img_size, img_size, 1), new_df["boneage"].values

X, y = load_images(df)
print(X.shape)

# egitim ve test veri seti olusturma
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size= 0.15, random_state=42)

# data augmentation
datagen = ImageDataGenerator(
    horizontal_flip = True,
    zoom_range = 0.1,
    width_shift_range = 0.1,
    height_shift_range = 0.1
)

datagen.fit(X_train)

# cnn model
model = Sequential()
model.add(Conv2D(32, (3,3), activation = "relu", input_shape = (128,128,1)))
model.add(MaxPooling2D(2,2))

model.add(Conv2D(64, (3,3), activation = "relu"))
model.add(MaxPooling2D(2,2))

model.add(Flatten())
model.add(Dense(64, activation = "relu"))
model.add(Dropout(0.1))
model.add(Dense(1, activation = "linear")) # regresyon ciktisi

# model compile
model.compile(
    optimizer = Adam(learning_rate = 0.001),
    loss = "mae",
    metrics = [MeanAbsoluteError()]
)

# callback tanimlama : erken durdurma, model kaydi ve LR ayarlamasi

callbacks = [
    EarlyStopping(patience = 10, restore_best_weights = True, monitor = "val_loss"),
    ModelCheckpoint("bone_age_model.keras", save_best_only = True, monitor = "val_loss"),
    ReduceLROnPlateau(patience = 5, factor = 0.5, monitor = "val_loss") # öğrenme oranını ayarlar
]

# model egitimi
history = model.fit(
    datagen.flow(X_train, y_train, batch_size = 32),
    validation_data = (X_val, y_val),
    epochs = 10,
    callbacks = callbacks
)

# model evaluate
plt.plot(history.history["loss"], label = "training mae")
plt.plot(history.history["val_loss"], label = "validation mae")
plt.xlabel("Epochs")
plt.ylabel("Mae")
plt.title("Training Performance")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

preds = model.predict(X_val) * 240
actuals = y_val * 240

plt.figure()
for i in range(10):
    plt.subplot(2,5, i+1)
    plt.imshow(X_val[i].reshape(128,128), cmap="gray")
    plt.title(f"Tahmin: {preds[i][0]:.0f}\n Gercek . {actuals[i]:.0f}")
    plt.axis("off")

plt.suptitle("Kemik yasi tahmin sonuclari")
plt.tight_layout()
plt.show()