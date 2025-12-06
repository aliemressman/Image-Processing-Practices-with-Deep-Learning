"""
Zatürre siniflandirma icin transfer öğrenme uygulamasi
trasfer learning model: densenet121


"""

# import libraries
from tensorflow.keras.preprocessing.image import ImageDataGenerator # goruntu verisi yukleme ve data augmentasyonu
from tensorflow.keras.applications import DenseNet121 # onceden egitilmis model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout # model katmanlari
from tensorflow.keras.models import Model # model olusturma
from tensorflow.keras.optimizers import Adam # optimizasyon algoritmasi
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau # callbackler

import matplotlib.pyplot as plt
import numpy as np
import os # dos islemleri icin
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix  # karisim matrisi ve siniflandirma raporu

# data augmentation. İcerisinde aslinda preprocessing'de yapıyoruz
train_datagen = ImageDataGenerator(
    rescale = 1/255.0, # normalization 0-1 arasina getirme
    horizontal_flip = True, # yatay cevirme, dikey cevirme gereksiz 
    rotation_range = 10, # +- 10 derece dondurme
    brightness_range = [0.8, 1.2], # parlaklik degisimi
    validation_split = 0.1 # validation icin %10 ayirma
) # train data = train + validation

test_datagen = ImageDataGenerator(rescale = 1/255.0) # test datasi icin sadece normalization

DATA_DIR = "chest_xray" # veri seti dizini
IMG_SIZE = (224, 224) # Modelimizin bekledigi input boyutu. Boyutu sectigimiz modele gore ayarlamaliyiz
BATCH_SIZE = 64 # batch boyutu
CLASS_MODE = "binary" # ikili siniflandirma 

"""
Generaterlarin amaci : Veri setini bellege yuklemeden, klasorlerin icerisindeki verilere erismek ve 
batch'ler halinde modelimize beslemek. Bu sekilde bellek kullanimi optimize edilir ve buyuk veri setleri ile calisabiliriz.
"""
train_gen = train_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "train"), # egitim verisinin bulundugu klasor
    target_size = IMG_SIZE, # goruntuleri IMG_SIZE boyutuna getirme,
    batch_size = BATCH_SIZE, # batch boyutu
    class_mode = CLASS_MODE, # ikili siniflandirma (zaturre yok/var)
    subset = "training", # training subseti
    shuffle = True # Training verisini karistir. test ve validation icin karistirma yapmayi sevmiyoruz.
)

val_gen = train_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "train"), # validation verisinin bulundugu klasor
    target_size = IMG_SIZE, # goruntuleri IMG_SIZE boyutuna getirme,
    batch_size = BATCH_SIZE, # batch boyutu
    class_mode = CLASS_MODE, # ikili siniflandirma (zaturre yok/var)
    subset = "validation", # validation subseti
    shuffle = False # validation verisi sirali olmalidir
)

test_gen = test_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "test"), # test verisinin bulundugu klasor
    target_size = IMG_SIZE, # goruntuleri IMG_SIZE boyutuna getirme,
    batch_size = BATCH_SIZE, # batch boyutu
    class_mode = CLASS_MODE, # ikili siniflandirma (zaturre yok/var)
    shuffle = False # test verisi sirali olmalidir
)


# basic visualization
class_names = list(train_gen.class_indices.keys()) # sinif isimleri ['NORMAL', 'PNEUMONIA']
images, labels = next(train_gen) # bir batch goruntu ve etiket al

plt.figure(figsize=(10, 4))

for i in range(4):
    ax = plt.subplot(1,4, i+1)
    ax.imshow(images[i])
    ax.set_title(class_names[int(labels[i])])
    ax.axis("off")
plt.tight_layout()
plt.show()

# transfer learning modelin tanimlanmasi : densenet121
base_model = DenseNet121(
    weights = "imagenet", # onceden egitilmis modelin agirliklari
    include_top = False, # son katmanlari dahil etme
    input_shape = (*IMG_SIZE, 3) # input boyutu (224, 224, 3)
)
base_model.trainable = False # base modelin agirliklarini dondur yani model train edilmesin

x = base_model.output # base modelin ciktisi
x = GlobalAveragePooling2D()(x) # global average pooling katmani
x = Dense(128, activation = "relu")(x) # 128 nöronlu gizli katman
x = Dropout(0.5)(x) # overfitting'i onlemek icin dropout katmani
pred = Dense(1, activation = "sigmoid")(x) # cikis katmani (1 nöron, sigmoid aktivasyon)

model = Model(inputs = base_model.input, outputs= pred) # modelin olusturulmasi

# modelin derlenmesi ve callback ayarlari

model.compile(
    optimizer = Adam(learning_rate = 0.0001), # Adam optimizasyon algoritmasi
    loss = "binary_crossentropy", # ikili siniflandirma icin kayip fonksiyonu
    metrics = ["accuracy"] # dogruluk metriği
)

callbacks = [
    EarlyStopping(monitor = "val_loss", patience = 3, restore_best_weights = True), # erken durdurma
    ReduceLROnPlateau(monitor = "val_loss", factor = 0.2, patience = 2, min_lr = 1e-6), # ogrenme oranini azaltma
    ModelCheckpoint("best_model.h5", monitor = "val_loss", save_best_only = True), # en iyi modeli kaydetme
]

print("Model summary: ",model.summary()) # model ozeti

# modelin egitilmesi ve sonuclarin degerlendirilmesi

history = model.fit(
    train_gen,
    validation_data = val_gen,
    epochs = 2,
    callbacks = callbacks,
    verbose = 1 # egitim ilerlemesini goster
)

pred_probs = model.predict(test_gen, verbose = 1) # test verisi uzerinde tahmin yapma
pred_labels = (pred_probs > 0.5).astype(int).ravel() # olasiliklari etiketlere donusturme
true_labels = test_gen.classes # gercek etiketler

cm = confusion_matrix(true_labels, pred_labels) # karisim matrisi
disp = ConfusionMatrixDisplay(cm, display_labels = class_names) # karisim matrisi gosterimi

plt.figure(figsize=(8,8))
disp.plot(cmap = "Blues", colorbar= False)
plt.title("Confusion Matrix")
plt.show()