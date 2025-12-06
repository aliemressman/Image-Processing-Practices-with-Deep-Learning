"""
flowers data:
     rgb: 224x224x3 

CNN ile sınıflandırma modeli olusturma ve problemi cozme

"""
"""
    Burada Yazilan adimlarin hepsi gercek hayatta da ayni sekilde uygulanir.
    Veri seti direkt hazir olarak gelmez. Veri seti kendimiz fotograflar cekip hazirlariz.
    Data engineering islemleri yapilir ve hazir hale getirilir.

    Tüm model olusturulup training yapildiktan sonra model kaydedilir. Dockerize edilip 
    dis ortamlarda kullanilir. Sonrasinda moonitoring islemleri yapilir yani modelin performansi izlenir.
"""
# import libraries
from tensorflow_datasets import load # veri seti yukleme
from tensorflow.data import AUTOTUNE # veri seti optimizasyonu
from tensorflow.keras.models import Sequential # model olusturma
from tensorflow.keras.layers import (Conv2D, # 2D convolutional layer 
                                    MaxPooling2D, # max pooling layer
                                    Flatten, # cok boyutlu veriyi tek boyuta indirme
                                    Dense, # tam baglantili katman
                                    Dropout # rastgele nöron kapatma ve overfitting onleme
                                    )
from tensorflow.keras.optimizers import Adam # optimizasyon algoritmasi
from tensorflow.keras.callbacks import (EarlyStopping, # erken durdurma
                                        ModelCheckpoint, # model kaydetme
                                        ReduceLROnPlateau # ogrenme oranini azaltma
                                        )

import tensorflow as tf
import matplotlib.pyplot as plt # veri gorsellestirme

# Veri seti yukleme

(ds_train, ds_val), ds_info = load(
    'tf_flowers',
    split = ['train[:80%]', # veri setinin %80 i egitim icin
             'train[80%:]'], # veri setinin %20 si dogrulama icin
    with_info = True, # veri seti bilgilerini alma
    as_supervised = True # etiketli veri seti alma
)

print(ds_info.features)
print("Number of classes:", ds_info.features['label'].num_classes)

# ornek veri gorsellestirme
# egitim veri setinden rastgele 5 fotograf gorsellestirme
plt.figure(figsize=(10,5))

for i, (image, label) in enumerate(ds_train.take(5)):
    plt.subplot(1,5, i+1)
    plt.imshow(image.numpy().astype("uint8"))
    plt.title(f"Label: {label.numpy()}")
    plt.axis("off") # eksenleri kapatma

plt.tight_layout() # figurun duzenini optimize etme
plt.show()

# data augmentation + preprocessing

IMG_SIZE = (180,180) 

def preprocess_train(image, label):
    """
    resize, random flip, brightness, contrast, crop, normalization
    """
    image = tf.image.resize(image, (200,200)) # boyutlandirma
    image = tf.image.random_flip_left_right(image) # yatay cevirme
    image = tf.image.random_brightness(image, max_delta=0.2) # rastgele parlaklik
    image = tf.image.random_contrast(image, lower=0.9, upper=1.2) # rastgele kontrast
    image = tf.image.random_crop(image, size=[IMG_SIZE[0], IMG_SIZE[1], 3]) # rastgele kirpma
    image = tf.cast(image, tf.float32) / 255.0 # normalizasyon
    return image, label

def preprocess_val(image, label):
    """
    resize + normalization çünkü VALİDATİON VERİ SETİNDE DATA AUGMENTATİON YAPILMAZ !
    """
    image = tf.image.resize(image, IMG_SIZE) # boyutlandirma
    image = tf.cast(image, tf.float32) / 255.0 # normalizasyon
    return image, label

ds_train = (ds_train
            .map(preprocess_train, num_parallel_calls=AUTOTUNE) # on isleme ve augmentation
            .shuffle(1000) # karistirma
            .prefetch(AUTOTUNE) # veri setini onceden hazirlamak
            .batch(32) # batch boyutu
            ) 

ds_val = (
    ds_val
    .map(preprocess_val, num_parallel_calls = AUTOTUNE) # on isleme
    .prefetch(AUTOTUNE) # veri setini onceden hazirlamak
    .batch(32) # batch boyutu
)

# Cnn modeli olusturma

"""
CNN model tasarimi ile ilgili notlar:

1) Filtre sayisinin 32 -> 64 -> 128 olarak artmasi:
   - Her Conv2D katmanindaki 'filters' parametresi o katmanin kac farkli ozellik
     haritasi (feature map) uretecegini belirler.
   - Ilk katmanda 32 filtre ile daha basit ve dusuk seviye ozellikler ogrenilir
     (kenarlar, koseler, basit doku degisimleri).
   - Daha derin katmanlarda 64 ve 128 filtre kullanarak daha karmasik yapilar
     ogrenilir (cicek yaprak detaylari, sekil parcaciklari, dokular vb.).
   - Katman sayisinin artmasi modele "derinlik", filtre sayisinin artmasi ise
     "genislik" kazandirir.

2) Kernel boyutunun (3,3) secilmesi:
   - 3x3 kernel modern CNN mimarilerinde en yaygin kullanilan cekirdek boyutudur.
   - Kucuk olmasi nedeniyle yerel detaylari cok iyi yakalar (kucuk kenarlar,
     mikro dokular).
   - Daha buyuk kernel boyutlari (5x5, 7x7) daha genis bir alani gorur fakat:
       * Parametre sayisini ciddi sekilde artirir,
       * Hesaplama maliyetini yukselir,
       * Asiri buyuk kernel ince detaylari kaybedebilir (asiri duzlestirme yapabilir).
   - Bu nedenle modern mimariler genellikle buyuk kernel yerine birden fazla
     3x3 kernel kullanarak genis receptive field elde eder.

   Kucuk kernel (3x3) vs Buyuk kernel (5x5, 7x7) karsilastirmasi:

   Kucuk kernel 3x3:
     - Yerel detaylari cok iyi yakalar.
     - Parametre sayisi dusuktur -> daha hizli ogrenir.
     - Iki tane 3x3 kernel, tek bir 5x5 kernel ile benzer receptive field saglar
       fakat daha az parametre kullanir.
     - Daha fazla ReLU aktivasyonu -> daha yuksek ogrenme kapasitesi.
     - VGG, ResNet, MobileNet gibi modern mimarilerin temeli 3x3'tur.

   Buyuk kernel 5x5 veya 7x7:
     - Bir kerede daha genis bir bolgeyi gozlemler.
     - Buyuk sekilleri, genel formu yakalamada avantajlidir.
     - Dezavantajlari:
         - Parametre sayisi cok artar,
         - Hesaplama maliyeti cok yukselir,
         - Kucuk detaylari kaybedebilir.
     - Genellikle sadece ilk katmanda kullanilir (ornegin ResNet ilk katmani 7x7).

3) MaxPooling2D katmaninin rolu:
   - Uzamsal boyutlari yariya indirir: H,W -> H/2, W/2
   - Kanal sayisini degistirmez.
   - Amaci:
       * Hesaplama yukunu azaltmak,
       * Modeli kayma, donme gibi kucuk degisimlere karsi daha dayanikli yapmak,
       * Cikarilan ozellikleri ozetlemek.
   - Conv katmanlari ozellik cikarimi yapar,
     MaxPooling bu ozellikleri daha kompakt hale getirir.

   Conv karmasikligi arttirirken Pool karmasikligi azaltir. Celiski mi?
   - Hayir:
       * Conv2D kanal sayisini artirarak temsil gucunu yukseltiyor,
       * MaxPool gereksiz piksel verisini azaltarak ozeti koruyor.
   - Boylece hem zengin ozellikler, hem de verimli boyutlar elde edilir.

4) Flatten ve Dense katmanlari:
   - Flatten:
       * Conv+Pool sonrasindaki 3 boyutlu yapilari tek boyutlu vektore cevirir.
         Ornek: 7x7x128 -> 6272 boyutlu vektor.
   - Dense(128, relu):
       * Bu vektor uzerinden yuksek seviye karar bolgeleri ogrenir.
         Ornek: "yaprak yapisi nasil?", "cicek merkezi var mi?", "sekil sinifi nedir?".
   - Dropout(0.5):
       * Neronlarin yarisini rastgele kapatarak overfitting'i azaltir.
   - Cikis katmani Dense(num_classes, softmax):
       * Her sinif icin olasilik uretir.
       * Softmax cok sinifli problemler icin standarttir.

"""

model = Sequential([
    # FEATURE EXTRACTION
    Conv2D(32, (3,3), activation='relu', input_shape=(*IMG_SIZE, 3)),
    MaxPooling2D((2,2)), # max pooling

    Conv2D(64, (3,3), activation= 'relu'),
    MaxPooling2D((2,2)),

    Conv2D(128, (3,3), activation = 'relu'),
    MaxPooling2D((2,2)),

    # CLASSIFICATION LAYERS
    Flatten(), # cok boyutlu veriyi vektore cevirme
    Dense(128, activation='relu'), # tam baglantili katman
    Dropout(0.5), # overfitting onleme
    Dense(ds_info.features['label'].num_classes, activation='softmax') # cikis katmani, softmax tanh'tan hizlidir.
])

# callbacks
callbacks = [
    # eger val_loss 3 epoch boyunca iyilesmezse egitimi durdur ve en iyi agirliklari yukle
    EarlyStopping(monitor='val_loss',patience=3, restore_best_weights=True),

    # val_loss 2 epoch boyunca iyilesmezse learning rate'i 0.2 carpani ile azalt
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2, min_lr=1e-9), # ogrenme oranini azaltma

    # her epoch sonunda eger model daha iyi ise modeli kaydet
    ModelCheckpoint('best_cnn_model.h5',save_best_only=True) # model kaydetme, en iyi modeli kaydet
]

# derleme 
model.compile(
    optimizer=Adam(learning_rate=0.001), # Adam optimizer, ogrenme orani 0.001 olarak ayarla
    loss='sparse_categorical_crossentropy', # kayip fonksiyonu, etiketler tam sayi oldugu icin sparse kullanildi
    metrics = ['accuracy'] # performans metriği
)

print(model.summary())

# training
history = model.fit(
    ds_train, # egitim veri seti
    validation_data = ds_val, # dogrulama veri seti
    epochs = 10, # epoch sayisi
    callbacks = callbacks, # callback fonksiyonlari
    verbose = 1 # egitim sirasinda detayli bilgi gosterme
)

# gorsellestirme
plt.figure(figsize=(12,5))

# dogruluk grafigi
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Training Dogrulugu')
plt.plot(history.history['val_accuracy'], label='Validation Dogrulugu')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Model Accuracy')
plt.legend()


# kayip grafigi
plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Training Kaybi')
plt.plot(history.history['val_loss'], label='Validation Kaybi')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Model Loss')
plt.legend()

plt.tight_layout()
plt.show()