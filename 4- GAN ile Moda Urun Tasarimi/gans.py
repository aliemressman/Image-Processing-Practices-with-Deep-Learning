"""
GAN (Generative Adversarial Network) fashion mnist veri seti ile moda urunu tasarimi yapalim.

Fashion MNIST veri seti 10 sınıf içeren 28x28 gri tonlamalı görüntülerden oluşur.
Fashion MNIST sınıfları şunlardır:
- Tişört/Üst, Pantolon, Kazak, Elbise, Ceket, Sandalet, Gömlek, Spor Ayakkabı, Çanta, Bot.

"""

# import libraries
import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import os
from tensorflow.keras.datasets import fashion_mnist

BUFFER_SIZE = 60000 # fashion mnist veri setindeki toplam goruntu sayisi
BATCH_SIZE = 128 # batch boyutu
NOISE_DIM = 100 # generatora verilecek gürültü vektörünün boyutu
IMAGE_SHAPE = (28,28,1) # giris goruntusunun boyutu
EPOCHS = 100

# veri seti yükleme
(train_images, _),(_, _)= fashion_mnist.load_data() # sadece görüntüleri kullanıyoruz, etiketleri kullanmıyoruz
train_images = train_images.reshape(-1, 28, 28, 1).astype('float32') # sekilendir ve floata cevir. -1 -> tum ornekler
train_images = (train_images - 127.5) / 127.5 # normalize et (-1, 1) araligina getir
train_dataset = tf.data.Dataset.from_tensor_slices(train_images).shuffle(BUFFER_SIZE).batch(BATCH_SIZE) # veri setini karistir ve batchlere ayir    

# generator modeli tanimlama : Fake goruntu uretecek
def make_generator_model():
    model = tf.keras.Sequential([
        layers.Dense(7*7*128, use_bias = False, input_shape= (NOISE_DIM,)), # ilk tam bagli katman, gurultuyu ozellik haritasina cevirir
        layers.BatchNormalization(), # Egitim stabilitesini arttirir
        layers.LeakyReLU(), # negarif girisleri yumusatir
    
        layers.Reshape((7,7,128)), # Tek boyutlu vektoru 3D ye donustur

        # 7x7 -> 7x7
        layers.Conv2DTranspose(128,(5,5),strides = (1,1), padding = "same", use_bias = False),
        layers.BatchNormalization(),
        layers.LeakyReLU(),

        # 7x7 -> 14x14
        layers.Conv2DTranspose(64,(5,5),strides = (2,2), padding = "same", use_bias = False),
        layers.BatchNormalization(),
        layers.LeakyReLU(),

        # 14x14 -> 28x28
        layers.Conv2DTranspose(1,(5,5), strides=(2,2), padding="same", use_bias = False, activation = "tanh")

    ])

    return model

# discriminator modeli tanimlama : Gercek mi sahte mi diye ayirt edecek

def make_discriminator_model():
    model = tf.keras.Sequential([
        layers.Conv2D(64,(5,5), strides= (2,2), padding = "same", input_shape = IMAGE_SHAPE),
        layers.LeakyReLU(),
        layers.Dropout(0.3),
        
        layers.Conv2D(128, (5,5), strides = (2,2), padding = "same"),
        layers.LeakyReLU(),
        layers.Dropout(0.3),

        layers.Flatten(), # 3D yi duzlestir
        layers.Dense(1) # binary classification real/fake
    ])
    return model


# kayip loos fonksiyonu ve optimizasyon algoritmasi tanimlama
cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits = True)

def discriminator_loss(real_output, fake_output):
    real_loss = cross_entropy(tf.ones_like(real_output), real_output) # gercek = 1 etiketine sahip olsun
    fake_loss = cross_entropy(tf.zeros_like(fake_output), fake_output) # sahte goruntuler icin hedef 0 olsun
    return real_loss + fake_loss # toplam discriminator kaybi

def generator_loss(fake_output):
    return cross_entropy(tf.ones_like(fake_output), fake_output) # generator sahte goruntuyu 1 gibi gostericek

generator = make_generator_model()
discriminator = make_discriminator_model()

generator_optimizer = tf.keras.optimizers.Adam(1e-4)
discriminator_optimizer = tf.keras.optimizers.Adam(1e-4)


# yardimci fonksiyonlar tanimlama : goruntu kaydetme, model kaydetme vb.

seed = tf.random.normal([16, NOISE_DIM]) # sabit gurultu ornegi

def generate_and_save_images(model, epoch, test_input):
    predictions = model(test_input, training= False) # modeli sadece degerlendirme modunda calistir
    fig = plt.figure(figsize=(4,4))

    for i in range(predictions.shape[0]):
        plt.subplot(4,4, i+1)
        plt.imshow((predictions[i, : , :, 0] + 1)/2, cmap = "gray") # goruntulerin 0 ve 1 arasinda resclae et
        plt.axis("off")

    if not os.path.exists("generated_images"):
        os.makedirs("generated_images")

    plt.savefig(f"generated_images/image_at_epoch{epoch:03d}.png")
    plt.close()

# egitim fonksiyonu tanimlama: generator ve discriminator modellerini egitme

def train(dataset, epochs):
    
    for epoch in range(1, epochs + 1):
        gen_loss_total = 0 # generator toplam kaybı
        disc_loss_total = 0 # discriminator toplam kaybı
        batch_count = 0

        for image_batch in dataset:
            noise = tf.random.normal([BATCH_SIZE, NOISE_DIM]) # Gurultu uret

            with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
                generated_images = generator(noise, training = True) # Sahte goruntuler uret

                real_output = discriminator(image_batch, training = True) # gercek goruntu sonucu
                fake_output = discriminator(generated_images, training = True) # sahte goruntu sonucu

                gen_loss = generator_loss(fake_output) # generator kaybi
                disc_loss = discriminator_loss(real_output, fake_output) # discriminator kaybi

            gradients_gen = gen_tape.gradient(gen_loss, generator.trainable_variables)
            gradients_disc = disc_tape.gradient(disc_loss, discriminator.trainable_variables)

            generator_optimizer.apply_gradients(zip(gradients_gen, generator.trainable_variables)) # Generator guncelle
            discriminator_optimizer.apply_gradients(zip(gradients_disc,discriminator.trainable_variables)) # Discrimantor guncelle

            gen_loss_total += gen_loss
            disc_loss_total += disc_loss
            batch_count += 1
        
        print(f"Epoch: {epoch}/{epochs} -- Generator Loss: {gen_loss_total/batch_count:.3f} -- Discriminator loss: {disc_loss_total/batch_count:.3f}")
        generate_and_save_images(generator, epoch, seed) # uretilen goruntuleri kaydet

train(train_dataset, EPOCHS)





