# Image-Processing-Practices-with-Deep-Learning

## 1. MNIST ile Görüntü Ön İşleme ve ANN
    Ne: El yazısı rakamların (0-9) bilgisayar tarafından otomatik olarak tanınmasını sağlayan temel bir görüntü işleme projesidir.
    Nasıl: MNIST veri seti kullanıldı. Görüntüler normalize edildi ve düzleştirildi (flatten). Yapay Sinir Ağları (ANN) mimarisi ile Dense katmanlar kullanılarak model eğitildi.

    Sonuç: Model, test verisi üzerinde yüksek doğruluk oranıyla el yazısı rakamları sınıflandırabilmektedir.

## 2. CNN ile Çiçek Türü Sınıflandırma
    Ne: Farklı çiçek türlerini (Gül, Papatya, Lale vb.) görsellerden ayırt eden bir sınıflandırma modelidir.
    Nasıl: Evrişimli Sinir Ağları (CNN) kullanıldı. Convolutional ve Pooling katmanları ile görsel öznitelikler çıkarıldı. Veri artırma (Data Augmentation) teknikleri ile modelin genelleme yeteneği artırıldı.
    Sonuç: Karmaşık arka planlara sahip çiçek görsellerinde bile model başarılı bir şekilde tür tahmini yapmaktadır.

## 3. Transfer Learning ile Zatürre Hastalığı Tespiti
    Ne: Akciğer röntgen görüntülerini analizerek hastanın zatürre (pneumonia) olup olmadığını tespit eden medikal bir yapay zeka uygulamasıdır.
    Nasıl: Sıfırdan bir model eğitmek yerine, önceden eğitilmiş (VGG16 veya ResNet) modeller kullanılarak Transfer Learning (Transfer Öğrenme) tekniği uygulandı. Son katmanlar probleme özgü olarak yeniden eğitildi.
    Sonuç: Sınırlı sayıda veri ile yüksek hassasiyetli (high sensitivity) bir medikal teşhis modeli elde edildi.

4. GAN ile Moda Ürün Tasarımı
Ne: Var olmayan, tamamen yapay zeka tarafından üretilmiş yeni kıyafet ve moda ürünleri tasarımları oluşturma projesidir.

Nasıl: Generative Adversarial Networks (GAN) mimarisi kullanıldı. Generator (Üretici) rastgele gürültüden resim üretirken, Discriminator (Ayırt Edici) bu resimlerin gerçek mi sahte mi olduğunu anlamaya çalıştı.

Sonuç: Eğitim sonunda Generator, gerçekçi ve özgün moda ürünleri tasarımları üretebilir hale geldi.

5. YOLO ile Trafik Levhaları Tespiti
Ne: Otonom sürüş sistemleri için kritik olan, yoldaki trafik levhalarını gerçek zamanlı olarak algılayan ve sınıflandıran bir sistemdir.

Nasıl: "You Only Look Once" (YOLO) algoritması kullanıldı. Görüntü tek seferde taranarak nesne tespiti (object detection) yapıldı. Bounding Box (sınırlayıcı kutu) regresyonu uygulandı.

Sonuç: Trafik levhaları, video veya kamera görüntüsü üzerinden anlık olarak ve yüksek doğrulukla tespit edilmektedir.

6. YOLO ile Şehir İçi Trafikte Araç Takibi
Ne: Şehir trafiğindeki araçları tespit edip, bu araçların takibini (tracking) gerçekleştiren bir trafik analiz sistemidir.

Nasıl: YOLO nesne tespiti algoritması ile araçlar bulundu. Tespit edilen araçlar, kareler (frames) arasında takip algoritmaları (örn: DeepSORT veya centroid tracking) ile ilişkilendirildi.

Sonuç: Yoğun trafikte bile araçlar tek tek sayılabilmekte ve rotaları takip edilebilmektedir.

7. U-Net ile Uydu Görüntülerini Bölütleme
Ne: Uydu fotoğraflarından bina, yol veya su kaynakları gibi alanların piksel piksel ayrıştırılması (segmentasyon) projesidir.

Nasıl: Encoder-Decoder yapısına sahip U-Net mimarisi kullanıldı. Görüntüden anlamsal maskeler (semantic masks) oluşturularak her pikselin hangi sınıfa ait olduğu belirlendi.

Sonuç: Uydu görüntülerindeki belirli yapılar yüksek IoU (Intersection over Union) skoru ile başarılı bir şekilde haritalandırıldı.

8. Poz Tahmini ve Hareket Sınıflandırma
Ne: İnsan vücudunun eklem noktalarını tespit ederek (pose estimation), kişinin yaptığı hareketi (koşma, zıplama, el sallama vb.) sınıflandıran bir projedir.

Nasıl: MediaPipe veya OpenPose kütüphaneleri ile iskelet yapısı çıkarıldı. Elde edilen eklem koordinatları bir LSTM veya sınıflandırıcı modele verilerek hareket analizi yapıldı.

Sonuç: Kamera karşısındaki kişinin vücut duruşu ve yaptığı egzersiz/hareket anlık olarak tanınmaktadır.

9. Yüz İfadesinden Duygu Tanıma
Ne: İnsan yüzündeki mikro ifadeleri analiz ederek mutlu, üzgün, kızgın gibi duygusal durumları tespit eden bir sistemdir.

Nasıl: OpenCV ile yüz tespiti yapıldıktan sonra, kırpılan yüz görüntüleri eğitilmiş bir CNN modeline beslendi. FER-2013 gibi duygu veri setleri kullanıldı.

Sonuç: Webcam veya video üzerinden kişilerin anlık duygu durumu başarıyla sınıflandırılmaktadır.

10. Resimden Açıklama Oluşturma (Image Captioning)
Ne: Bir fotoğrafta ne olduğunu anlayıp, bunu doğal dilde (örneğin İngilizce veya Türkçe) bir cümle ile açıklayan (Captioning) bir projedir.

Nasıl: Görüntü özelliklerini çıkarmak için CNN (örn: InceptionV3) ve metin üretimi için RNN/LSTM (Recurrent Neural Networks) mimarileri birleştirildi.

Sonuç: Sisteme yüklenen fotoğraflar için "Sahilde koşan bir köpek" gibi mantıklı ve doğru açıklamalar üretildi.

11. Stil Transferi (Neural Style Transfer)
Ne: Bir fotoğrafın içeriğini (content) koruyarak, onu ünlü bir tablonun (örneğin Van Gogh - Yıldızlı Gece) sanatsal stiliyle (style) yeniden çizme projesidir.

Nasıl: Önceden eğitilmiş VGG ağı kullanılarak içerik ve stil kayıpları (loss) hesaplandı. Görüntü iteratif olarak optimize edilerek stilin içeriğe aktarılması sağlandı.

Sonuç: Sıradan fotoğraflar, sanatsal bir tablo estetiğine dönüştürüldü.

12. Gerçek Zamanlı Görüntü İşleme ile Renk Takibi
Ne: Kamera görüntüsündeki belirli bir renge sahip nesnelerin (örneğin kırmızı bir top) gerçek zamanlı olarak tespit edilmesi ve takip edilmesidir.

Nasıl: Görüntü RGB formatından HSV formatına dönüştürüldü. Belirlenen renk aralıklarına (thresholding) göre maskeleme yapıldı. Contours (kontur) bulma yöntemleri ile nesne merkezi hesaplandı.

Sonuç: Nesne hareket ettirildiğinde kamera onu başarıyla takip etmekte ve koordinatlarını vermektedir.

13. Video Üzerinden YOLO ile Araç ve İnsan Sayma
Ne: Güvenlik kameraları veya drone görüntüleri üzerinden belirli bir alandaki insan ve araç sayısını analiz eden bir projedir.

Nasıl: YOLO algoritması video akışına entegre edildi. Belirlenen bir sanal çizgiyi geçen nesneler sayılarak giriş-çıkış istatistikleri tutuldu.

Sonuç: Kalabalık alanlarda insan ve araç yoğunluğu istatistiksel olarak raporlanabilir hale geldi.

14. Kemik Yaşı Tahmini
Ne: El röntgen görüntülerine bakarak bir bireyin kemik yaşını tahmin eden medikal bir regresyon projesidir.

Nasıl: RSNA Kemik Yaşı veri seti kullanıldı. CNN tabanlı bir model (örn: Xception veya ResNet) sınıflandırma yerine regresyon (sayısal değer tahmini) yapacak şekilde uyarlandı. Dikkat mekanizmaları (Attention Maps) ile kemikleşme bölgelerine odaklanıldı.

Sonuç: Radyologlara yardımcı olabilecek, ay/yıl bazında hassas yaş tahmini yapan bir sistem geliştirildi.

