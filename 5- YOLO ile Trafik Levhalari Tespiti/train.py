"""
eo sensor: kamera, trafik kurallari-> Trafik isaretlerinin taninmasi
otonom aracin en temel gorevi cevreyi tanimak: isaretler(trafik levhalari)

CNN Temelli gerçek zamanli goruntu tespiti algoritmasi.

data: https://universe.roboflow.com/university-km5u7/traffic-sign-detection-yolov8-awuus/dataset/11
"""

from ultralytics import YOLO

# modeli sec yolov8n nano modeli
model = YOLO("yolov8n.pt")

model.train(
    data = "traffic-sign-detection/data.yaml", # yaml dosyasinda veri yollari ve sinif isimleri tanimli
    epochs = 2, # egitim dongu sayisi
    imgsz = 640, # gorsel boyutu
    batch = 16, # mini batch boyutu donanima bagli ayarlanir
    name = "traffic-sign-model", # outpu folder name
    lr0 = 0.01, # baslangicta ki ogrenme orani
    optimizer = "SGD", # optimizer alternatif olarak ADAM 
    weight_decay = 0.0005, # agirlik cezasi overfitting'i engellemek icin
    momentum = 0.935, # SGD Momentum
    patience = 50, # Early Stopping icin sabir suresi
    workers = 2, # data loader worker sayisi
    device = "cpu", # cpu veya cuda(gpu)
    save = True, # modelleri kaydet
    save_period = 1, # Kac epochta bir kayit yapilacagi
    val = True, # Her epoch sonunda validation veriseti ile validation gerceklestirilecek
    verbose = True, # Egitim sureci terminale detayli bir sekilde yazilir
)

"""
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
1/2         0G      0.812      3.831      1.221         44        640: 40% ━━━━╸─────── 59/147 3.6s/it 3:32<5:14 

box_loss = 0.1 - 0.3
cls_loss = 1' in altina inmeli
dfl_loss = 0.5 - 1 civarinda olmasi yeterli

                Class       Images     Instances   Box(P        R       mAP50     mAP50-95): 100% ━━━━━━━━━━━━ 7/7 2.6s/it 18.3s
                   all        218        259      0.747      0.722      0.795      0.621
                  hump         21         21      0.761      0.609      0.781       0.56
              no entry         30         34      0.671      0.529      0.573      0.451
         no overtaking         21         21       0.68       0.71      0.805      0.715
           no stopping         30         30      0.485        0.7      0.673       0.54
             no u turn         20         21      0.934      0.678      0.808      0.682
               parking         21         32       0.69      0.844      0.765       0.54
              roadwork         22         26      0.835      0.538      0.788      0.519
            roundabout         22         23      0.834      0.872      0.918      0.652
        speed limit 40         29         30      0.773      0.833      0.883      0.744
                  stop         20         21      0.806      0.905      0.956      0.804

images -> Toplam 218 tane dogrulama gorseli var
Instances -> 259 tane nesne tespit edilmis.
BoxP -> Tespit edilen kutuların dogrulugu (Precision) 0.747 yuksek bir precision
BoxR -> Gercek nesnelerin ne kadarinin yakalandigi %73 gayet iyi bir oran
mAP50 ->  %70 ve ustu basarili.
mAP50-95 -> Daha zor olan esiklerde daha basarili. %60 ustu basarili sayilir

"""
