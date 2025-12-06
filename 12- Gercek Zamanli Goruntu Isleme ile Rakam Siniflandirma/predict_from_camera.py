# import libraries
import cv2
import numpy as np
from tensorflow.keras.models import load_model # cnn modeli yukler

# modeli yukle
model = load_model("mnist_cnn_v1.h5")

# kamerayı baslat
cap = cv2.VideoCapture(0)

print("Bir kagida siyah kalemle rakam yaz ve kameraya goster, cikmak icin q tusuna bas")

# kameradan gelen goruntuleri cnn ile tahmin et
while True:
    success, frame = cap.read() # frame = kamera gorselleri

    if not success:
        break

    # goruntuyu gray scale hale getir
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # ROI (region of interest) alani ciz (ortada bir tane kutu)
    h, w = gray.shape
    box_size = 200
    top_left = (w//2 - box_size//2, h//2 - box_size//2)
    bot_right = (w//2 + box_size//2, h//2 + box_size//2)
    cv2.rectangle(frame, top_left, bot_right, (0,255,0), 2)


    # roi den sayi tahmini yapalim
    roi = gray[top_left[1]: bot_right[1], top_left[0]:bot_right[0]]
    roi = cv2.resize(roi, (28,28)) # yeniden boyutlandirma
    roi = roi.astype("float32") / 255.0
    roi = roi.reshape(1, 28, 28, 1)

    # tahmin yap
    pred = model.predict(roi, verbose = 0) # [0.1, 0.3, 0.001, ....] Olasiliksal degerler dondurur (10 farklı sinif arasindan) softmax sayesinde :)
    digit = np.argmax(pred) # En yuksek olasiligin indexini alir. Yukarida 0.3 indexi -> 1

    # tahmini ekrana yazdirma
    cv2.putText(frame, f"Tahmin: {digit}", (10,50), cv2.FONT_HERSHEY_SIMPLEX,1.5, (0,0,255), 2)

    cv2.imshow("Tahmin ekrani", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()