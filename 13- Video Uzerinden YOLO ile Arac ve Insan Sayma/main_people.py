"""
İnsan saga mi sola mi gittigini sayma yolo kullanarak

data : https://www.kaggle.com/datasets/khitthanhnguynphan/crowduit

"""
import cv2
import numpy as np
from ultralytics import YOLO

# model yukleme
model = YOLO("yolov8n.pt") # yolonun v8 nano modeli

# video dosyasinin acilmasi
cap = cv2.VideoCapture("9.mp4")

# 1 frame oku ve video calisiyor mu diye ba
success, frame = cap.read()
if not success:
    exit("Video calismiyor")

# yeniden boyutlandirma
frame = cv2.resize(frame, (0,0), fx=0.6, fy=0.6)
frame_height, frame_width = frame.shape[:2]

# ortaya dikey cizgi, bu cizgiyi gecenleri count edelim
line_x = int(frame_width * 0.5)
offset = 10

# sayac
giren = 0
cikan = 0
counted_ids = set()
person_last_x = {}
# zone_status = {} # {track_id: True/False} --- BÖLGE TAKİBİ V1 ---

# Bölge Koordinatları
zone_x1, zone_y1 = 150,150
zone_x2, zone_y2 = 300,300

# yolo ile insan sayma
while True:
    success, frame = cap.read()
    if not success:
        break
    
    frame = cv2.resize(frame, (0,0), fx=0.6, fy=0.6)

    # Anlık sayimda sifirliyoruz o yüzden while icine koyduk.
    total_human_in_zone = 0

    # results icerisinde bir suru obje olabilir, yani birden fazla obje track edilebilir.
    results = model.track(frame, persist=True, stream=False, conf=0.3, iou=0.5, tracker = "bytetrack.yaml")

    if results[0].boxes.id is not None:
        ids = results[0].boxes.id.int().tolist() # idler
        classes = results[0].boxes.cls.int().tolist() # siniflar
        xyxy = results[0].boxes.xyxy # koordinatlar

        for i, box in enumerate(xyxy):
            cls_id = classes[i]
            track_id = ids[i]
            class_name = model.names[cls_id]

            if class_name != "person":
                continue # sadece insanlari al

            # koordinatlari ve bulunan insanlarin merkezlerini bulalim
            x1, y1, x2, y2 = map(int, box)
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            
            in_zone = (zone_x1 <= cx <= zone_x2) and (zone_y1 <= cy <= zone_y2)

            if in_zone:
                total_human_in_zone += 1
                color = (0,0,255)
            else:
                color = (0,255,0)
            """ --- BÖLGE TAKİP ÖDEVİ V1 ---
            in_zone = (zone_x1 <= cx <= zone_x2) and (zone_y1 <= cy <= zone_y2)

            was_in_zone = zone_status.get(track_id, False) # Bu ID daha önce izlendiyse durumunu getir,izlenmediyse varsayılan olarak ‘dışarıdaydı’ kabul et. True/False döndürür.

            if not was_in_zone  and in_zone: # dışarıdan içeri girdi
                total_human += 1
                zone_status[track_id] = True # artık içerde

            elif was_in_zone and not in_zone: # içerideydi, dışarı çıktı
                total_human = max(0, total_human - 1)  # çıkış oldu → azalt
                zone_status[track_id] = False # çıkış gerçekleşti
            """

            # --- SAĞ/SOL SAYIMI ---
            previous_x = person_last_x.get(track_id, None)
            person_last_x[track_id] = cx

            if previous_x is not None:
                # sagdan sola gecenler
                if previous_x > line_x >= cx:
                    if track_id not in counted_ids:
                        cikan += 1
                        counted_ids.add(track_id)

                # soldan saga gecenler  
                elif previous_x < line_x <= cx:
                    if track_id not in counted_ids:
                        giren += 1
                        counted_ids.add(track_id)

            # kutulari cizdirme
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(frame, f"ID: {track_id}", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
            cv2.circle(frame, (cx,cy), 4, (255,0,0), 2)

    # dikey ayrim cizgisi
    cv2.line(frame, (line_x,0), (line_x, frame_height), (0,0,255), 2)
    cv2.rectangle(frame, (zone_x1, zone_y1), (zone_x2, zone_y2), (0,255,255), 2)

    # sayaclari ayarla
    cv2.putText(frame, f"Giren (saga) : {giren}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    cv2.putText(frame, f"Cikan (sola): {cikan}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
    # Anlık bölge sayısı
    cv2.putText(frame, f"Total : {total_human_in_zone}", (10,90), cv2.FONT_HERSHEY_SIMPLEX,0.8, (255,0,0), 2)

    cv2.imshow("AVM Projesi yon takibi", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()