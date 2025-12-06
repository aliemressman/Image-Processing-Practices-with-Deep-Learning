"""
problem tanimi: web cam ile insan yuzu alalim duygu tanima gerceklestircez: mutlu, notr, sasirmis

veri seti : kendi yuzumuz web cam ile
"""

# import libraries
import cv2
import mediapipe as mp
import numpy as np
import time # goz sayaci icin

# yardimci fonksiyonlarin tanimlanmasi

# mediapie face mesh modulunu baslat
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode = False,
                                  max_num_faces = 1,
                                  refine_landmarks = True,
                                  min_detection_confidence = 0.5,
                                  min_tracking_confidence = 0.5)

# opencv ile kamera baslat
cap = cv2.VideoCapture(0)

# yuz meshinden kullanilacak onemli (Bunu kullanmadik gormek icin yazdik)
LEFT_EYE = [159,145] # ust ve alt goz kapagi
MOUTH = [13, 14] # ust ve alt dudak 
MOUTH_LEFT_RIGHT = [69, 291] # dudagin sagi ve solu
LEFT_BROW = [65, 158] # kas ile goz arasi

# goz acikligi ve agiz acikligi metriklerine gore duygu belirle
sleep_counter = 0
eye_close_start_time = None

def detect_emotion(landmarks, image_width, image_height):
    
    def get_point(index):
        lm = landmarks[index]
        return np.array([int(lm.x*image_width), int(lm.y*image_height)])

    # kas ve goz noktalari (sol taraf)
    brow_point = get_point(65)
    eye_point = get_point(159)
    brow_lift = np.linalg.norm(brow_point - eye_point)

    # dudak sol ve sag noktalari
    mouth_left = get_point(61)
    mouth_right = get_point(291)
    mouth_width = np.linalg.norm(mouth_left - mouth_right)

    # ust ve alt dudak noktalari
    mouth_up = get_point(13)
    mouth_down = get_point(14)
    mouth_height = np.linalg.norm(mouth_up - mouth_down)

    # Surucu uyku kontrolu -> Ust ve alt goz kapaklari
    eye_up = get_point(159)
    eye_down = get_point(145)
    eye_sleep = np.linalg.norm(eye_up - eye_down)

    if brow_lift > 22:
        emotion =  "Saskin"
    elif mouth_width > 60:
        emotion = "Mutlu"
    elif mouth_height > 25:
        emotion = "Saskin2" 
    else:
        emotion =  "Notr"

    # göz kapalı mı ?
    eye_closed = eye_sleep < 5

    return emotion, eye_closed, eye_sleep

# web cam uzerinden duygu tanima
while True:
    success, frame = cap.read()
    if not success:
        break

    # goruntuyu rgbye cevir bunu mediapipe icin yapiyoruz
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame) # goruntu uzerindeki meshleri yani landmarklari cikarir resulta esitler

    # ekran boyutlari
    h, w, _ = frame.shape

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:

            # duyguyu tespit et
            emotion, eye_closed, eye_sleep = detect_emotion(face_landmarks.landmark, w, h)

            # uyku sayacı yönetimi
            if eye_closed:
                # ilk kez kapanıyorsa başlangıç zamanını al
                if eye_close_start_time is None:
                    eye_close_start_time = time.time()
                
                # kaç saniyedir kapalı?
                close_duration = time.time() - eye_close_start_time

                # her 1 saniyede bir sayacı artır
                if close_duration >= sleep_counter + 1:
                    sleep_counter += 1
            
            else:
                # göz açıldıysa süreyi resetle
                eye_close_start_time = None
                sleep_counter = 0

            if sleep_counter >= 5:
                sleep_state = "Uyku - Durumu - ACIL UYARI"
            elif 0 < sleep_counter < 5:
                sleep_state = "Uyku Durumuna Gecis"
            else:
                sleep_state = None
            
            # Duygu ve uyku bilgisi ekrana yazma
            cv2.putText(frame, f"Duygu : {emotion}",(30,50),cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255),2)
            
            if sleep_state:
                cv2.putText(frame,sleep_state, (150,100), cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
                cv2.putText(frame, f"Sayac : {sleep_counter}", (150,150), cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,255),2)
        
                
            # yuz mesh noktalarini cizdir
            mp.solutions.drawing_utils.draw_landmarks(
                frame,
                face_landmarks,
                mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec = None,
                connection_drawing_spec = mp.solutions.drawing_utils.DrawingSpec(color = (0,255,0), thickness= 1)
            )
    cv2.imshow("Canli mimik ve duygu takibi", frame)

    if cv2.waitKey(10) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()