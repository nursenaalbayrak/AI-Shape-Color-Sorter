import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# --- AYARLAR ---
MODEL_YOLU =  r'C:\Users\Nursena\Desktop\Sekil-Ayirma-Ai\sekil_modeli.tflite'
GIRIS_BOYUT = (224, 224)
labels = ['Kirmizi_Kare', 'Kirmizi_Ucgen', 'Mavi_Kare', 'Mavi_Ucgen', 'Sari_Kare', 'Sari_Ucgen']

# --- MODELİ YÜKLE ---
interpreter = tf.lite.Interpreter(model_path=MODEL_YOLU)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

cap = cv2.VideoCapture(0)

print("--- TEST MODU BAŞLADI ---")
print("1. Kameraya şekli göster.")
print("2. Fotoğraf çekip test etmek için 'SPACE' (Boşluk) tuşuna bas.")
print("3. Çıkmak için 'ESC' tuşuna bas.")

while True:
    ret, frame = cap.read()
    if not ret: break

    cv2.putText(frame, "FOTOGRAF CEKMEK ICIN BOSLUK TUSUNA BAS", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow("Kamera (Canli)", frame)

    key = cv2.waitKey(1)
    
    # Boşluk tuşuna basıldıysa fotoğrafı analiz et
    if key % 256 == 32: 
        print("\n[BILGI] Fotoğraf çekildi, analiz ediliyor...")
        
        # Ön işleme
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, GIRIS_BOYUT)
        img_array = np.float32(img_resized)
        img_preprocessed = preprocess_input(img_array)
        img_final = np.expand_dims(img_preprocessed, axis=0)

        # Tahmin
        interpreter.set_tensor(input_details[0]['index'], img_final)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])
        
        # Sonuçları al
        idx = np.argmax(output_data)
        confidence = output_data[0][idx]
        tahmin = labels[idx]

        # Sonucu yeni bir pencerede göster
        result_img = frame.copy()
        cv2.rectangle(result_img, (0, 0), (640, 60), (0, 0, 0), -1)
        cv2.putText(result_img, f"SONUC: {tahmin} (%{confidence*100:.2f})", 
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow("TEST SONUCU (Donduruldu)", result_img)
        print(f"-> Tahmin: {tahmin} | Güven: %{confidence*100:.2f}")
        print("Devam etmek için bu pencereyi kapatma, ana kameradan tekrar Boşluk'a bas.")

    elif key % 256 == 27: # ESC tuşu
        break

cap.release()
cv2.destroyAllWindows()