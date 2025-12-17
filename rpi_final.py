import cv2
import numpy as np
import tflite_runtime.interpreter as tflite
import RPi.GPIO as GPIO # Raspberry Pi'ye özel pin kütüphanesi
import time

# --- 1. GPIO / DONANIM AYARLARI ---
# Pin numaralarını arkadaşının bağlantısına göre değiştirebilirsin
PIN_KIRMIZI = 17 
PIN_MAVI    = 27
PIN_SARI    = 22

GPIO.setmode(GPIO.BCM)
GPIO.setup(PIN_KIRMIZI, GPIO.OUT)
GPIO.setup(PIN_MAVI, GPIO.OUT)
GPIO.setup(PIN_SARI, GPIO.OUT)

# --- 2. AI MODEL AYARLARI ---
MODEL_YOLU = 'sekil_modeli.tflite'
GIRIS_BOYUT = (224, 224)
labels = ['Kirmizi_Kare', 'Kirmizi_Ucgen', 'Mavi_Kare', 'Mavi_Ucgen', 'Sari_Kare', 'Sari_Ucgen']

interpreter = tflite.Interpreter(model_path=MODEL_YOLU)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# --- 3. ANA DÖNGÜ ---
cap = cv2.VideoCapture(0)

print("Raspberry Pi AI Sistemi Çalışıyor...")

try:
    while True:
        ret, frame = cap.read()
        if not ret: break

        # Ön İşleme
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, GIRIS_BOYUT)
        img = (np.float32(img) / 127.5) - 1.0 # Normalizasyon
        img = np.expand_dims(img, axis=0)

        # Tahmin
        interpreter.set_tensor(input_details[0]['index'], img)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])
        
        idx = np.argmax(output_data)
        confidence = output_data[0][idx]
        tahmin = labels[idx]

        # --- 4. AYIRMA VE PIN KONTROLÜ ---
        # Önce tüm pinleri temizle (söndür)
        GPIO.output(PIN_KIRMIZI, GPIO.LOW)
        GPIO.output(PIN_MAVI, GPIO.LOW)
        GPIO.output(PIN_SARI, GPIO.LOW)

        if confidence > 0.85: # %85 güven eşiği
            print(f"Tespit Edildi: {tahmin}")
            
            if "Kirmizi" in tahmin:
                GPIO.output(PIN_KIRMIZI, GPIO.HIGH)
            elif "Mavi" in tahmin:
                GPIO.output(PIN_MAVI, GPIO.HIGH)
            elif "Sari" in tahmin:
                GPIO.output(PIN_SARI, GPIO.HIGH)

        # Görsel geri bildirim (isteğe bağlı, hızı artırmak için kapatılabilir)
        cv2.putText(frame, f"{tahmin} %{confidence*100:.1f}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("RPI AI", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'): break

finally:
    print("Sistem kapatılıyor...")
    GPIO.cleanup()
    cap.release()
    cv2.destroyAllWindows()