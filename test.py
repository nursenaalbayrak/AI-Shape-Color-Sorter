import numpy as np
import cv2
import os
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# --- MODEL VE AYARLAR ---
# Eğitimde 224x224 kullandığın için burası mutlaka 224 olmalı
MODEL_YOLU = r'C:\Users\Nursena\Desktop\Sekil-Ayirma-Ai\sekil_modeli.tflite'
GIRIS_BOYUT = (224, 224)

# KRİTİK: Keras 'flow_from_directory' klasörleri alfabetik sıralar. 
# Sıralama tam olarak bu şekilde olmalıdır:
SINIF_ETIKETLERI = {
    0: 'Kirmizi_Kare',
    1: 'Kirmizi_Ucgen',
    2: 'Mavi_Kare',
    3: 'Mavi_Ucgen',
    4: 'Sari_Kare',
    5: 'Sari_Ucgen'
}

# Veri klasörün
VERI_KLASORU = r'C:\Users\Nursena\Desktop\Sekil-Ayirma-Ai\sentetik_veri_seti\egitim'

def on_isleme_yap(kare):
    """Görüntüyü MobileNetV2'nin beklediği [-1, 1] aralığına getirir."""
    resim = cv2.resize(kare, GIRIS_BOYUT, interpolation=cv2.INTER_AREA)
    resim = np.float32(resim)
    # MobileNetV2 preprocess_input: (x / 127.5) - 1.0 işlemini yapar
    resim = preprocess_input(resim)
    input_data = np.expand_dims(resim, axis=0)
    return input_data

def modeli_yukle():
    """TFLite modelini yükler ve hazırlar."""
    try:
        interpreter = tf.lite.Interpreter(model_path=MODEL_YOLU)
        interpreter.allocate_tensors()
        return interpreter
    except Exception as e:
        print(f"HATA: Model yüklenemedi. Dosya adının doğru olduğundan emin ol: {e}")
        return None

def tum_siniflari_test_et():
    interpreter = modeli_yukle()
    if interpreter is None:
        return

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    basari_sayaci = 0
    toplam_test = 0

    print("\n" + "="*50)
    print(f"{'BEKLENEN':<18} | {'TAHMİN':<18} | {'DURUM'}")
    print("="*50)

    # Her sınıftan rastgele birer resim seçip test edelim
    for sinif_idx, beklenen_etiket in SINIF_ETIKETLERI.items():
        sinif_yolu = os.path.join(VERI_KLASORU, beklenen_etiket)

        if not os.path.exists(sinif_yolu):
            print(f"Klasör bulunamadı: {beklenen_etiket}")
            continue

        dosyalar = [f for f in os.listdir(sinif_yolu) if f.endswith(('.png', '.jpg'))]
        if not dosyalar:
            continue

        # Her sınıftan 1. resmi alıyoruz
        test_goruntu_yolu = os.path.join(sinif_yolu, dosyalar[0])
        
        # Görüntüyü BGR olarak oku, RGB'ye çevir (Çünkü model RGB eğltildi)
        test_kare_bgr = cv2.imread(test_goruntu_yolu)
        test_kare_rgb = cv2.cvtColor(test_kare_bgr, cv2.COLOR_BGR2RGB)

        # Ön işleme (Resize + Normalize)
        islenmis_kare = on_isleme_yap(test_kare_rgb)

        # TFLite Tahmin
        interpreter.set_tensor(input_details[0]['index'], islenmis_kare)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])

        # Sonucu yorumla
        tahmin_idx = np.argmax(output_data)
        tahmin_etiket = SINIF_ETIKETLERI[tahmin_idx]
        guven = output_data[0][tahmin_idx] * 100

        toplam_test += 1
        dogru_mu = (tahmin_etiket == beklenen_etiket)
        durum = "✅ DOĞRU" if dogru_mu else "❌ YANLIŞ"
        if dogru_mu: basari_sayaci += 1

        print(f"{beklenen_etiket:<18} | {tahmin_etiket:<18} | {durum} ({guven:.1f}%)")

    print("-" * 50)
    basari_orani = (basari_sayaci / toplam_test) * 100 if toplam_test > 0 else 0
    print(f"TEST SONUCU: {basari_sayaci}/{toplam_test} Başarı Oranı: %{basari_orani:.2f}")
    print("=" * 50 + "\n")

if __name__ == '__main__':
    tum_siniflari_test_et()