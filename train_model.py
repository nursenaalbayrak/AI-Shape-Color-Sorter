import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
import matplotlib.pyplot as plt

# 1. AYARLAR
IMG_SIZE = 224
BATCH_SIZE = 32 # CPU'yu yormamak için ideal
DATA_DIR = "./sentetik_veri_seti/egitim"

# 2. VERİ YÜKLEME VE NORMALİZASYON
# MobileNetV2 girdileri [-1, 1] arasında bekler, preprocess_input bunu yapar
datagen = ImageDataGenerator(
    rescale=1./255, 
    validation_split=0.2 # %20 test için ayırıyoruz
)

train_gen = datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_gen = datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

# 3. TRANSFER LEARNING: Hazır Model Kurulumu
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_model.trainable = False # Hazır ağırlıkları dondur (CPU için çok hızlandırır)

# Yeni "kafa" kısmını ekliyoruz (Senin 6 sınıfın için: Kirmizi_Kare, Mavi_Ucgen vb.)
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
predictions = Dense(train_gen.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 4. EĞİTİM (CPU üzerinde yaklaşık 5-10 dk sürer)
print("\n--- Eğitim Başlıyor ---")
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=5 # Sentetik veri çok net olduğu için 5 epoch yeterli olacaktır
)

# 5. MODELİ KAYDET
model.save("sekil_modeli.h5")
print("\n✔ Model 'sekil_modeli.h5' adıyla kaydedildi.")

# TFLite Dönüştürücü
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open('sekil_modeli.tflite', 'wb') as f:
    f.write(tflite_model)
print("✔ Raspberry Pi için optimize edilmiş .tflite dosyası hazır!")