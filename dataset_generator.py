import numpy as np
import cv2
import os
import random

# ==========================
# AYARLAR
# ==========================
IMG_SIZE = 224
OUT_DIR = "./sentetik_veri_seti/egitim"

SHAPES = ["Kare", "Ucgen"]
COLORS = {
    "Kirmizi": (45, 45, 225),
    "Mavi": (225, 50, 50),
    "Sari": (40, 225, 225)
}

COUNT_PER_CLASS = 600

# ==========================
# GERÇEKÇİ ARKA PLAN OLUŞTURMA
# ==========================
def generate_realistic_background():
    r = random.randint(150, 230)
    g = random.randint(150, 230)
    b = random.randint(150, 230)
    bg = np.full((IMG_SIZE, IMG_SIZE, 3), (b, g, r), dtype=np.uint8)

    texture = np.random.randint(-20, 20, (IMG_SIZE, IMG_SIZE), dtype=np.int16)
    texture = cv2.GaussianBlur(texture, (15, 15), 0)
    bg = np.clip(bg + texture[..., None], 0, 255).astype(np.uint8)

    # Işık Patlaması (Düzeltilmiş Kısım)
    if random.random() < 0.4:
        glare_center = (random.randint(0, IMG_SIZE), random.randint(0, IMG_SIZE))
        glare_mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
        cv2.circle(glare_mask, glare_center, random.randint(50, 150), 255, -1)
        glare_mask = cv2.GaussianBlur(glare_mask, (101, 101), 0)
        glare_3ch = cv2.merge([glare_mask, glare_mask, glare_mask])
        bg = cv2.addWeighted(bg, 1.0, glare_3ch, 0.2, 0)

    if random.random() < 0.2:
        mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
        cv2.circle(mask, (IMG_SIZE // 2, IMG_SIZE // 2), int(IMG_SIZE * 0.8), (1,), -1)
        mask = cv2.GaussianBlur(mask, (101, 101), 0)
        bg = (bg * mask[..., None]).astype(np.uint8)

    return bg

# ==========================
# ŞEKİL ÇİZME
# ==========================
def draw_shape(img, shape, color):
    cx = random.randint(60, IMG_SIZE - 60)
    cy = random.randint(60, IMG_SIZE - 60)
    size = random.randint(30, 60)
    angle = random.randint(0, 360)

    overlay = img.copy()
    c_variation = [int(np.clip(c + random.randint(-30, 30), 0, 255)) for c in color]
    
    if shape == "Kare":
        pts = np.array([[-size, -size], [size, -size], [size, size], [-size, size]], dtype=np.float32)
    elif shape == "Ucgen":
        pts = np.array([[0, -size], [-size, size], [size, size]], dtype=np.float32)

    M = cv2.getRotationMatrix2D((0, 0), angle, 1.0)
    rotated = np.dot(pts, M[:, :2].T) + np.array([cx, cy])
    
    cv2.fillPoly(overlay, [rotated.astype(np.int32)], c_variation)
    img = cv2.addWeighted(overlay, 0.95, img, 0.05, 0)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    
    return img

# ==========================
# BOZULMALAR
# ==========================
def apply_distortions(img):
    if random.random() < 0.3:
        kernel_size = 5
        kernel_v = np.zeros((kernel_size, kernel_size))
        kernel_v[:, int((kernel_size - 1)/2)] = np.ones(kernel_size)
        kernel_v /= kernel_size
        img = cv2.filter2D(img, -1, kernel_v)

    if random.random() < 0.5:
        h, w = img.shape[:2]
        shift = random.randint(10, 30)
        pts1 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
        pts2 = np.float32([
            [random.randint(0, shift), random.randint(0, shift)],
            [w - random.randint(0, shift), random.randint(0, shift)],
            [random.randint(0, shift), h - random.randint(0, shift)],
            [w - random.randint(0, shift), h - random.randint(0, shift)]
        ])
        M = cv2.getPerspectiveTransform(pts1, pts2)
        img = cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    
    noise = np.random.normal(0, random.randint(5, 12), (IMG_SIZE, IMG_SIZE, 3))
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    
    return img

# ==========================
# ANA ÜRETİM
# ==========================
def generate_dataset(count):
    if not os.path.exists(OUT_DIR):
        os.makedirs(OUT_DIR)

    for renk_adi, renk_val in COLORS.items():
        for sekil in SHAPES:
            cls_name = f"{renk_adi}_{sekil}"
            out_path = os.path.join(OUT_DIR, cls_name)
            os.makedirs(out_path, exist_ok=True)
            print(f"Üretiliyor: {cls_name}")

            for i in range(count):
                img = generate_realistic_background()
                img = draw_shape(img, sekil, renk_val)
                img = apply_distortions(img)
                cv2.imwrite(os.path.join(out_path, f"{i}.jpg"), img)

    print("\n✔ VERİ SETİ HATASIZ OLUŞTURULDU ✔")

if __name__ == "__main__":
    generate_dataset(COUNT_PER_CLASS)