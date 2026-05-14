import numpy as np
import cv2
import base64

# ─────────────────────────────────────────────
# 📥 Görüntüyü yükle (file veya base64 destekli)
# ─────────────────────────────────────────────
def load_image(file):
    try:
        # 1️⃣ FormData ile gelen file (frontend böyle gönderiyor)
        if hasattr(file, "read"):
            file_bytes = np.frombuffer(file.read(), np.uint8)
            image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            return image

        # 2️⃣ Base64 string gelirse (fallback)
        elif isinstance(file, str):
            if "base64," in file:
                file = file.split("base64,")[1]

            image_bytes = base64.b64decode(file)
            image_array = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
            return image

        else:
            return None

    except Exception as e:
        print("Image load error:", e)
        return None


# ─────────────────────────────────────────────
# 📤 Görüntüyü base64'e çevir (backend → frontend)
# ─────────────────────────────────────────────
def image_to_base64(image):
    try:
        success, buffer = cv2.imencode('.jpg', image)
        if not success:
            return None
        return base64.b64encode(buffer).decode('utf-8')
    except Exception as e:
        print("Base64 conversion error:", e)
        return None