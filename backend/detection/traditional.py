"""
Geleneksel Görüntü Sahteciliği Tespit Algoritmaları
SIFT, SURF, AKAZE, ORB ve ELA implementasyonları
"""

import cv2
import numpy as np
from io import BytesIO
from PIL import Image


class TraditionalDetector:
    def __init__(self):
        self.min_match_count = 10

    def detect(self, image: np.ndarray, algorithms: list) -> dict:
        results = {}

        for algo in algorithms:
            try:
                if algo == "sift":
                    results["sift"] = self._sift_detection(image)
                elif algo == "surf":
                    results["surf"] = self._surf_detection(image)
                elif algo == "akaze":
                    results["akaze"] = self._akaze_detection(image)
                elif algo == "orb":
                    results["orb"] = self._orb_detection(image)
                elif algo == "ela":
                    results["ela"] = self._ela_detection(image)
            except Exception as e:
                results[algo] = {
                    "algorithm": algo.upper(),
                    "error": str(e),
                    "forgery_probability": 0.0,
                }

        return results

    def compare_images(self, original: np.ndarray, suspect: np.ndarray) -> dict:
        return self._match_features(original, suspect, method="sift")

    def create_visualization(self, image: np.ndarray, results: dict) -> np.ndarray:
        h, w = image.shape[:2]
        vis = image.copy()

        ela_result = results.get("ela", {})
        ela_map = ela_result.get("ela_map_array") if isinstance(ela_result, dict) else None

        if ela_map is not None:
            try:
                ela_map = np.array(ela_map, dtype=np.uint8)

                if ela_map.size > 0:
                    thumb_h = max(1, h // 4)
                    thumb_w = max(1, w // 4)

                    ela_thumb = cv2.resize(ela_map, (thumb_w, thumb_h))
                    ela_thumb_color = cv2.applyColorMap(ela_thumb, cv2.COLORMAP_HOT)

                    if ela_thumb_color.shape[:2] == vis[0:thumb_h, w - thumb_w:w].shape[:2]:
                        vis[0:thumb_h, w - thumb_w:w] = ela_thumb_color

                    cv2.putText(
                        vis,
                        "ELA Map",
                        (w - thumb_w + 5, 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1,
                    )

            except Exception as e:
                print("ELA visualization error:", e)

        forgery_scores = [
            r.get("forgery_probability", 0)
            for r in results.values()
            if isinstance(r, dict) and "forgery_probability" in r
        ]

        if forgery_scores:
            overall = float(np.mean(forgery_scores))
            label = f"{'FORGED' if overall > 0.5 else 'AUTHENTIC'} ({overall:.1%})"
            color = (0, 0, 220) if overall > 0.5 else (0, 200, 0)

            cv2.putText(
                vis,
                label,
                (10, h - 15),
                cv2.FONT_HERSHEY_DUPLEX,
                0.8,
                color,
                2,
            )

        return vis

    def _match_features(self, img1: np.ndarray, img2: np.ndarray, method: str) -> dict:
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY) if len(img1.shape) == 3 else img1
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY) if len(img2.shape) == 3 else img2

        detector = self._create_detector(method)

        if detector is None:
            return {
                "error": f"{method} detector could not be created",
                "forgery_probability": 0.0,
            }

        kp1, des1 = detector.detectAndCompute(gray1, None)
        kp2, des2 = detector.detectAndCompute(gray2, None)

        if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:
            return {
                "forgery_probability": 0.1,
                "keypoints_1": len(kp1) if kp1 else 0,
                "keypoints_2": len(kp2) if kp2 else 0,
                "good_matches": 0,
                "description": "Insufficient keypoints for matching",
            }

        good_matches, total_matches = self._find_good_matches(des1, des2, method)
        forgery_prob = self._calc_forgery_probability(good_matches, len(kp1), len(kp2))

        return {
            "forgery_probability": float(forgery_prob),
            "keypoints_1": len(kp1),
            "keypoints_2": len(kp2),
            "total_matches": total_matches,
            "good_matches": good_matches,
            "match_ratio": float(good_matches / max(total_matches, 1)),
            "description": self._interpret_result(forgery_prob, good_matches),
        }

    def _create_detector(self, method: str):
        """Dedektör oluştur. SURF patentli ise AKAZE fallback kullan."""
        try:
            if method == "sift":
                return cv2.SIFT_create()

            if method == "surf":
                # Önce gerçek SURF'u dene
                if hasattr(cv2, "xfeatures2d"):
                    try:
                        return cv2.xfeatures2d.SURF_create(400)
                    except Exception:
                        pass
                # SURF yoksa AKAZE fallback
                print("[SURF] Patentli, AKAZE fallback kullanılıyor")
                return cv2.AKAZE_create()

            if method == "akaze":
                return cv2.AKAZE_create()

            if method == "orb":
                return cv2.ORB_create(nfeatures=5000)

        except Exception as e:
            print(f"{method} detector error:", e)

        return None

    def _find_good_matches(self, des1, des2, method: str):
        # SURF fallback olarak AKAZE kullanıyorsa HAMMING norm kullan
        is_binary = method in ("orb", "akaze", "surf")

        # Descriptor tipini kontrol et — binary mi float mı
        if des1.dtype == np.uint8:
            norm = cv2.NORM_HAMMING
        else:
            norm = cv2.NORM_L2
            des1 = des1.astype(np.float32)
            des2 = des2.astype(np.float32)

        bf = cv2.BFMatcher(norm, crossCheck=False)
        matches = bf.knnMatch(des1, des2, k=2)

        good = []
        for pair in matches:
            if len(pair) == 2:
                m, n = pair
                if m.distance < 0.75 * n.distance:
                    good.append(m)

        return len(good), len(matches)

    def _copy_move_detect(self, image: np.ndarray, method: str) -> dict:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

        detector = self._create_detector(method)

        if detector is None:
            return {
                "algorithm": method.upper(),
                "error": f"{method} unavailable",
                "forgery_probability": 0.0,
            }

        kp, des = detector.detectAndCompute(gray, None)

        if des is None or kp is None or len(kp) < self.min_match_count:
            return {
                "forgery_probability": 0.1,
                "keypoints": len(kp) if kp else 0,
                "suspicious_regions": 0,
                "description": "Not enough keypoints detected",
            }

        # Descriptor tipine göre norm seç
        if des.dtype == np.uint8:
            norm = cv2.NORM_HAMMING
            des_f = des
        else:
            norm = cv2.NORM_L2
            des_f = des.astype(np.float32)

        bf = cv2.BFMatcher(norm, crossCheck=False)
        matches = bf.knnMatch(des_f, des_f, k=3)

        suspicious = 0

        # Descriptor tipine göre eşik belirle
        if des.dtype == np.uint8:
            # Binary descriptor (ORB, AKAZE) — Hamming distance
            desc_threshold = 70
        else:
            # Float descriptor (SIFT, SURF) — L2 distance
            desc_threshold = 180

        for m_list in matches:
            if len(m_list) >= 3:
                # m_list[0] = kendisiyle eşleşme (skip)
                # m_list[1] = en yakın farklı nokta
                # m_list[2] = 2. en yakın farklı nokta
                best = m_list[1]
                second = m_list[2]

                pt1 = kp[best.queryIdx].pt
                pt2 = kp[best.trainIdx].pt

                dist = np.sqrt((pt1[0] - pt2[0]) ** 2 + (pt1[1] - pt2[1]) ** 2)

                # Uzaktaki bir noktayla iyi eşleşme + Lowe's ratio test
                if (dist > 30
                        and best.distance < desc_threshold
                        and best.distance < 0.8 * second.distance):
                    suspicious += 1

        forgery_prob = self._calc_forgery_probability(suspicious, len(kp), len(kp))

        return {
            "forgery_probability": float(forgery_prob),
            "keypoints": len(kp),
            "suspicious_regions": suspicious,
            "description": self._interpret_result(forgery_prob, suspicious),
        }

    def _sift_detection(self, image: np.ndarray) -> dict:
        result = self._copy_move_detect(image, "sift")
        result["algorithm"] = "SIFT"
        result["full_name"] = "Scale-Invariant Feature Transform"
        return result

    def _surf_detection(self, image: np.ndarray) -> dict:
        result = self._copy_move_detect(image, "surf")
        result["algorithm"] = "SURF"
        result["full_name"] = "Speeded-Up Robust Features"

        if not hasattr(cv2, "xfeatures2d"):
            result["note"] = "SURF patentli; AKAZE fallback kullanıldı"

        return result

    def _akaze_detection(self, image: np.ndarray) -> dict:
        result = self._copy_move_detect(image, "akaze")
        result["algorithm"] = "AKAZE"
        result["full_name"] = "Accelerated-KAZE"
        return result

    def _orb_detection(self, image: np.ndarray) -> dict:
        result = self._copy_move_detect(image, "orb")
        result["algorithm"] = "ORB"
        result["full_name"] = "Oriented FAST and Rotated BRIEF"
        return result

    def _ela_detection(self, image: np.ndarray) -> dict:
        try:
            pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

            buffer = BytesIO()
            pil_img.save(buffer, format="JPEG", quality=90)
            buffer.seek(0)

            recompressed = Image.open(buffer)

            original_arr = np.array(pil_img).astype(np.float32)
            recompressed_arr = np.array(recompressed).astype(np.float32)

            ela_arr = np.abs(original_arr - recompressed_arr)

            ela_gray = cv2.cvtColor(ela_arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
            ela_norm = cv2.normalize(ela_gray, None, 0, 255, cv2.NORM_MINMAX)

            threshold = np.percentile(ela_norm, 90)
            high_ela_mask = ela_norm > threshold
            high_ela_ratio = float(np.sum(high_ela_mask) / high_ela_mask.size)

            block_size = 8
            block_stds = []

            for y in range(0, ela_norm.shape[0] - block_size, block_size):
                for x in range(0, ela_norm.shape[1] - block_size, block_size):
                    block = ela_norm[y:y + block_size, x:x + block_size]
                    block_stds.append(float(np.std(block)))

            std_variance = float(np.std(block_stds)) if block_stds else 0.0
            mean_ela = float(np.mean(ela_norm))

            forgery_prob = min(
                1.0,
                (mean_ela / 50.0) * 0.5 + (std_variance / 30.0) * 0.5,
            )

            # ELA haritasını küçült — JSON payload'u azalt
            ela_small = cv2.resize(ela_norm, (128, 128))

            return {
                "algorithm": "ELA",
                "full_name": "Error Level Analysis",
                "forgery_probability": float(forgery_prob),
                "mean_ela_value": mean_ela,
                "std_variance": std_variance,
                "high_ela_pixel_ratio": high_ela_ratio,
                "ela_map_array": ela_small.tolist(),
                "description": self._interpret_result(
                    forgery_prob,
                    int(high_ela_ratio * 100),
                ),
            }

        except Exception as e:
            return {
                "algorithm": "ELA",
                "error": str(e),
                "forgery_probability": 0.0,
            }

    def _calc_forgery_probability(self, good_matches: int, kp1: int, kp2: int) -> float:
        if good_matches == 0:
            return 0.05

        total_kp = max(kp1, kp2, 1)
        ratio = good_matches / total_kp

        # Ratio bazlı skor (sigmoid, merkez %3'te)
        ratio_score = 1 / (1 + np.exp(-15 * (ratio - 0.03)))

        # Mutlak sayı bazlı skor (20+ şüpheli bölge → ciddi)
        abs_score = 1 / (1 + np.exp(-0.25 * (good_matches - 20)))

        # İkisinin ağırlıklı ortalaması
        prob = ratio_score * 0.5 + abs_score * 0.5

        return float(min(max(prob, 0.05), 0.95))

    def _interpret_result(self, prob: float, matches: int) -> str:
        if prob > 0.75:
            return f"HIGH probability of forgery detected ({matches} suspicious regions)"
        if prob > 0.50:
            return f"MODERATE probability of forgery ({matches} suspicious regions)"
        if prob > 0.25:
            return f"LOW probability of forgery ({matches} suspicious regions)"

        return "Image appears to be authentic"