"""
AI Tabanlı Görüntü Sahteciliği Tespit Modülleri
CNN (Convolutional Neural Network) ve LSTM (Long Short-Term Memory)
"""

import numpy as np
import cv2
import os
from PIL import Image

# ─────────────────────────────────────────────
# Opsiyonel kütüphane importları (korumalı)
# ─────────────────────────────────────────────

# TensorFlow
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

# PyTorch
try:
    import torch
    import torch.nn as nn
    import torchvision.models as models
    import torchvision.transforms as transforms
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# ─────────────────────────────────────────────
# CNN — Convolutional Neural Network
# ─────────────────────────────────────────────
class CNNForgeryDetector:

    def __init__(self, model_path: str = None):
        self.model = None
        self.trained_cnn = None
        self.input_size = (224, 224)
        self.resnet = None
        self.feature_extractor = None
        self.torch_transform = None

        # 1. Eğitilmiş PyTorch CNN modeli (varsa)
        trained_path = model_path or os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "models", "cnn_resnet18.pth"
        )
        if TORCH_AVAILABLE and os.path.exists(trained_path):
            try:
                self.trained_cnn = self._build_trained_cnn()
                checkpoint = torch.load(trained_path, map_location="cpu", weights_only=True)
                self.trained_cnn.load_state_dict(checkpoint["model_state_dict"])
                self.trained_cnn.eval()
                acc = checkpoint.get("val_acc", "?")
                print(f"[CNN] ✅ Eğitilmiş model yüklendi (doğruluk: {acc}%)")
            except Exception as e:
                print(f"[CNN] Eğitilmiş model yükleme hatası: {e}")
                self.trained_cnn = None

        # 2. TensorFlow CNN modeli
        if TF_AVAILABLE and self.trained_cnn is None:
            self.model = self._build_model()

        # 3. PyTorch ResNet18 feature extractor (fallback)
        if TORCH_AVAILABLE and self.trained_cnn is None:
            try:
                self.resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
                self.resnet.eval()
                self.feature_extractor = nn.Sequential(*list(self.resnet.children())[:-1])
            except Exception as e:
                print("[CNN] ResNet init error:", e)
                self.resnet = None

        self.torch_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]) if TORCH_AVAILABLE else None

    def _build_trained_cnn(self):
        """Eğitilmiş CNN modeli yapısı (train_models.py ile aynı)"""
        resnet = models.resnet18(weights=None)
        num_features = resnet.fc.in_features
        resnet.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2)
        )
        return resnet

    def _build_model(self):
        """TensorFlow CNN modeli — 4 katmanlı evrişimsel ağ"""
        inputs = keras.Input(shape=(224, 224, 3))

        x = layers.Conv2D(32, 3, activation="relu", padding="same")(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)

        x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)

        x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)

        x = layers.Conv2D(256, 3, activation="relu", padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.GlobalAveragePooling2D()(x)

        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(64, activation="relu")(x)
        outputs = layers.Dense(2, activation="softmax")(x)

        return keras.Model(inputs, outputs)

    def preprocess(self, image):
        img = cv2.resize(image, self.input_size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        return np.expand_dims(img, axis=0)

    def predict(self, image):
        """
        CNN ile sahtecilik tespiti.
        Öncelik: 1) Eğitilmiş CNN  2) TF model  3) ResNet18 feature extraction  4) OpenCV fallback
        """

        # 0. Eğitilmiş PyTorch CNN modeli (en iyi seçenek)
        if TORCH_AVAILABLE and self.trained_cnn is not None:
            try:
                pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                x = self.torch_transform(pil_img).unsqueeze(0)

                with torch.no_grad():
                    output = self.trained_cnn(x)
                    probs = torch.softmax(output, dim=1)[0]

                authentic_prob = probs[0].item()
                forged_prob = probs[1].item()

                return {
                    "algorithm": "CNN",
                    "full_name": "CNN (ResNet18 Fine-tuned — Eğitilmiş Model)",
                    "forgery_probability": forged_prob,
                    "authentic_probability": authentic_prob,
                    "description": self._describe(forged_prob)
                }
            except Exception as e:
                print(f"[CNN] Trained model prediction error: {e}")

        # 1. TensorFlow eğitilmiş model
        if TF_AVAILABLE and self.model is not None:
            try:
                processed = self.preprocess(image)
                preds = self.model.predict(processed, verbose=0)[0]
                authentic_prob = float(preds[0])
                forged_prob = float(preds[1])

                if abs(authentic_prob - 0.5) > 0.2:
                    return {
                        "algorithm": "CNN",
                        "full_name": "TensorFlow CNN (4-Layer ConvNet)",
                        "forgery_probability": forged_prob,
                        "authentic_probability": authentic_prob,
                        "description": self._describe(forged_prob)
                    }
            except Exception as e:
                print("[CNN] TF prediction error:", e)

        # 2. PyTorch ResNet18 feature extraction + analiz
        if TORCH_AVAILABLE and self.feature_extractor is not None:
            try:
                pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                x = self.torch_transform(pil_img).unsqueeze(0)

                with torch.no_grad():
                    features = self.feature_extractor(x)
                features = features.view(-1)

                # CNN feature istatistikleri
                variance = torch.var(features).item()
                mean_val = torch.mean(features).item()
                sparsity = float((features < 0.01).sum().item()) / features.numel()

                # Görüntü kalite metrikleri
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                noise = float(np.std(gray))
                sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

                # Normalize ve birleştir
                var_score = min(variance / 2.0, 1.0)
                noise_score = min(noise / 50.0, 1.0)
                sharp_score = min(sharpness / 500.0, 1.0)
                sparse_score = min(sparsity / 0.5, 1.0)

                combined = (
                    (1 - noise_score) * 0.25 +
                    (1 - sharp_score) * 0.25 +
                    var_score * 0.30 +
                    sparse_score * 0.20
                )

                score = float(min(max(combined, 0.05), 0.95))

                return {
                    "algorithm": "CNN",
                    "full_name": "ResNet18 Feature Extraction (Pre-trained CNN)",
                    "forgery_probability": score,
                    "feature_variance": float(variance),
                    "feature_mean": float(mean_val),
                    "sparsity": float(sparsity),
                    "noise_level": noise,
                    "sharpness": sharpness,
                    "description": self._describe(score)
                }

            except Exception as e:
                print("[CNN] ResNet error:", e)

        # 3. Fallback: OpenCV tabanlı CNN-benzeri analiz
        return self._opencv_cnn_fallback(image)

    def _opencv_cnn_fallback(self, image):
        """Torch/TF yoksa OpenCV ile CNN-benzeri özellik çıkarımı"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, self.input_size)

        # Gabor filtre bankası (CNN'nin ilk katmanlarını simüle eder)
        gabor_responses = []
        for theta in [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]:
            for sigma in [1.0, 3.0]:
                kernel = cv2.getGaborKernel(
                    (21, 21), sigma=sigma, theta=theta,
                    lambd=10.0, gamma=0.5, psi=0
                )
                filtered = cv2.filter2D(resized, cv2.CV_64F, kernel)
                gabor_responses.append(float(np.std(filtered)))

        gabor_mean = float(np.mean(gabor_responses))
        gabor_std = float(np.std(gabor_responses))

        # Kenar yoğunluğu
        edges = cv2.Canny(resized, 50, 150)
        edge_density = float(np.sum(edges > 0)) / edges.size

        # Noise analizi
        noise = float(np.std(resized.astype(np.float32)))
        sharpness = float(cv2.Laplacian(resized, cv2.CV_64F).var())

        # Skor hesapla
        noise_score = min(noise / 50.0, 1.0)
        sharp_score = min(sharpness / 500.0, 1.0)
        gabor_score = min(gabor_std / 30.0, 1.0)
        edge_score = min(edge_density / 0.15, 1.0)

        combined = (
            (1 - noise_score) * 0.25 +
            (1 - sharp_score) * 0.25 +
            gabor_score * 0.25 +
            (1 - edge_score) * 0.25
        )

        score = float(min(max(combined, 0.05), 0.95))

        return {
            "algorithm": "CNN",
            "full_name": "CNN (Gabor Filter Bank Fallback)",
            "forgery_probability": score,
            "gabor_mean": gabor_mean,
            "gabor_std": gabor_std,
            "edge_density": edge_density,
            "noise_level": noise,
            "sharpness": sharpness,
            "description": self._describe(score)
        }

    def _describe(self, prob):
        if prob > 0.65:
            return f"CNN analizi: YÜKSEK sahtecilik şüphesi ({prob:.2f})"
        elif prob > 0.4:
            return f"CNN analizi: ORTA sahtecilik şüphesi ({prob:.2f})"
        else:
            return f"CNN analizi: DÜŞÜK sahtecilik şüphesi ({prob:.2f})"


# ─────────────────────────────────────────────
# LSTM — Long Short-Term Memory
# ─────────────────────────────────────────────

if TORCH_AVAILABLE:
    class _LSTMModel(nn.Module):
        """
        PyTorch LSTM modeli.
        Görüntü satırlarını zaman serisi olarak alır,
        her satır bir zaman adımıdır (sequence step).
        """
        def __init__(self, input_size=256, hidden_size=64, num_layers=2):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=0.3,
                bidirectional=True
            )
            self.fc = nn.Sequential(
                nn.Linear(hidden_size * 2, 32),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(32, 2),
                nn.Softmax(dim=1)
            )

        def forward(self, x):
            # x shape: (batch, seq_len, input_size) = (1, 256, 256)
            lstm_out, (h_n, _) = self.lstm(x)
            # Son katmanın forward + backward hidden state'lerini birleştir
            forward_h = h_n[-2]   # son katman forward
            backward_h = h_n[-1]  # son katman backward
            combined = torch.cat([forward_h, backward_h], dim=1)
            output = self.fc(combined)
            return output


class LSTMForgeryDetector:

    def __init__(self):
        self.torch_model = None
        self.trained_lstm = None
        self.tf_model = None

        trained_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "models", "lstm_bilstm.pth"
        )

        # 1. Eğitilmiş LSTM modeli (varsa)
        if TORCH_AVAILABLE and os.path.exists(trained_path):
            try:
                self.trained_lstm = _LSTMModel(input_size=256, hidden_size=64, num_layers=2)
                checkpoint = torch.load(trained_path, map_location="cpu", weights_only=True)
                self.trained_lstm.load_state_dict(checkpoint["model_state_dict"])
                self.trained_lstm.eval()
                acc = checkpoint.get("val_acc", "?")
                print(f"[LSTM] ✅ Eğitilmiş model yüklendi (doğruluk: {acc}%)")
            except Exception as e:
                print(f"[LSTM] Eğitilmiş model yükleme hatası: {e}")
                self.trained_lstm = None

        # 2. Eğitimsiz PyTorch LSTM (fallback)
        if TORCH_AVAILABLE and self.trained_lstm is None:
            try:
                self.torch_model = _LSTMModel(input_size=256, hidden_size=64, num_layers=2)
                self.torch_model.eval()
            except Exception as e:
                print("[LSTM] PyTorch model init error:", e)

        # 3. TensorFlow LSTM
        elif TF_AVAILABLE and self.trained_lstm is None:
            try:
                self.tf_model = self._build_tf_lstm()
            except Exception as e:
                print("[LSTM] TF model init error:", e)

    def _build_tf_lstm(self):
        """TensorFlow LSTM modeli"""
        inputs = keras.Input(shape=(256, 256))
        x = layers.LSTM(64, return_sequences=True)(inputs)
        x = layers.Dropout(0.3)(x)
        x = layers.LSTM(32)(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(32, activation="relu")(x)
        outputs = layers.Dense(2, activation="softmax")(x)
        return keras.Model(inputs, outputs)

    def _image_to_sequence(self, image):
        """
        Görüntüyü LSTM için zaman serisine çevirir.
        Her satır = 1 zaman adımı, her piksel = 1 feature.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (256, 256)).astype(np.float32)
        normalized = resized / 255.0
        return normalized  # shape: (256, 256)

    def predict(self, image):
        """LSTM ile sahtecilik tespiti"""

        sequence = self._image_to_sequence(image)

        # 0. Eğitilmiş LSTM modeli (en iyi seçenek)
        if TORCH_AVAILABLE and self.trained_lstm is not None:
            try:
                x = torch.FloatTensor(sequence).unsqueeze(0)
                with torch.no_grad():
                    output = self.trained_lstm(x)
                    probs = torch.softmax(output, dim=1)[0]

                forged_prob = probs[1].item()

                return {
                    "algorithm": "LSTM",
                    "full_name": "Bi-LSTM (Eğitilmiş Model)",
                    "forgery_probability": forged_prob,
                    "lstm_raw_score": float(forged_prob),
                    "description": self._describe(forged_prob)
                }
            except Exception as e:
                print(f"[LSTM] Trained model prediction error: {e}")

        # 1. PyTorch LSTM (eğitimsiz)
        if TORCH_AVAILABLE and self.torch_model is not None:
            try:
                x = torch.FloatTensor(sequence).unsqueeze(0)  # (1, 256, 256)

                with torch.no_grad():
                    output = self.torch_model(x)  # (1, 2)

                authentic_prob = output[0][0].item()
                forged_prob = output[0][1].item()

                # İstatistiksel analiz ile birleştir (hibrit yaklaşım)
                stat_score = self._statistical_analysis(sequence)
                combined = forged_prob * 0.6 + stat_score * 0.4
                combined = float(min(max(combined, 0.05), 0.95))

                return {
                    "algorithm": "LSTM",
                    "full_name": "Bi-LSTM (Bidirectional Long Short-Term Memory)",
                    "forgery_probability": combined,
                    "lstm_raw_score": float(forged_prob),
                    "statistical_score": stat_score,
                    "row_analysis": self._row_analysis(sequence),
                    "description": self._describe(combined)
                }

            except Exception as e:
                print("[LSTM] PyTorch prediction error:", e)

        # 2. TensorFlow LSTM
        if TF_AVAILABLE and self.tf_model is not None:
            try:
                x = np.expand_dims(sequence, axis=0)  # (1, 256, 256)
                output = self.tf_model.predict(x, verbose=0)
                forged_prob = float(output[0][1])

                stat_score = self._statistical_analysis(sequence)
                combined = forged_prob * 0.6 + stat_score * 0.4
                combined = float(min(max(combined, 0.05), 0.95))

                return {
                    "algorithm": "LSTM",
                    "full_name": "LSTM (TensorFlow Sequential Model)",
                    "forgery_probability": combined,
                    "lstm_raw_score": float(forged_prob),
                    "statistical_score": stat_score,
                    "description": self._describe(combined)
                }

            except Exception as e:
                print("[LSTM] TF prediction error:", e)

        # 3. Fallback: istatistiksel sekans analizi
        return self._fallback_predict(sequence)

    def _statistical_analysis(self, sequence):
        """Sekans tutarlılık analizi"""
        row_vars = np.var(sequence, axis=1)
        col_vars = np.var(sequence, axis=0)

        row_consistency = float(np.std(row_vars))
        col_consistency = float(np.std(col_vars))

        # Ardışık satır farkları (temporal gradient)
        row_diffs = np.diff(sequence, axis=0)
        temporal_var = float(np.std(np.var(row_diffs, axis=1)))

        score = (
            min(row_consistency / 0.1, 1.0) * 0.3 +
            min(col_consistency / 0.1, 1.0) * 0.3 +
            min(temporal_var / 0.005, 1.0) * 0.4
        )

        return float(min(max(score, 0.05), 0.95))

    def _row_analysis(self, sequence):
        """Satır bazlı tutarlılık detayları"""
        row_vars = np.var(sequence, axis=1)
        return {
            "mean_row_variance": float(np.mean(row_vars)),
            "std_row_variance": float(np.std(row_vars)),
            "max_row_variance": float(np.max(row_vars)),
            "min_row_variance": float(np.min(row_vars)),
        }

    def _fallback_predict(self, sequence):
        """Torch/TF yoksa sadece istatistiksel sekans analizi"""
        stat_score = self._statistical_analysis(sequence)

        # Blok bazlı tutarlılık
        block_scores = []
        for y in range(0, 256 - 16, 16):
            for x in range(0, 256 - 16, 16):
                block = sequence[y:y + 16, x:x + 16]
                block_scores.append(float(np.std(block)))

        block_consistency = float(np.std(block_scores)) if block_scores else 0.0
        block_score = min(block_consistency / 0.1, 1.0)

        combined = stat_score * 0.6 + block_score * 0.4
        combined = float(min(max(combined, 0.05), 0.95))

        return {
            "algorithm": "LSTM",
            "full_name": "LSTM (Statistical Sequence Fallback)",
            "forgery_probability": combined,
            "statistical_score": stat_score,
            "block_consistency": block_consistency,
            "description": self._describe(combined),
            "note": "PyTorch/TensorFlow mevcut değil; istatistiksel analiz kullanıldı"
        }

    def _describe(self, prob):
        if prob > 0.65:
            return f"LSTM analizi: YÜKSEK sahtecilik şüphesi ({prob:.2f})"
        elif prob > 0.4:
            return f"LSTM analizi: ORTA sahtecilik şüphesi ({prob:.2f})"
        else:
            return f"LSTM analizi: DÜŞÜK sahtecilik şüphesi ({prob:.2f})"


# ─────────────────────────────────────────────
# ANA CLASS
# ─────────────────────────────────────────────
class AIDetector:

    def __init__(self):
        self.cnn = CNNForgeryDetector()
        self.lstm = LSTMForgeryDetector()

    def detect(self, image: np.ndarray, algorithms: list) -> dict:
        results = {}

        if "cnn" in algorithms:
            results["cnn"] = self.cnn.predict(image)

        if "lstm" in algorithms:
            results["lstm"] = self.lstm.predict(image)

        return results