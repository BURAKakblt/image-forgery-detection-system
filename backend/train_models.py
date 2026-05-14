"""
Görüntü Sahteciliği Tespit Modelleri — Eğitim Script'i
CNN ve LSTM modellerini CASIA 2.0 veri seti ile eğitir.

KURULUM:
  1. Kaggle'dan CASIA 2.0 veri setini indir:
     https://www.kaggle.com/datasets/divg07/casia-20-image-tampering-detection-dataset

  2. İndirdiğin klasörü şu yapıya koy:
     backend/
       dataset/
         Au/          ← Orijinal (authentic) görüntüler
         Tp/          ← Sahte (tampered) görüntüler

  3. Eğitimi başlat:
     cd backend
     python train_models.py

  4. Eğitim bitince modeller otomatik olarak backend/models/ klasörüne kaydedilir.
     Sonraki sefer app.py çalıştırınca otomatik yüklenir.

NOTLAR:
  - İlk çalışmada ~10-30 dk sürebilir (GPU yoksa)
  - GPU varsa çok daha hızlı olur
  - Epoch sayısını azaltarak hızlandırabilirsin (default: 20)
"""

import os
import sys
import numpy as np
import cv2
from glob import glob
from sklearn.model_selection import train_test_split
from PIL import Image
import time
import json

# ── PyTorch ──
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    import torchvision.transforms as transforms
    import torchvision.models as models
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("⚠️  PyTorch bulunamadı. 'pip install torch torchvision' ile kur.")

# ── Ayarlar ──
DATASET_DIR = "dataset"
AU_DIR = os.path.join(DATASET_DIR, "Au")
TP_DIR = os.path.join(DATASET_DIR, "Tp")
MODEL_DIR = "models"
IMG_SIZE = 224
LSTM_SIZE = 256
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001
DEVICE = "cuda" if TORCH_AVAILABLE and torch.cuda.is_available() else "mps" if TORCH_AVAILABLE and torch.backends.mps.is_available() else "cpu"


# ─────────────────────────────────────────────
# Veri Seti
# ─────────────────────────────────────────────
def load_dataset_paths():
    """Veri setindeki dosya yollarını ve etiketleri yükle"""

    authentic = []
    tampered = []

    # Orijinal görüntüler
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif"]:
        authentic.extend(glob(os.path.join(AU_DIR, ext)))
        authentic.extend(glob(os.path.join(AU_DIR, ext.upper())))

    # Sahte görüntüler
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif"]:
        tampered.extend(glob(os.path.join(TP_DIR, ext)))
        tampered.extend(glob(os.path.join(TP_DIR, ext.upper())))

    print(f"📁 Orijinal görüntü: {len(authentic)}")
    print(f"📁 Sahte görüntü:    {len(tampered)}")

    if len(authentic) == 0 or len(tampered) == 0:
        print(f"\n❌ Veri seti bulunamadı!")
        print(f"   Beklenen dizin yapısı:")
        print(f"   {AU_DIR}/  ← orijinal görüntüler")
        print(f"   {TP_DIR}/  ← sahte görüntüler")
        print(f"\n   CASIA 2.0'ı Kaggle'dan indir:")
        print(f"   https://www.kaggle.com/datasets/divg07/casia-20-image-tampering-detection-dataset")
        sys.exit(1)

    # Etiketler: 0 = orijinal, 1 = sahte
    paths = authentic + tampered
    labels = [0] * len(authentic) + [1] * len(tampered)

    return paths, labels


class ForgeryDataset(Dataset):
    """CNN için veri seti"""

    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.paths[idx])
        if img is None:
            img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)

        if self.transform:
            img = self.transform(img)

        label = self.labels[idx]
        return img, label


class LSTMDataset(Dataset):
    """LSTM için veri seti — görüntüyü satır sekansına çevirir"""

    def __init__(self, paths, labels):
        self.paths = paths
        self.labels = labels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.paths[idx])
        if img is None:
            img = np.zeros((LSTM_SIZE, LSTM_SIZE), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = cv2.resize(img, (LSTM_SIZE, LSTM_SIZE))

        # Normalize
        sequence = img.astype(np.float32) / 255.0
        tensor = torch.FloatTensor(sequence)  # (256, 256)

        label = self.labels[idx]
        return tensor, label


# ─────────────────────────────────────────────
# CNN Modeli (ResNet18 Transfer Learning)
# ─────────────────────────────────────────────
class CNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # Son katmanı değiştir (2 sınıf: orijinal/sahte)
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2)
        )

        # İlk katmanları dondur (transfer learning)
        for param in list(self.resnet.parameters())[:-20]:
            param.requires_grad = False

    def forward(self, x):
        return self.resnet(x)


# ─────────────────────────────────────────────
# LSTM Modeli
# ─────────────────────────────────────────────
class LSTMModel(nn.Module):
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
            nn.Linear(32, 2)
        )

    def forward(self, x):
        lstm_out, (h_n, _) = self.lstm(x)
        forward_h = h_n[-2]
        backward_h = h_n[-1]
        combined = torch.cat([forward_h, backward_h], dim=1)
        return self.fc(combined)


# ─────────────────────────────────────────────
# Eğitim Fonksiyonları
# ─────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (data, targets) in enumerate(loader):
        data, targets = data.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(data)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        correct += predicted.eq(targets).sum().item()
        total += targets.size(0)

    return total_loss / len(loader), 100.0 * correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, targets in loader:
            data, targets = data.to(device), targets.to(device)
            outputs = model(data)
            loss = criterion(outputs, targets)

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)

    return total_loss / len(loader), 100.0 * correct / total


def train_model(model, train_loader, val_loader, model_name, epochs=EPOCHS):
    """Model eğit ve kaydet"""

    device = torch.device(DEVICE)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    best_val_acc = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    print(f"\n{'='*60}")
    print(f"  {model_name} EĞİTİMİ BAŞLIYOR")
    print(f"  Device: {DEVICE}")
    print(f"  Epochs: {epochs}")
    print(f"{'='*60}\n")

    for epoch in range(epochs):
        t = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - t

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        marker = " ★" if val_acc > best_val_acc else ""
        print(
            f"  Epoch {epoch+1:2d}/{epochs} │ "
            f"Train: {train_acc:.1f}% (loss={train_loss:.4f}) │ "
            f"Val: {val_acc:.1f}% (loss={val_loss:.4f}) │ "
            f"{elapsed:.1f}s{marker}"
        )

        # En iyi modeli kaydet
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = os.path.join(MODEL_DIR, f"{model_name}.pth")
            torch.save({
                "model_state_dict": model.state_dict(),
                "val_acc": val_acc,
                "epoch": epoch + 1,
            }, save_path)

    print(f"\n  ✅ En iyi doğruluk: {best_val_acc:.1f}%")
    print(f"  📁 Model kaydedildi: models/{model_name}.pth")

    # Eğitim geçmişini kaydet
    with open(os.path.join(MODEL_DIR, f"{model_name}_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    return best_val_acc


# ─────────────────────────────────────────────
# ANA FONKSİYON
# ─────────────────────────────────────────────
def main():
    if not TORCH_AVAILABLE:
        print("❌ PyTorch gerekli! pip install torch torchvision")
        sys.exit(1)

    print("=" * 60)
    print("  GÖRÜNTÜ SAHTECİLİĞİ TESPİT — MODEL EĞİTİMİ")
    print("=" * 60)
    print(f"\n  Device: {DEVICE}")
    print(f"  Batch:  {BATCH_SIZE}")
    print(f"  Epoch:  {EPOCHS}")
    print(f"  LR:     {LEARNING_RATE}")

    os.makedirs(MODEL_DIR, exist_ok=True)

    # Veri setini yükle
    print(f"\n📂 Veri seti yükleniyor...")
    paths, labels = load_dataset_paths()

    # Train/Val split
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        paths, labels, test_size=0.2, random_state=42, stratify=labels
    )

    print(f"  Train: {len(train_paths)} ({sum(train_labels)} sahte)")
    print(f"  Val:   {len(val_paths)} ({sum(val_labels)} sahte)")

    # ─── CNN EĞİTİMİ ───
    print(f"\n{'─'*60}")
    print(f"  1/2 — CNN (ResNet18 Transfer Learning)")
    print(f"{'─'*60}")

    cnn_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    cnn_val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    cnn_train_ds = ForgeryDataset(train_paths, train_labels, cnn_transform)
    cnn_val_ds = ForgeryDataset(val_paths, val_labels, cnn_val_transform)

    cnn_train_loader = DataLoader(cnn_train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    cnn_val_loader = DataLoader(cnn_val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    cnn_model = CNNModel()
    cnn_acc = train_model(cnn_model, cnn_train_loader, cnn_val_loader, "cnn_resnet18")

    # ─── LSTM EĞİTİMİ ───
    print(f"\n{'─'*60}")
    print(f"  2/2 — Bi-LSTM")
    print(f"{'─'*60}")

    lstm_train_ds = LSTMDataset(train_paths, train_labels)
    lstm_val_ds = LSTMDataset(val_paths, val_labels)

    lstm_train_loader = DataLoader(lstm_train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    lstm_val_loader = DataLoader(lstm_val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    lstm_model = LSTMModel(input_size=LSTM_SIZE, hidden_size=64, num_layers=2)
    lstm_acc = train_model(lstm_model, lstm_train_loader, lstm_val_loader, "lstm_bilstm")

    # ─── SONUÇ ───
    print(f"\n{'='*60}")
    print(f"  EĞİTİM TAMAMLANDI!")
    print(f"{'='*60}")
    print(f"  CNN  doğruluğu: {cnn_acc:.1f}%")
    print(f"  LSTM doğruluğu: {lstm_acc:.1f}%")
    print(f"\n  Modeller: backend/models/")
    print(f"    - cnn_resnet18.pth")
    print(f"    - lstm_bilstm.pth")
    print(f"\n  Şimdi 'python app.py' çalıştır — modeller otomatik yüklenir.")
    print()


if __name__ == "__main__":
    main()