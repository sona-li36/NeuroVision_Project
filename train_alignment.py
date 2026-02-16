import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import random_split, DataLoader
from tqdm import tqdm
import clip
import os
import time
import pandas as pd
import matplotlib.pyplot as plt

# Local imports - Ensure these files exist in your folder
from model_architecture import NeuroVisionDualStream
from dataset_loader import get_dataloader, NeuroVisionDataset

# --- DIRECTORY SETUP ---
RESULTS_DIR = "training_results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# --- CONFIGURATION ---
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
EPOCHS = 100 
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
SAVE_PATH = os.path.join(RESULTS_DIR, "neurovision_best.pth")

# --- NOISE AUGMENTATION (Solves Overfitting) ---
def add_gaussian_noise(eeg_tensor, std=0.05):
    """Adds random noise to EEG to help the model generalize."""
    noise = torch.randn_like(eeg_tensor) * std
    return eeg_tensor + noise

# --- EARLY STOPPING CLASS ---
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_val_sim = None
        self.early_stop = False

    def __call__(self, val_sim):
        if self.best_val_sim is None:
            self.best_val_sim = val_sim
        elif val_sim < self.best_val_sim + self.min_delta:
            self.counter += 1
            print(f" ⚠️ No improvement for {self.counter}/{self.patience} epochs.")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_val_sim = val_sim
            self.counter = 0

def train_model():
    print(f"🌟 NEUROVISION: TRAINING WITH VALIDATION & NOISE")
    print(f"💻 Using Device: {DEVICE}")
    
    # 1. Load CLIP Teacher
    print("⏳ Loading CLIP Teacher...")
    clip_model, preprocess = clip.load("ViT-L/14", device=DEVICE)
    clip_model.eval()

    # 2. Setup Dataset with 80/20 Validation Split
    full_dataset = NeuroVisionDataset(
        csv_file='perceive_processed.csv', 
        img_dir='data_images', 
        eeg_tensor_path='perceive_eeg_tensors.pth',
        transform=preprocess
    )
    
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_set, val_set = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)

    # 3. Initialize Hybrid Model & Optimizer
    model = NeuroVisionDualStream(input_channels=128).to(DEVICE)
    criterion = nn.CosineEmbeddingLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.05)
    stopper = EarlyStopping(patience=10)
    history = []

    print(f"📂 Saving logs and plots to: {RESULTS_DIR}/")

    # --- MAIN TRAINING LOOP ---
    for epoch in range(EPOCHS):
        start_time = time.time()
        
        # A. TRAINING PHASE
        model.train()
        train_loss, train_sim = 0.0, 0.0
        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{EPOCHS}] Train")
        
        for batch in loop:
            # Apply Gaussian Noise to input
            eeg = add_gaussian_noise(batch['eeg'].to(DEVICE))
            images = batch['image'].to(DEVICE)
            
            with torch.no_grad():
                image_features = clip_model.encode_image(images).float()
                image_features /= image_features.norm(dim=-1, keepdim=True)

            eeg_features = model(eeg)
            loss = criterion(eeg_features, image_features, torch.ones(eeg_features.size(0)).to(DEVICE))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_sim += torch.nn.functional.cosine_similarity(eeg_features, image_features).mean().item()
            loop.set_postfix(loss=f"{loss.item():.4f}")

        # B. VALIDATION PHASE
        model.eval()
        val_loss, val_sim = 0.0, 0.0
        with torch.no_grad():
            for batch in val_loader:
                eeg, images = batch['eeg'].to(DEVICE), batch['image'].to(DEVICE)
                image_features = clip_model.encode_image(images).float()
                image_features /= image_features.norm(dim=-1, keepdim=True)
                
                eeg_features = model(eeg)
                v_loss = criterion(eeg_features, image_features, torch.ones(eeg_features.size(0)).to(DEVICE))
                
                val_loss += v_loss.item()
                val_sim += torch.nn.functional.cosine_similarity(eeg_features, image_features).mean().item()

        # C. EPOCH ANALYTICS
        epoch_time = time.time() - start_time
        avg_train_sim = train_sim / len(train_loader)
        avg_val_sim = val_sim / len(val_loader)
        
        epoch_data = {
            "epoch": epoch + 1,
            "train_loss": train_loss / len(train_loader),
            "train_acc_pct": avg_train_sim * 100,
            "val_loss": val_loss / len(val_loader),
            "val_acc_pct": avg_val_sim * 100,
            "val_sim": avg_val_sim,
            "time_sec": epoch_time
        }
        history.append(epoch_data)

        print(f"\n📊 EPOCH {epoch+1} SUMMARY | Time: {epoch_time:.1f}s")
        print(f"   > Train Acc: {epoch_data['train_acc_pct']:.2f}% | Val Acc: {epoch_data['val_acc_pct']:.2f}%")
        print(f"   > Train Loss: {epoch_data['train_loss']:.4f} | Val Loss: {epoch_data['val_loss']:.4f}")

        # Save Best Model Checkpoint (based on Validation Accuracy)
        if avg_val_sim > (stopper.best_val_sim if stopper.best_val_sim else -1):
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"🏆 New Best Validation Accuracy! Model saved.")

        # Check Early Stopping
        stopper(avg_val_sim)
        if stopper.early_stop:
            print(f"🛑 Stopping early to prevent overfitting.")
            break
        print("-" * 65)

    # --- FINAL DATA EXPORT ---
    print("\n💾 Exporting results...")
    df = pd.DataFrame(history)
    df.to_csv(os.path.join(RESULTS_DIR, "training_log.csv"), index=False)
    
    plt.figure(figsize=(14, 6))
    
    # Loss Plot
    plt.subplot(1, 2, 1)
    plt.plot(df['epoch'], df['train_loss'], label='Train Loss')
    plt.plot(df['epoch'], df['val_loss'], label='Val Loss')
    plt.title('Loss Curves (Lower is Better)'); plt.legend(); plt.grid(True)
    
    # Accuracy Plot
    plt.subplot(1, 2, 2)
    plt.plot(df['epoch'], df['train_acc_pct'], label='Train Acc %')
    plt.plot(df['epoch'], df['val_acc_pct'], label='Val Acc %')
    plt.title('Alignment Accuracy (%)'); plt.legend(); plt.grid(True)
    
    plt.savefig(os.path.join(RESULTS_DIR, "accuracy_plot.png"))
    print(f"🏁 Finished. Check '{RESULTS_DIR}/' for all files.")

if __name__ == "__main__":
    train_model()