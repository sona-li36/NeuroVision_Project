import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import clip
import os
import time
import pandas as pd
import matplotlib.pyplot as plt

# Local imports
from model_architecture import NeuroVisionDualStream
from dataset_loader import get_dataloader, NeuroVisionDataset

# --- DIRECTORY SETUP ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "training_results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# --- CONFIGURATION ---
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
EPOCHS = 100 
BATCH_SIZE = 32
LEARNING_RATE = 5e-5  # 📉 Lowered to prevent fast overfitting
SAVE_PATH = os.path.join(RESULTS_DIR, "neurovision_honest.pth")

# --- 🧪 STRESS TEST 1: EXTREME NOISE ---
def add_gaussian_noise(eeg_tensor, std=0.2): # 🚀 Increased significantly from 0.02
    """Forces model to ignore individual subject artifacts."""
    noise = torch.randn_like(eeg_tensor) * std
    return eeg_tensor + noise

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
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_val_sim = val_sim
            self.counter = 0

def train_model(start_epoch=0, resume_path=None, shuffle_test=False):
    print(f"🧪 NEUROVISION: 'HONEST' TRAINING PIPELINE")
    
    # 1. Load CLIP
    clip_model, preprocess = clip.load("ViT-L/14", device=DEVICE)
    clip_model.eval()

    # 2. Data Loading
    full_dataset = NeuroVisionDataset(
        csv_file=os.path.join(BASE_DIR, 'perceive_processed.csv'), 
        img_dir=os.path.join(BASE_DIR, 'data_images'), 
        eeg_tensor_path=os.path.join(BASE_DIR, 'perceive_eeg_tensors.pth'),
        transform=preprocess
    )
    
    df = pd.read_csv(os.path.join(BASE_DIR, 'perceive_processed.csv'))
    val_subject_id = 5 
    train_indices = df[df['subject'] != val_subject_id].index.tolist()
    val_indices = df[df['subject'] == val_subject_id].index.tolist()

    train_loader = DataLoader(Subset(full_dataset, train_indices), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(Subset(full_dataset, val_indices), batch_size=BATCH_SIZE, shuffle=False)

    # 3. Model & Optimizer
    model = NeuroVisionDualStream(input_channels=128).to(DEVICE)
    
    if resume_path and os.path.exists(resume_path):
        print(f"🔄 Loading weights to continue/fine-tune...")
        model.load_state_dict(torch.load(resume_path, map_location=DEVICE))

    criterion = nn.CosineEmbeddingLoss()
    
    # 🧪 STRESS TEST 2: HIGH WEIGHT DECAY
    # Increased to 0.5 to force simple, generalized weights
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.5)
    stopper = EarlyStopping(patience=10)
    history = []

    for epoch in range(start_epoch, EPOCHS):
        model.train()
        train_loss, train_sim = 0.0, 0.0
        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{EPOCHS}]")
        
        for batch in loop:
            eeg = add_gaussian_noise(batch['eeg'].to(DEVICE))
            images = batch['image'].to(DEVICE)
            
            # 🧪 STRESS TEST 3: LABEL SHUFFLE (Truth Test)
            if shuffle_test:
                # Randomly shuffles images so they DON'T match EEG. 
                # Accuracy should be < 5%. If it's high, your data is leaked!
                images = images[torch.randperm(images.size(0))]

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

        # Validation
        model.eval()
        val_sim = 0.0
        with torch.no_grad():
            for batch in val_loader:
                eeg, images = batch['eeg'].to(DEVICE), batch['image'].to(DEVICE)
                image_features = clip_model.encode_image(images).float()
                image_features /= image_features.norm(dim=-1, keepdim=True)
                eeg_features = model(eeg)
                val_sim += torch.nn.functional.cosine_similarity(eeg_features, image_features).mean().item()

        avg_train_acc = (train_sim / len(train_loader)) * 100
        avg_val_acc = (val_sim / len(val_loader)) * 100
        
        print(f"📊 EPOCH {epoch+1} | Train: {avg_train_acc:.2f}% | Val: {avg_val_acc:.2f}%")
        
        # Save results
        if avg_val_acc > (stopper.best_val_sim*100 if stopper.best_val_sim else -1):
            torch.save(model.state_dict(), SAVE_PATH)

        stopper(val_sim / len(val_loader))
        if stopper.early_stop: break

if __name__ == "__main__":
    # 🧪 STRESS TEST 4: CHECK FOR LEAKAGE
    # Set shuffle_test=True to see if accuracy drops to zero. 
    # If it stays 100%, your EEG files contain hidden image labels!
    train_model(start_epoch=0, shuffle_test=False)