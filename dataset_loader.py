import os
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

class NeuroVisionDataset(Dataset):
    def __init__(self, csv_file, img_dir, eeg_tensor_path=None, transform=None):
        """
        csv_file: Path to the processed metadata CSV
        img_dir: Directory where ImageNet photos are stored
        eeg_tensor_path: Path to the .pth tensor file (for PerceiveLab)
        """
        self.metadata = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        
        # Load pre-saved EEG tensors if they exist (PerceiveLab)
        self.eeg_tensors = None
        if eeg_tensor_path and os.path.exists(eeg_tensor_path):
            self.eeg_tensors = torch.load(eeg_tensor_path, map_location='cpu')
            print(f"✅ Loaded EEG tensors from {eeg_tensor_path}")
        else:
            print(f"⚠️ EEG tensor file not found at {eeg_tensor_path}, expecting 'eeg_vector' in CSV.")

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        
        # 1. Load EEG
        if self.eeg_tensors is not None:
            # High-fidelity 128-channel path
            eeg_data = self.eeg_tensors[idx]
        else:
            # Logic for datasets where EEG is in CSV (like ZuCo/MindBigData)
            if 'eeg_vector' in row:
                eeg_data = torch.tensor(eval(row['eeg_vector']), dtype=torch.float32)
            else:
                raise KeyError(f"Row {idx} missing 'eeg_vector' and no tensor file loaded.")
        
        # 2. Load Image
        # Handle different column names
        if 'image_path' in row:
            img_rel_path = row['image_path']
        elif 'image_name' in row:
            # For Perceive dataset, it might just be the name or an index
            img_rel_path = str(row['image_name'])
            if not img_rel_path.endswith(('.jpg', '.JPEG', '.png')):
                 img_rel_path += ".JPEG" # Assumption
        else:
            # Fallback or dummy
            img_rel_path = "dummy.jpg"

        img_path = os.path.join(self.img_dir, img_rel_path)
        
        if os.path.exists(img_path):
            image = Image.open(img_path).convert("RGB")
        else:
            # Create a black dummy image if missing
            image = Image.new('RGB', (224, 224), color='black')
        
        if self.transform:
            image = self.transform(image)
            
        # 3. Load Label
        if 'synset_id' in row:
            label = row['synset_id']
        elif 'label_idx' in row:
            label = row['label_idx']
        else:
            label = -1
            
        return {"eeg": eeg_data, "image": image, "label": label}

def get_dataloader(csv_path, img_dir, batch_size=32, eeg_tensor_path=None):
    # Standard transforms for Stable Diffusion / CLIP compatibility
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    dataset = NeuroVisionDataset(csv_path, img_dir, eeg_tensor_path, transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)

# --- TEST THE LOADER ---
if __name__ == "__main__":
    # Example for PerceiveLab data
    loader = get_dataloader(
        csv_path='perceive_processed.csv',
        img_dir='data_images',
        eeg_tensor_path='perceive_eeg_tensors.pth'
    )
    
    batch = next(iter(loader))
    print(f"Batch EEG shape: {batch['eeg'].shape}")
    print(f"Batch Image shape: {batch['image'].shape}")
    print("✅ DataLoader is working!")