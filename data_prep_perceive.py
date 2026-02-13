import torch
import pandas as pd
import os

# --- CONFIGURATION ---
INPUT_FILE = 'eeg_55_95_std.pth'  # Ensure this is in your project folder
OUTPUT_CSV = 'perceive_processed.csv'

def extract_perceive_data():
    if not os.path.exists(INPUT_FILE):
        print(f"❌ Error: {INPUT_FILE} not found. Please place it in the project directory.")
        return

    print("🔍 Loading Perceive Lab Dataset...")
    # Load the PyTorch file
    data = torch.load(INPUT_FILE, map_location=torch.device('cpu'))

    dataset = data['dataset']
    print(f"✅ Loaded {len(dataset)} samples.")
    
    # Check shape of first EEG sample
    first_eeg = dataset[0]['eeg']
    print(f"📏 EEG Shape: {first_eeg.shape} (Channels x Time)")

    records = []
    all_eeg_tensors = []

    for i, sample in enumerate(dataset):
        # Extract fields from the sample dictionary
        eeg_tensor = sample['eeg']
        image_name = sample['image']
        label = sample['label']
        subject = sample['subject']
        
        # Handle label if it's a tensor
        if torch.is_tensor(label):
            label = label.item()
            
        records.append({
            "sample_index": i,
            "image_name": image_name,
            "label_idx": label,
            "subject": subject
        })
        
        all_eeg_tensors.append(eeg_tensor)

    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_CSV, index=False)
    
    # Stack and save EEG tensors
    # Assuming all have same shape, usually they do.
    try:
        eeg_tensor_stack = torch.stack(all_eeg_tensors)
        torch.save(eeg_tensor_stack, 'perceive_eeg_tensors.pth')
        print(f"✅ EEG Tensors saved to perceive_eeg_tensors.pth (Shape: {eeg_tensor_stack.shape})")
    except Exception as e:
        print(f"⚠️ Could not stack tensors (variable length?): {e}")
        torch.save(all_eeg_tensors, 'perceive_eeg_tensors.pth')
        print("   Saved as list of tensors instead.")
    
    print(f"✅ Success! Metadata saved to {OUTPUT_CSV}")

if __name__ == "__main__":
    extract_perceive_data()