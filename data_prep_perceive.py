import torch
import pandas as pd
import os

# --- CONFIGURATION ---
INPUT_FILE = 'eeg_55_95_std.pth' 
OUTPUT_CSV = 'perceive_processed.csv'

def extract_perceive_data():
    if not os.path.exists(INPUT_FILE):
        print(f"❌ Error: {INPUT_FILE} not found.")
        return

    print("🔍 Loading Raw Data...")
    data = torch.load(INPUT_FILE, map_location=torch.device('cpu'))

    # Inspect the first sample to see all available keys
    dataset = data['dataset']
    sample_keys = dataset[0].keys()
    print(f"📄 Available keys in your data: {list(sample_keys)}")
    
    records = []
    all_eeg_tensors = []

    for i, sample in enumerate(dataset):
        eeg_tensor = sample['eeg']
        image_name = sample['image']
        
        # IMPROVED EXTRACTION:
        # We check common key names for subject identity
        subject = sample.get('subject', sample.get('subject_id', sample.get('participant', 'unknown')))
        
        label = sample['label']
        if torch.is_tensor(label):
            label = label.item()
            
        records.append({
            "sample_index": i,
            "image_name": image_name,
            "label_idx": label,
            "subject": subject # This must be unique per person!
        })
        all_eeg_tensors.append(eeg_tensor)

    df = pd.DataFrame(records)
    
    # --- CRITICAL CHECK ---
    unique_subs = df['subject'].unique()
    print(f"👥 Found {len(unique_subs)} unique subjects: {unique_subs}")
    
    if len(unique_subs) <= 1:
        print("⚠️ WARNING: Only one subject found. Your training will OVERFIT.")
    else:
        print("✅ Multiple subjects found. Subject-wise split is now possible.")

    df.to_csv(OUTPUT_CSV, index=False)
    
    # Save Tensors
    # Standardize Tensor Sizes (Truncate to minimum length)
    if all_eeg_tensors:
        min_len = min([t.shape[1] for t in all_eeg_tensors])
        print(f"📏 Standardizing EEG length to {min_len} (truncating longer sequences)...")
        
        all_eeg_tensors = [t[:, :min_len] for t in all_eeg_tensors]

    # Save Tensors
    eeg_tensor_stack = torch.stack(all_eeg_tensors)
    torch.save(eeg_tensor_stack, 'perceive_eeg_tensors.pth')
    
    print(f"✅ Success! Metadata saved to {OUTPUT_CSV}")

if __name__ == "__main__":
    extract_perceive_data()