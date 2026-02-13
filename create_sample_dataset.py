import os
import shutil
import random
import pandas as pd
import h5py
import numpy as np

# --- CONFIGURATION ---
SOURCE_EEG = "data_eeg"
SOURCE_IMG = "data_images"
ZUCO_FILE = "resultsZAB_NR.mat"
SAMPLE_DIR = "data_sample"

def create_sample_dataset(num_samples=5):
    # Create sample directory structure
    if os.path.exists(SAMPLE_DIR):
        shutil.rmtree(SAMPLE_DIR)
    
    os.makedirs(os.path.join(SAMPLE_DIR, "data_eeg"))
    os.makedirs(os.path.join(SAMPLE_DIR, "data_images"))
    
    print(f"📁 Created sample directory: {SAMPLE_DIR}")

    # --- 1. Process MindBigData (EEG + Images) ---
    if os.path.exists(SOURCE_EEG) and os.path.exists(SOURCE_IMG):
        eeg_files = [f for f in os.listdir(SOURCE_EEG) if f.endswith('.png')]
        
        if len(eeg_files) > 0:
            # Pick random samples
            selected_files = random.sample(eeg_files, min(num_samples, len(eeg_files)))
            
            sample_records = []
            
            print(f"🔄 Selecting {len(selected_files)} random MindBigData pairs...")
            
            for filename in selected_files:
                # Copy EEG spectrogram
                shutil.copy(
                    os.path.join(SOURCE_EEG, filename),
                    os.path.join(SAMPLE_DIR, "data_eeg", filename)
                )
                
                # Parse filename to finding image
                # Example: MindBigData_Imagenet_Insight_n01694178_5570_1_1.png
                parts = filename.replace(".png", "").split("_")
                try:
                    synset_id = [p for p in parts if p.startswith('n') and p[1:].isdigit()][0]
                    idx = parts.index(synset_id)
                    image_id = parts[idx + 1]
                    
                    # Original Image Location
                    src_img_paths = [
                        os.path.join(SOURCE_IMG, synset_id, f"{synset_id}_{image_id}.JPEG"),
                        # Fallback: maybe flattened structure or just inside synset folder
                    ]
                    
                    found_img = False
                    for img_path in src_img_paths:
                        if os.path.exists(img_path):
                            # Copy Image to sample folder (flattened structure for simplicity)
                            dest_img_name = f"{synset_id}_{image_id}.JPEG"
                            shutil.copy(img_path, os.path.join(SAMPLE_DIR, "data_images", dest_img_name))
                            
                            sample_records.append({
                                "eeg_file": filename,
                                "image_file": dest_img_name,
                                "synset_id": synset_id
                            })
                            found_img = True
                            break
                    
                    if not found_img:
                        print(f"⚠️ Image not found for {filename}")

                except (IndexError, ValueError):
                    print(f"⚠️ Could not parse: {filename}")
            
            # Save mapping csv
            if sample_records:
                pd.DataFrame(sample_records).to_csv(
                    os.path.join(SAMPLE_DIR, "mindbigdata_sample.csv"), index=False
                )
                print(f"✅ Created mindbigdata_sample.csv with {len(sample_records)} records")
        else:
            print("❌ No EEG files found in source directory.")
    else:
        print(f"❌ Source folders {SOURCE_EEG} or {SOURCE_IMG} not found.")

    # --- 2. Process ZuCo Data ---
    if os.path.exists(ZUCO_FILE):
        print(f"🔄 Extracting ZuCo sample from {ZUCO_FILE}...")
        
        zuco_records = []
        try:
            # Try HDF5 (modern)
            with h5py.File(ZUCO_FILE, 'r') as f:
                print("   (Using h5py)")
                sentence_data = f['sentenceData']
                total_sentences = len(sentence_data)
                indices = random.sample(range(total_sentences), min(num_samples, total_sentences))
                
                for i in indices:
                    ref = sentence_data[i]['content']
                    content = "".join([chr(c[0]) for c in f[ref]])
                    
                    eeg_ref = sentence_data[i]['mean_g1']
                    eeg_features = np.array(f[eeg_ref])
                    
                    zuco_records.append({
                        "text": content,
                        "eeg_vector_shape": str(eeg_features.shape),
                        "eeg_mean_sample": eeg_features.flatten()[:5].tolist()
                    })

        except OSError:
            # Try scipy (older)
            print("   (Using scipy.io.loadmat)")
            from scipy.io import loadmat
            try:
                mat = loadmat(ZUCO_FILE, squeeze_me=True, struct_as_record=False)
                sentence_data = mat['sentenceData']
                total_sentences = len(sentence_data)
                indices = random.sample(range(total_sentences), min(num_samples, total_sentences))
                
                for i in indices:
                    sent = sentence_data[i]
                    # Extract Text
                    content = sent.content if hasattr(sent, 'content') else "UNKNOWN"
                    # Extract EEG
                    eeg_features = sent.mean_g1 if hasattr(sent, 'mean_g1') else np.array([])
                    
                    zuco_records.append({
                        "text": content,
                        "eeg_vector_shape": str(eeg_features.shape),
                        "eeg_mean_sample": eeg_features.flatten()[:5].tolist()
                    })
            except Exception as e:
                print(f"❌ Scipy load failed: {e}")

        if zuco_records:
            pd.DataFrame(zuco_records).to_csv(
                os.path.join(SAMPLE_DIR, "zuco_sample.csv"), index=False
            )
            print(f"✅ Created zuco_sample.csv with {len(zuco_records)} records")
        else:
            print("⚠️ No records extracted from ZuCo file.")
            
    else:
        print(f"❌ ZuCo file {ZUCO_FILE} not found.")

    print("\n✨ Sample Generation Complete!")
    print(f"Check the '{SAMPLE_DIR}' directory for your GitHub-ready data.")

if __name__ == "__main__":
    create_sample_dataset()
