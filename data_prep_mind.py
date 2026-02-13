import os
import pandas as pd

# --- CONFIGURATION ---
# Update these paths if your folders are named differently
EEG_FOLDER = "data_eeg" 
IMAGE_FOLDER = "data_images"
OUTPUT_CSV = "dataset_mapping_final.csv"

def get_ids_from_filename(filename):
    """
    Correctly extracts Synset ID and Image ID from MindBigData filenames.
    Example: MindBigData_Imagenet_Insight_n01694178_5570_1_1.png
    """
    parts = filename.replace(".png", "").split("_")
    
    try:
        # Find the part that starts with 'n' followed by numbers (Synset ID)
        synset_id = [p for p in parts if p.startswith('n') and p[1:].isdigit()][0]
        
        # The image ID is typically the part immediately following the synset_id
        idx = parts.index(synset_id)
        image_id = parts[idx + 1]
        
        return synset_id, image_id
    except (IndexError, ValueError):
        return None, None

def build_project_dataset():
    data_records = []
    
    if not os.path.exists(EEG_FOLDER):
        print(f"❌ Error: Folder '{EEG_FOLDER}' not found.")
        return

    # 1. Get all EEG spectrograms
    eeg_files = [f for f in os.listdir(EEG_FOLDER) if f.endswith('.png')]
    print(f"🔍 Found {len(eeg_files)} EEG spectrograms. Processing...")

    count_mapped = 0
    count_missing_image = 0

    for filename in eeg_files:
        synset_id, image_id = get_ids_from_filename(filename)
        
        if synset_id and image_id:
            # Construct the path where the ImageNet photo SHOULD be
            # Common structure: data_images/n01694178/n01694178_5570.JPEG
            rel_img_path = os.path.join(synset_id, f"{synset_id}_{image_id}.JPEG")
            full_img_path = os.path.join(IMAGE_FOLDER, rel_img_path)

            # 2. Check if the image actually exists on your Mac
            if os.path.exists(full_img_path):
                data_records.append({
                    "eeg_file": filename,
                    "synset_id": synset_id,
                    "image_id": image_id,
                    "image_path": rel_img_path
                })
                count_mapped += 1
            else:
                count_missing_image += 1
        else:
            print(f"⚠️ Could not parse ID from: {filename}")

    # 3. Save to CSV
    df = pd.DataFrame(data_records)
    df.to_csv(OUTPUT_CSV, index=False)

    print("\n" + "="*30)
    print(f"✅ CLEANING COMPLETE")
    print(f"Total EEG files scanned: {len(eeg_files)}")
    print(f"Pairs matched with images: {count_mapped}")
    print(f"EEG files skipped (no image found): {count_missing_image}")
    print(f"Master CSV saved as: {OUTPUT_CSV}")
    print("="*30)
    
    if not df.empty:
        print("\nPreview of the first 5 rows:")
        print(df.head())

if __name__ == "__main__":
    build_project_dataset()