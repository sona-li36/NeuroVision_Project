import h5py
import pandas as pd
import numpy as np
import os

def extract_zuco_data(mat_file_path):
    try:
        # Try HDF5 format (modern MATLAB)
        with h5py.File(mat_file_path, 'r') as f:
            print("✅ Detected HDF5 (v7.3) format.")
            # Accessing the sentence data structure
            sentence_data = f['sentenceData']
            
            records = []
            for i in range(len(sentence_data)):
                # 1. Extract the Text
                # Note: ZuCo strings are stored as object references
                ref = sentence_data[i]['content']
                content = "".join([chr(c[0]) for c in f[ref]]) 
                
                # 2. Extract EEG (Gamma Band 1 is standard for language decoding)
                # This extracts the mean brain activity for the whole sentence
                eeg_ref = sentence_data[i]['mean_g1']
                eeg_features = np.array(f[eeg_ref])
                
                records.append({
                    "text": content,
                    "eeg_vector": eeg_features.flatten().tolist()
                })
    except OSError:
        # Fallback to scipy (older MATLAB formats)
        print("⚠️ HDF5 load failed. Trying scipy.io.loadmat (v7.2 or older)...")
        from scipy.io import loadmat
        
        mat = loadmat(mat_file_path, squeeze_me=True, struct_as_record=False)
        sentence_data = mat['sentenceData']
        
        records = []
        for i, sent in enumerate(sentence_data):
            try:
                # 1. Extract Text
                content = sent.content
                
                # 2. Extract EEG (Gamma Band 1)
                eeg_features = sent.mean_g1
                
                records.append({
                    "text": content,
                    "eeg_vector": eeg_features.flatten().tolist()
                })
            except AttributeError:
                continue

    df = pd.DataFrame(records)
    print(f"✅ Extracted {len(df)} records.")
    df.to_csv("zuco_processed.csv", index=False)
    print("✅ ZuCo data saved to zuco_processed.csv")


# Run it on one subject file (if exists)
if os.path.exists("resultsZAB_NR.mat"):
    extract_zuco_data("resultsZAB_NR.mat")
else:
    print("❌ Input file 'resultsZAB_NR.mat' not found.")