import joblib
import os
import pandas as pd
import numpy as np

def load_data():
    """
    Load dataset dari pickle dan membersihkan semua data non-numerik
    agar aman untuk training Random Forest.
    """
    pickle_file = 'melb_data_processed.pkl'
    
    # Cek path file (root atau folder data)
    if not os.path.exists(pickle_file):
        if os.path.exists(os.path.join('data', pickle_file)):
            pickle_file = os.path.join('data', pickle_file)
        else:
            raise FileNotFoundError(f"File '{pickle_file}' tidak ditemukan!")
    
    print(f"📂 Loading data from: {pickle_file}")
    data = joblib.load(pickle_file)
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']

    # --- FIX UTAMA: Pilih Hanya Kolom Angka ---
    # Error 'South Yarra' terjadi karena kolom teks masih ada.
    # Kita paksa hanya ambil kolom tipe angka (int/float).
    print(f"   Shape Awal: {X_train.shape}")
    
    # Pilih hanya numerik
    X_train = X_train.select_dtypes(include=[np.number])
    X_test = X_test.select_dtypes(include=[np.number])
    
    # Pastikan kolom di Train & Test sama persis
    # (Kadang select_dtypes bisa beda jika test set punya data aneh)
    cols = X_train.columns
    X_test = X_test[cols]
    
    print(f"   Shape Bersih (Cuma Angka): {X_train.shape}")
    
    return X_train, X_test, y_train, y_test