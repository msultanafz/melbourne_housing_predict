import joblib
import os
import pandas as pd

def load_data():
    """
    Load dataset dari file Pickle.
    Memastikan data aman untuk Random Forest (tidak ada datetime/string).
    """
    # Pastikan nama file ini SAMA PERSIS dengan file pickle di folder Anda
    pickle_file = 'melb_data_processed.pkl'
    
    if not os.path.exists(pickle_file):
        # Coba cari di folder data jika tidak ada di root
        if os.path.exists(os.path.join('data', pickle_file)):
            pickle_file = os.path.join('data', pickle_file)
        else:
            raise FileNotFoundError(f"CRITICAL: File '{pickle_file}' tidak ditemukan!")
    
    print(f"📂 Loading data from: {pickle_file}")
    data = joblib.load(pickle_file)
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']

    # --- SAFETY: Drop Kolom Datetime ---
    # Random Forest akan error jika ada kolom bertipe datetime.
    # Kita drop paksa di sini untuk keamanan.
    X_train = X_train.select_dtypes(exclude=['datetime64[ns]', '<M8[ns]'])
    X_test = X_test.select_dtypes(exclude=['datetime64[ns]', '<M8[ns]'])
    
    return X_train, X_test, y_train, y_test