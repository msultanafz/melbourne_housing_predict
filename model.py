from sklearn.ensemble import RandomForestRegressor

def get_model():
    """Inisialisasi model yang akan digunakan untuk training."""
    model = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    )
    return model
