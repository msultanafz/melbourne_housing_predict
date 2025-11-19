from data import load_data
from model import get_model
from sklearn.metrics import mean_absolute_error
import joblib

def main():
    # 1. Load data
    X_train, X_test, y_train, y_test = load_data()

    # 2. Ambil model
    model = get_model()

    # 3. Training
    model.fit(X_train, y_train)

    # 4. Evaluasi
    pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    print("MAE:", mae)

    # 5. Save model
    joblib.dump(model, "model.pkl")
    print("Model saved.")

if __name__ == "__main__":
    main()
