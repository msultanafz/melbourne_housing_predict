from data import load_data
from model import get_model
from sklearn.metrics import mean_absolute_error
import joblib

def main():
    print("🚀 START: Training Pipeline Started")

    # 1. Load Data
    try:
        X_train, X_test, y_train, y_test = load_data()
        print(f"✅ Data Loaded successfully. Training Data Shape: {X_train.shape}")
    except Exception as e:
        print(f"❌ Error Loading Data: {e}")
        return # Berhenti jika data gagal load

    # 2. Initialize Model
    model = get_model()

    # 3. Training
    print("⚙️ Training Model in progress...")
    model.fit(X_train, y_train)

    # 4. Evaluation
    print("📊 Evaluating Model...")
    pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    
    print("="*40)
    print(f"🎉 FINAL RESULT - MAE: {mae:,.2f}")
    print("="*40)

    # 5. Save Model
    output_model = "random_forest_final.pkl"
    joblib.dump(model, output_model)
    print(f"💾 Model saved to {output_model}")

if __name__ == "__main__":
    main()