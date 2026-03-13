from sklearn.model_selection import train_test_split
import joblib

from src.data_preprocessing import load_data, preprocess_data
from src.train import train_random_forest, train_xgboost
from src.evaluate import evaluate_model

# Load Data
df = load_data("data/indian_liver_patient.csv")
print(df.columns)
# Preprocess
X, y = preprocess_data(df)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train Models
print("Training Random Forest...")
rf_model = train_random_forest(X_train, y_train)

print("Training XGBoost...")
xgb_model = train_xgboost(X_train, y_train)

# Evaluate
print("\nRandom Forest Results:")
rf_acc = evaluate_model(rf_model, X_test, y_test)

print("\nXGBoost Results:")
xgb_acc = evaluate_model(xgb_model, X_test, y_test)

# Save Best Model
best_model = rf_model if rf_acc > xgb_acc else xgb_model
joblib.dump(best_model, "models/trained_model.pkl")

print("\nBest model saved successfully!")
