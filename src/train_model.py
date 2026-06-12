import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import xgboost as xgb
from feature_engineering import prepare_features_and_split, load_label_encoder
from utils import XGB_MODEL_PATH, REPORTS_DIR, MODELS_DIR

def train_xgb_model():
    """Trains an XGBoost Classifier, evaluates its performance, and saves the trained model."""
    # 1. Load splits
    X_train, X_test, y_train, y_test, _, _ = prepare_features_and_split()
    encoder = load_label_encoder()
    
    print("\nTraining XGBoost Classifier...")
    # Initialize XGBClassifier
    # Use multi:softprob for multiclass probability predictions
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        objective="multi:softprob",
        random_state=42,
        n_jobs=-1,
        eval_metric="mlogloss"
    )
    
    # Train the model
    model.fit(X_train, y_train)
    print("Training complete!")
    
    # 2. Predict on test set
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Classification Report
    class_report = classification_report(
        y_test, y_pred, target_names=encoder.classes_, output_dict=False
    )
    print("\nClassification Report:\n", class_report)
    
    # Save text classification report to reports/
    os.makedirs(REPORTS_DIR, exist_ok=True)
    with open(REPORTS_DIR / "classification_report.txt", "w") as f:
        f.write(f"Model Accuracy: {accuracy*100:.2f}%\n\n")
        f.write(class_report)
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Plot and save Confusion Matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt="d", 
        cmap="Blues", 
        xticklabels=encoder.classes_, 
        yticklabels=encoder.classes_
    )
    plt.title("Confusion Matrix - Crime Prediction XGBoost Model", fontsize=14)
    plt.ylabel("Actual Category", fontsize=12)
    plt.xlabel("Predicted Category", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    cm_path = REPORTS_DIR / "confusion_matrix.png"
    plt.savefig(cm_path)
    plt.close()
    print(f"Confusion Matrix heatmap saved to {cm_path}")
    
    # 3. Save XGBoost Model
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, XGB_MODEL_PATH)
    print(f"Saved trained XGBoost model to {XGB_MODEL_PATH}")
    
    # Save a JSON file with model metrics
    metrics = {
        "accuracy": accuracy,
        "num_classes": len(encoder.classes_),
        "classes": list(encoder.classes_)
    }
    with open(MODELS_DIR / "model_metrics.json", "w") as f:
        import json
        json.dump(metrics, f, indent=4)
        
    return model

if __name__ == "__main__":
    train_xgb_model()
