import os
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend to avoid GUI threads issues
import matplotlib.pyplot as plt
import shap
from utils import XGB_MODEL_PATH, REPORTS_DIR, FEATURE_COLS

def generate_global_shap_plots(X_sample=None):
    """Generates global SHAP summary plot and saves it to reports directory."""
    if not os.path.exists(X_MODEL_PATH := XGB_MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {X_MODEL_PATH}. Train the model first.")
        
    model = joblib.load(X_MODEL_PATH)
    
    # If no sample is provided, let's load preprocessed data and take a small slice
    if X_sample is None:
        from feature_engineering import prepare_features_and_split
        _, X_test, _, _, _, _ = prepare_features_and_split()
        # Take 100 samples to keep it fast
        X_sample = X_test.sample(n=min(100, len(X_test)), random_state=42)
        
    print(f"Calculating SHAP values for {len(X_sample)} samples...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    
    # Save a summary plot of global feature importances.
    plt.figure(figsize=(10, 6))
    
    from feature_engineering import load_label_encoder
    encoder = load_label_encoder()
    
    # Standardize to list of arrays (one per class)
    if isinstance(shap_values, list):
        shap_list = shap_values
    elif len(shap_values.shape) == 3: # (num_samples, num_features, num_classes)
        shap_list = [shap_values[:, :, i] for i in range(shap_values.shape[2])]
    else:
        shap_list = shap_values
        
    if isinstance(shap_list, list):
        shap.summary_plot(
            shap_list, 
            X_sample, 
            feature_names=FEATURE_COLS, 
            class_names=encoder.classes_,
            show=False
        )
    else:
        shap.summary_plot(
            shap_list, 
            X_sample, 
            feature_names=FEATURE_COLS, 
            show=False
        )
            
    plt.title("SHAP Global Feature Importance Summary", fontsize=14, pad=15)
    plt.tight_layout()
    
    os.makedirs(REPORTS_DIR, exist_ok=True)
    summary_path = REPORTS_DIR / "shap_summary_plot.png"
    plt.savefig(summary_path, dpi=150)
    plt.close()
    
    print(f"SHAP global summary plot saved to {summary_path}")
    return summary_path


def get_local_shap_explanation(input_df, predicted_class_idx):
    """Computes SHAP contributions for a single input record and the predicted class."""
    if not os.path.exists(XGB_MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {XGB_MODEL_PATH}.")
        
    model = joblib.load(XGB_MODEL_PATH)
    explainer = shap.TreeExplainer(model)
    
    # Compute SHAP values for the single record
    shap_values = explainer.shap_values(input_df)
    
    # Extract values for the predicted class
    # If multiclass: shap_values is a list of arrays (one per class)
    if isinstance(shap_values, list):
        class_shap = shap_values[predicted_class_idx][0]
    else:
        # If it's a 3D array: (samples, features, classes) or (classes, samples, features)
        if len(shap_values.shape) == 3:
            # XGBoost TreeExplainer returns shape (samples, features, classes) or (samples, classes, features)
            # Let's handle shape safely:
            # Let's print shape or check dimensions
            # For 1 sample, shapes are typically:
            # (1, features, classes) -> index [0, :, predicted_class_idx]
            # (1, classes, features) -> index [0, predicted_class_idx, :]
            # Let's check which dimension matches FEATURE_COLS length (which is 11)
            if shap_values.shape[1] == len(FEATURE_COLS):
                class_shap = shap_values[0, :, predicted_class_idx]
            else:
                class_shap = shap_values[0, predicted_class_idx, :]
        else:
            class_shap = shap_values[0]
            
    # Create a DataFrame of feature contributions
    explanation_df = pd.DataFrame({
        "Feature": FEATURE_COLS,
        "SHAP Value": class_shap,
        "Absolute SHAP Value": np.abs(class_shap),
        "Value": input_df.iloc[0].values
    })
    
    # Sort by absolute contribution
    explanation_df = explanation_df.sort_values(by="Absolute SHAP Value", ascending=False).reset_index(drop=True)
    
    # Determine direction of effect
    explanation_df["Effect"] = explanation_df["SHAP Value"].apply(
        lambda x: "Increases Risk" if x > 0 else ("Decreases Risk" if x < 0 else "Neutral")
    )
    
    return explanation_df

if __name__ == "__main__":
    # Test global SHAP generation
    try:
        generate_global_shap_plots()
    except Exception as e:
        print(f"Skipping main test run, train models first: {e}")
