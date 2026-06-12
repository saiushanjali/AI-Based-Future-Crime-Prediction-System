import pandas as pd
import numpy as np
import os
import joblib
from utils import (
    XGB_MODEL_PATH, LABEL_ENCODER_PATH, 
    FEATURE_COLS, get_severity_score
)
from risk_score import calculate_risk_score
from shap_analysis import get_local_shap_explanation

class CrimePredictionPipeline:
    """End-to-end inference pipeline for predicting crimes and calculating risks."""
    def __init__(self):
        self.model = None
        self.encoder = None
        self.load_models()
        
    def load_models(self):
        """Loads XGBoost and LabelEncoder models."""
        if not os.path.exists(XGB_MODEL_PATH):
            raise FileNotFoundError(f"XGBoost model not found at {XGB_MODEL_PATH}. Train the model first.")
        if not os.path.exists(LABEL_ENCODER_PATH):
            raise FileNotFoundError(f"LabelEncoder not found at {LABEL_ENCODER_PATH}. Run feature engineering first.")
            
        self.model = joblib.load(XGB_MODEL_PATH)
        self.encoder = joblib.load(LABEL_ENCODER_PATH)
        
    def predict_crime(self, district, ward, latitude, longitude, year, month, day, hour, weekday, arrest=0, domestic=0):
        """Predicts the crime type and confidence for a set of features."""
        # Build DataFrame with correct column ordering
        input_data = pd.DataFrame([[
            int(district), int(ward), float(latitude), float(longitude),
            int(year), int(month), int(day), int(hour), int(weekday),
            int(arrest), int(domestic)
        ]], columns=FEATURE_COLS)
        
        # Get probabilities for all classes
        probs = self.model.predict_proba(input_data)[0]
        
        # Find index of max probability
        pred_idx = int(np.argmax(probs))
        confidence = float(probs[pred_idx])
        
        # Decode predicted class
        predicted_crime = self.encoder.classes_[pred_idx]
        
        # Calculate Risk Score
        risk_score, risk_level, risk_breakdown = calculate_risk_score(
            district=district,
            latitude=latitude,
            longitude=longitude,
            hour=hour,
            predicted_crime=predicted_crime
        )
        
        # Get Local SHAP Explanation
        shap_explanation = get_local_shap_explanation(input_data, pred_idx)
        
        results = {
            "predicted_crime": predicted_crime,
            "confidence_score": round(confidence * 100, 2),
            "risk_score": risk_score,
            "risk_level": risk_level,
            "risk_breakdown": risk_breakdown,
            "shap_explanation": shap_explanation,
            "input_features": input_data
        }
        
        return results

if __name__ == "__main__":
    # Test pipeline
    try:
        pipeline = CrimePredictionPipeline()
        res = pipeline.predict_crime(
            district=3, ward=5, latitude=41.88, longitude=-87.63,
            year=2026, month=6, day=11, hour=22, weekday=3
        )
        print("Prediction Results:")
        print(f" - Crime Type: {res['predicted_crime']} ({res['confidence_score']}% confidence)")
        print(f" - Risk Level: {res['risk_level']} (Score: {res['risk_score']})")
    except Exception as e:
        print(f"Pipeline test run skipped: {e}")
