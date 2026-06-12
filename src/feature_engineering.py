import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from utils import (
    PREPROCESSED_CRIME_DATA, LABEL_ENCODER_PATH, 
    FEATURE_COLS, MODELS_DIR
)

def fit_label_encoder(df):
    """Fits and saves LabelEncoder on the Primary Type target column."""
    print("Fitting LabelEncoder on target variable 'Primary Type'...")
    encoder = LabelEncoder()
    df["Primary Type Encoded"] = encoder.fit_transform(df["Primary Type"])
    
    # Save the encoder for dashboard use
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(encoder, LABEL_ENCODER_PATH)
    print(f"Saved LabelEncoder model to {LABEL_ENCODER_PATH}")
    print(f"Encoded categories count: {len(encoder.classes_)}")
    print(f"Sample classes: {encoder.classes_[:5]} ...")
    return df, encoder

def load_label_encoder():
    """Loads the saved LabelEncoder."""
    if not os.path.exists(LABEL_ENCODER_PATH):
        raise FileNotFoundError(f"LabelEncoder not found at {LABEL_ENCODER_PATH}. Please run feature_engineering.py first.")
    return joblib.load(LABEL_ENCODER_PATH)

def prepare_features_and_split(test_size=0.2, random_state=42):
    """Loads preprocessed data, applies encoding, isolates features, and splits into train/test sets."""
    if not os.path.exists(PREPROCESSED_CRIME_DATA):
        raise FileNotFoundError(f"Preprocessed data not found at {PREPROCESSED_CRIME_DATA}. Please run preprocessing.py first.")
        
    df = pd.read_csv(PREPROCESSED_CRIME_DATA)
    
    # Target Encoding
    df, encoder = fit_label_encoder(df)
    
    # Select features and target
    X = df[FEATURE_COLS]
    y = df["Primary Type Encoded"]
    
    print(f"Input features selected: {list(X.columns)}")
    print(f"Features shape: {X.shape}, Target shape: {y.shape}")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Split results:\n - Train set: {X_train.shape}\n - Test set: {X_test.shape}")
    return X_train, X_test, y_train, y_test, X, y

if __name__ == "__main__":
    # Test script run
    X_train, X_test, y_train, y_test, X, y = prepare_features_and_split()
