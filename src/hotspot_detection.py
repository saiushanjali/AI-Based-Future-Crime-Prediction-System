import pandas as pd
import numpy as np
import os
import joblib
import json
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from utils import (
    PREPROCESSED_CRIME_DATA, KMEANS_MODEL_PATH, 
    SCALER_PATH, RISK_METADATA_PATH, MODELS_DIR
)

def run_hotspot_detection(n_clusters=8):
    """Fits K-Means clustering on coordinates, ranks clusters by crime density, and saves models."""
    if not os.path.exists(PREPROCESSED_CRIME_DATA):
        raise FileNotFoundError(f"Preprocessed data not found at {PREPROCESSED_CRIME_DATA}. Please run preprocessing.py first.")
        
    df = pd.read_csv(PREPROCESSED_CRIME_DATA)
    coords = df[["Latitude", "Longitude"]]
    
    print(f"Training K-Means with {n_clusters} clusters on Latitude/Longitude...")
    # Scale features
    scaler = StandardScaler()
    coords_scaled = scaler.fit_transform(coords)
    
    # Train KMeans
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(coords_scaled)
    df["Cluster"] = clusters
    
    # Compute density per cluster (number of crimes)
    cluster_counts = df["Cluster"].value_counts().sort_values()
    print("Crime count per cluster:\n", cluster_counts)
    
    # Map cluster to risk categories based on frequency
    # We define:
    # - Lowest 2 clusters -> Low Risk
    # - Middle 4 clusters -> Medium Risk
    # - Highest 2 clusters -> High Risk
    risk_mapping = {}
    sorted_clusters = list(cluster_counts.index)
    
    for idx, c_id in enumerate(sorted_clusters):
        if idx < 2:
            risk_mapping[int(c_id)] = "Low"
        elif idx < 6:
            risk_mapping[int(c_id)] = "Medium"
        else:
            risk_mapping[int(c_id)] = "High"
            
    print("Cluster to Risk Mapping:", risk_mapping)
    
    # Calculate Cluster Centroids in original coordinates
    centroids_scaled = kmeans.cluster_centers_
    centroids_original = scaler.inverse_transform(centroids_scaled)
    
    # Save models
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(kmeans, KMEANS_MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    
    # Save risk metadata (useful for predicting risk of custom coordinates)
    risk_metadata = {
        "risk_mapping": risk_mapping,
        "centroids": centroids_original.tolist(), # List of [lat, lon]
        "cluster_counts": {int(k): int(v) for k, v in cluster_counts.items()}
    }
    
    with open(RISK_METADATA_PATH, "w") as f:
        json.dump(risk_metadata, f, indent=4)
        
    print(f"Saved KMeans model to {KMEANS_MODEL_PATH}")
    print(f"Saved Scaler to {SCALER_PATH}")
    print(f"Saved Risk Metadata to {RISK_METADATA_PATH}")
    
    return kmeans, scaler, risk_metadata

if __name__ == "__main__":
    run_hotspot_detection()
