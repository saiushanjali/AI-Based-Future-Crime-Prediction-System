import os
import json
import numpy as np
import pandas as pd
import joblib
from utils import (
    PREPROCESSED_CRIME_DATA, RISK_METADATA_PATH, 
    SCALER_PATH, KMEANS_MODEL_PATH, get_severity_score
)

def build_risk_metadata():
    """Reads the preprocessed data, computes district/hour frequencies, and saves to metadata."""
    if not os.path.exists(PREPROCESSED_CRIME_DATA):
        raise FileNotFoundError("Preprocessed data missing. Run preprocessing.py first.")
        
    df = pd.read_csv(PREPROCESSED_CRIME_DATA)
    
    # 1. District Frequency mapping
    district_counts = df["District"].value_counts().to_dict()
    max_district_count = max(district_counts.values()) if district_counts else 1
    # Scale frequency relative to max district (0 to 100)
    district_freq = {str(k): (v / max_district_count) * 100 for k, v in district_counts.items()}
    
    # 2. Hour Frequency mapping
    hour_counts = df["Hour"].value_counts().to_dict()
    max_hour_count = max(hour_counts.values()) if hour_counts else 1
    hour_freq = {str(k): (v / max_hour_count) * 100 for k, v in hour_counts.items()}
    
    # Load or generate cluster frequencies
    cluster_freq = {}
    centroids = []
    risk_mapping = {}
    
    if os.path.exists(RISK_METADATA_PATH):
        try:
            with open(RISK_METADATA_PATH, "r") as f:
                meta = json.load(f)
                centroids = meta.get("centroids", [])
                risk_mapping = meta.get("risk_mapping", {})
                cluster_counts = meta.get("cluster_counts", {})
                
                max_cluster = max(cluster_counts.values()) if cluster_counts else 1
                cluster_freq = {str(k): (v / max_cluster) * 100 for k, v in cluster_counts.items()}
        except Exception as e:
            print(f"Error reading existing risk metadata: {e}")
            
    # Compile final metadata object
    risk_metadata = {
        "district_freq": district_freq,
        "hour_freq": hour_freq,
        "cluster_freq": cluster_freq,
        "centroids": centroids,
        "risk_mapping": risk_mapping
    }
    
    with open(RISK_METADATA_PATH, "w") as f:
        json.dump(risk_metadata, f, indent=4)
        
    print(f"Risk lookup metadata compiled and saved to {RISK_METADATA_PATH}")
    return risk_metadata

def load_risk_metadata():
    """Loads risk metadata. Builds it if it doesn't contain district_freq."""
    if not os.path.exists(RISK_METADATA_PATH):
        # We need to run hotspot detection first to get centroids, then build metadata
        raise FileNotFoundError("Risk metadata base missing. Run hotspot_detection.py first.")
        
    with open(RISK_METADATA_PATH, "r") as f:
        meta = json.load(f)
        
    if "district_freq" not in meta:
        print("District frequencies missing in risk metadata. Compiling now...")
        meta = build_risk_metadata()
        
    return meta

def calculate_risk_score(district, latitude, longitude, hour, predicted_crime):
    """Calculates risk score based on frequency, coordinates, hour, and severity."""
    meta = load_risk_metadata()
    
    # 1. Historical District Frequency (40% Weight)
    dist_freq_map = meta.get("district_freq", {})
    freq_score = dist_freq_map.get(str(int(district)), 50.0) # default to mid-point
    
    # 2. Hotspot Density (30% Weight)
    # Find the nearest cluster centroid to calculate density score
    centroids = meta.get("centroids", [])
    cluster_freq_map = meta.get("cluster_freq", {})
    
    density_score = 50.0 # default
    nearest_cluster = -1
    
    if centroids:
        # Compute euclidean distance in lat/long space to find nearest cluster centroid
        user_pt = np.array([latitude, longitude])
        dists = [np.linalg.norm(user_pt - np.array(c)) for c in centroids]
        nearest_cluster = int(np.argmin(dists))
        
        # Get density based on nearest cluster relative frequency
        density_score = cluster_freq_map.get(str(nearest_cluster), 50.0)
        
    # 3. Time-Based Risk (20% Weight)
    hour_freq_map = meta.get("hour_freq", {})
    time_score = hour_freq_map.get(str(int(hour)), 50.0)
    
    # 4. Severity (10% Weight)
    severity_level = get_severity_score(predicted_crime) # returns 1 to 4
    severity_score = severity_level * 25.0 # Scales to 25, 50, 75, 100
    
    # Combine scores using weights
    final_score = (0.40 * freq_score) + (0.30 * density_score) + (0.20 * time_score) + (0.10 * severity_score)
    
    # Classify Risk Level
    if final_score < 35.0:
        risk_level = "Low"
    elif final_score < 65.0:
        risk_level = "Medium"
    else:
        risk_level = "High"
        
    breakdown = {
        "historical_frequency_score": round(freq_score, 2),
        "hotspot_density_score": round(density_score, 2),
        "nearest_cluster_id": nearest_cluster,
        "time_based_risk_score": round(time_score, 2),
        "crime_severity_score": round(severity_score, 2),
        "crime_severity_level": severity_level
    }
    
    return round(final_score, 2), risk_level, breakdown

if __name__ == "__main__":
    # Test compilation
    build_risk_metadata()
    # Test calculation
    score, level, details = calculate_risk_score(
        district=3, latitude=41.88, longitude=-87.63, hour=22, predicted_crime="THEFT"
    )
    print(f"Test Score: {score}, Level: {level}")
    print(f"Details: {details}")
