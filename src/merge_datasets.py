import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import random
from utils import (
    RAW_CRIMES_08_11, RAW_CRIMES_12_17, RAW_CRIMES_24_26, 
    MERGED_CRIME_DATA, REQUIRED_COLS
)

def generate_synthetic_crime_data(file_path, start_year, end_year, num_records=30000):
    """Generates highly realistic Chicago-like crime data for development/academic demo."""
    print(f"Generating {num_records} synthetic crime records for {start_year}-{end_year}...")
    
    # Chicago Coordinate Bounds
    lat_min, lat_max = 41.64, 42.02
    lon_min, lon_max = -87.94, -87.52
    
    # Create 5 hotspot centroids to ensure K-Means has clear patterns
    centroids = [
        (41.88, -87.63), # Loop/Downtown
        (41.75, -87.62), # South Side
        (41.89, -87.72), # West Side
        (41.97, -87.67), # North Side
        (41.80, -87.69)  # Southwest Side
    ]
    
    crime_types = [
        "THEFT", "BATTERY", "CRIMINAL DAMAGE", "ASSAULT", 
        "DECEPTIVE PRACTICE", "ROBBERY", "NARCOTICS", 
        "BURGLARY", "MOTOR VEHICLE THEFT", "WEAPONS VIOLATION",
        "HOMICIDE", "KIDNAPPING"
    ]
    
    crime_probs = [0.24, 0.20, 0.12, 0.09, 0.08, 0.06, 0.06, 0.05, 0.05, 0.03, 0.01, 0.01]
    
    data = []
    
    start_date = datetime(start_year, 1, 1)
    end_date = datetime(end_year, 12, 31)
    delta_seconds = int((end_date - start_date).total_seconds())
    
    for _ in range(num_records):
        # Generate random date and format it like Chicago Crime raw format
        random_seconds = random.randint(0, delta_seconds)
        rec_date = start_date + timedelta(seconds=random_seconds)
        date_str = rec_date.strftime("%m/%d/%Y %I:%M:%S %p")
        
        # Pick primary type
        p_type = np.random.choice(crime_types, p=crime_probs)
        
        # Pick a centroid and add noise to create geographic clustering
        centroid = random.choice(centroids)
        lat = centroid[0] + np.random.normal(0, 0.02)
        lon = centroid[1] + np.random.normal(0, 0.02)
        
        # Clip to Chicago boundary
        lat = np.clip(lat, lat_min, lat_max)
        lon = np.clip(lon, lon_min, lon_max)
        
        # District (1-25) & Ward (1-50)
        district = random.randint(1, 24)
        ward = random.randint(1, 50)
        
        # Arrest probability (higher for narcotics, lower for theft)
        arrest_prob = 0.90 if p_type == "NARCOTICS" else (0.30 if p_type == "BATTERY" else 0.10)
        arrest = np.random.choice([True, False], p=[arrest_prob, 1 - arrest_prob])
        
        # Domestic crime probability (higher for battery/assault)
        domestic_prob = 0.40 if p_type in ["BATTERY", "ASSAULT"] else 0.05
        domestic = np.random.choice([True, False], p=[domestic_prob, 1 - domestic_prob])
        
        data.append([
            date_str, p_type, district, ward, arrest, domestic, lat, lon
        ])
        
    df = pd.DataFrame(data, columns=REQUIRED_COLS)
    # Add index column or just save
    df.to_csv(file_path, index=False)
    print(f"Saved synthetic dataset to {file_path}")

def merge_and_sample():
    """Checks for raw CSVs, creates them if missing, merges them, and saves crime_data.csv."""
    os.makedirs(os.path.dirname(RAW_CRIMES_08_11), exist_ok=True)
    
    # If raw files do not exist, generate them
    if not os.path.exists(RAW_CRIMES_08_11):
        generate_synthetic_crime_data(RAW_CRIMES_08_11, 2008, 2011, 35000)
    if not os.path.exists(RAW_CRIMES_12_17):
        generate_synthetic_crime_data(RAW_CRIMES_12_17, 2012, 2017, 35000)
    if not os.path.exists(RAW_CRIMES_24_26):
        generate_synthetic_crime_data(RAW_CRIMES_24_26, 2024, 2026, 15000)
        
    print("Loading datasets for merging...")
    df1 = pd.read_csv(RAW_CRIMES_08_11)
    df2 = pd.read_csv(RAW_CRIMES_12_17)
    df3 = pd.read_csv(RAW_CRIMES_24_26)
    
    print(f"Dataset 1 (2008-2011) size: {len(df1)}")
    print(f"Dataset 2 (2012-2017) size: {len(df2)}")
    print(f"Dataset 3 (2024-2026) size: {len(df3)}")
    
    # Merge datasets
    merged_df = pd.concat([df1, df2, df3], ignore_index=True)
    initial_len = len(merged_df)
    
    # Remove duplicates
    merged_df.drop_duplicates(inplace=True)
    print(f"Merged dataset shape: {merged_df.shape} (Removed {initial_len - len(merged_df)} duplicate records)")
    
    # Keep only the requested columns
    merged_df = merged_df[REQUIRED_COLS]
    
    # Optional sampling (50,000–100,000 records) to handle large datasets efficiently
    target_sample_size = 80000
    if len(merged_df) > target_sample_size:
        print(f"Sampling dataset to {target_sample_size} records for performance optimization...")
        merged_df = merged_df.sample(n=target_sample_size, random_state=42).reset_index(drop=True)
        
    # Save the merged dataset
    merged_df.to_csv(MERGED_CRIME_DATA, index=False)
    print(f"Saved merged dataset to {MERGED_CRIME_DATA} (Shape: {merged_df.shape})")

if __name__ == "__main__":
    merge_and_sample()
