import pandas as pd
import numpy as np
import os
from utils import MERGED_CRIME_DATA, PREPROCESSED_CRIME_DATA, REQUIRED_COLS

def preprocess_data():
    """Loads crime_data.csv, cleans, extracts datetime features, and saves output."""
    if not os.path.exists(MERGED_CRIME_DATA):
        raise FileNotFoundError(f"Merged crime dataset not found at {MERGED_CRIME_DATA}. Please run merge_datasets.py first.")
        
    print("Loading merged crime data...")
    df = pd.read_csv(MERGED_CRIME_DATA)
    print(f"Initial shape: {df.shape}")
    
    # 1. Handle missing values
    print("Handling missing values...")
    missing_before = df.isnull().sum()
    print("Missing values per column before cleanup:\n", missing_before)
    
    # Drop rows with missing critical features (Latitude, Longitude, District, Ward, Primary Type)
    df.dropna(subset=["Latitude", "Longitude", "District", "Ward", "Primary Type"], inplace=True)
    
    # Convert District and Ward to integer
    df["District"] = df["District"].astype(int)
    df["Ward"] = df["Ward"].astype(int)
    
    # Convert Arrest and Domestic to standard integer representation (0 or 1) for modeling
    df["Arrest"] = df["Arrest"].astype(int)
    df["Domestic"] = df["Domestic"].astype(int)
    
    print(f"Shape after removing rows with missing coordinates/categories: {df.shape}")
    
    # 2. Convert Date column to datetime format
    print("Parsing Date column...")
    # Chicago date format is usually 'MM/DD/YYYY hh:mm:ss AM/PM'
    # Use errors='coerce' to catch any faulty strings, then drop NaNs
    df["Datetime"] = pd.to_datetime(df["Date"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
    
    # Drop rows where Datetime parsing failed
    invalid_dates = df["Datetime"].isnull().sum()
    if invalid_dates > 0:
        print(f"Dropping {invalid_dates} records with unparseable dates...")
        df.dropna(subset=["Datetime"], inplace=True)
        
    # 3. Extract Year, Month, Day, Hour, and Weekday features
    print("Extracting datetime features...")
    df["Year"] = df["Datetime"].dt.year
    df["Month"] = df["Datetime"].dt.month
    df["Day"] = df["Datetime"].dt.day
    df["Hour"] = df["Datetime"].dt.hour
    df["Weekday"] = df["Datetime"].dt.weekday  # Monday is 0, Sunday is 6
    
    # Drop the temporary Datetime and original Date column to clean up, but we might want to keep Date/Datetime for visualization?
    # Let's keep Date for display purposes, but add the processed column
    # Let's verify we have all required columns
    print("Preprocessed feature distributions:")
    print(df[["Year", "Month", "Hour", "Weekday"]].describe())
    
    # Save the cleaned and processed dataset
    df.to_csv(PREPROCESSED_CRIME_DATA, index=False)
    print(f"Saved preprocessed dataset to {PREPROCESSED_CRIME_DATA} (Shape: {df.shape})")

if __name__ == "__main__":
    preprocess_data()
