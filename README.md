# AI-Based Future Crime Prediction System

This repository contains a complete, industry-standard, and research-oriented Final Year B.Tech AIML Capstone Project. It uses spatiotemporal historical crime logs to forecast crime types, detect geographical hotspot clusters, assess patrol risk indices, and provide explainable model predictions.

---

## 📌 Project Overview

Traditional crime analysis is manual, reactive, and retrospective, focusing on reporting crimes *after* they happen rather than preventing them. This project implements a **proactive law enforcement assistance system** that:
- **Predicts Future Crime Categories** using a multi-class XGBoost Classifier trained on temporal and spatial features.
- **Identifies Crime Hotspots** using unsupervised K-Means clustering on geographical coordinates.
- **Calculates Real-Time Patrol Risk Scores** via a custom-weighted multi-criteria index.
- **Demystifies Black-Box Predictions** using SHAP (SHapley Additive exPlanations) for explainable AI (XAI).

---

## 🛠️ Technology Stack
- **Programming Language**: Python 3.10+
- **Front-End Dashboard**: Streamlit
- **Data Wrangling**: Pandas, Numpy
- **Visualization**: Plotly Express, Matplotlib, Seaborn
- **Machine Learning**: Scikit-Learn, XGBoost
- **Spatial Mapping**: Folium, Streamlit-Folium
- **Explainable AI (XAI)**: SHAP
- **Serialization**: Joblib, JSON

---

## ⚙️ System Methodology & Architecture

The workflow of the system is structured as follows:

```
  [Raw Crime Datasets] ➔ [Data Preprocessing] ➔ [Feature Engineering] ➔ [Exploratory Data Analysis]
                                                                                   ↓
  [Streamlit Dashboard] 🔌 [Explainable AI (SHAP)] 🔌 [Risk Score Analysis] 🔌 [XGBoost ML Models & KMeans]
```

### 1. Dataset Merging & Cleaning (Modules 1 & 2)
Merges multiple Chicago Crime datasets, removes duplicates, and applies optimal sampling (80,000 records) to maintain high performance. In preprocessing, raw date strings are parsed, and missing coordinates are dropped.

### 2. Feature Engineering (Module 4)
Extracts temporal features (`Year`, `Month`, `Day`, `Hour`, `Weekday`) and encodes the multi-class target variable (`Primary Type`) using a `LabelEncoder`. 

### 3. Hotspot Detection (Module 5)
Clusters latitude and longitude coordinates into 8 hotspot zones using K-Means. The hotspots are ranked by density (number of historical crimes) and categorized as **Low**, **Medium**, or **High** risk regions.

### 4. XGBoost ML Classification (Module 6)
Trains an Extreme Gradient Boosting (XGBoost) Classifier to predict the crime category. Features include: `District`, `Ward`, `Latitude`, `Longitude`, `Year`, `Month`, `Day`, `Hour`, `Weekday`, `Arrest`, and `Domestic`.

### 5. Multi-Criteria Risk Assessment (Module 7)
Assesses localized threat levels using a dynamic formula:
$$\text{Risk Score} = 0.40 \times \text{Freq} + 0.30 \times \text{HotspotDensity} + 0.20 \times \text{TimeRisk} + 0.10 \times \text{Severity}$$
- **Freq**: Historical district crime frequency.
- **HotspotDensity**: Historical crime density of the nearest K-Means cluster.
- **TimeRisk**: Hourly crime probability distribution.
- **Severity**: Class weight based on crime type (e.g., Homicide=4, Theft=2, Public Peace=1).

Risk scores are categorized into:
- 🟢 **Low Risk**: $<35$
- 🟡 **Medium Risk**: $35$ to $64$
- 🔴 **High Risk**: $\ge 65$

### 6. Explainable AI with SHAP (Module 8)
Visualizes feature importances globally and details local features (using bar plots) indicating why the model predicted a specific category.

---

## 📁 Repository Directory Structure

```
AI_Based_Future_Crime_Prediction_System/
│
├── dataset/
│   ├── Chicago_Crimes_2008_to_2011.csv  (Raw/Generated)
│   ├── Chicago_Crimes_2012_to_2017.csv  (Raw/Generated)
│   ├── Chicago_Crimes_2024_to_2026.csv  (Raw/Generated)
│   └── crime_data.csv                   (Merged and Sampled)
│
├── src/
│   ├── merge_datasets.py       # Handles merging (and synthetic data gen if missing)
│   ├── preprocessing.py        # Cleans and extracts date components
│   ├── eda.py                  # Generates EDA charts and figures
│   ├── feature_engineering.py  # Handles label encoding and data splitting
│   ├── hotspot_detection.py    # K-Means clustering & cluster risk assignment
│   ├── train_model.py          # XGBoost classifier training & evaluation
│   ├── prediction.py           # Inference pipeline for single/batch predictions
│   ├── risk_score.py           # Calculates risk scores (freq, hotspot, time, severity)
│   ├── shap_analysis.py        # Generates SHAP explanation values and plots
│   └── utils.py                # File/directory helpers and configuration
│
├── models/
│   ├── xgb_model.pkl           # Saved XGBoost classifier
│   ├── kmeans_model.pkl        # Saved K-Means clustering model
│   ├── label_encoder.pkl       # Target label encoder
│   ├── scaler.pkl              # Feature scaling for K-Means (latitude/longitude)
│   └── risk_metadata.json      # Metadata for risk scoring
│
├── dashboard/
│   └── app.py                  # Streamlit dashboard
│
├── reports/                    # Generated charts and reports
├── requirements.txt            # Project dependencies
└── README.md                   # Setup and execution guide
```

---

## 🚀 Execution & Setup Instructions

### Step 1: Open Project in VS Code
Open the project directory in VS Code or your preferred editor:
```bash
cd C:\Users\anjal\.gemini\antigravity\scratch\AI_Based_Future_Crime_Prediction_System
```

### Step 2: Set Up Virtual Environment (Optional but Recommended)
Create and activate a virtual environment:
```bash
# Create virtual environment
python -m venv venv

# Activate on Windows
.\venv\Scripts\activate
```

### Step 3: Install Required Dependencies
Install the packages:
```bash
pip install -r requirements.txt
```

### Step 4: Run the Backend Modules in Order
Run each module sequentially to generate the dataset, preprocess it, extract hotspots, and train the predictive classifier.

1. **Merge/Generate Datasets**:
   ```bash
   python src/merge_datasets.py
   ```
   *Note: If raw Chicago crime datasets are missing, this script will automatically generate highly realistic synthetic datasets to make the system run out-of-the-box.*

2. **Run Data Preprocessing**:
   ```bash
   python src/preprocessing.py
   ```

3. **Train Hotspot Clustering**:
   ```bash
   python src/hotspot_detection.py
   ```

4. **Train XGBoost Classifier**:
   ```bash
   python src/train_model.py
   ```

5. **Generate XAI Global SHAP Plots**:
   ```bash
   python src/shap_analysis.py
   ```

### Step 5: Launch the Streamlit App Dashboard
Run the Streamlit application:
```bash
streamlit run dashboard/app.py
```
A browser tab will automatically open at `http://localhost:8501/` displaying the dynamic dashboard!
