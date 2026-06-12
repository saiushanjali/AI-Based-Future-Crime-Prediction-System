import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import json
from datetime import datetime
from pathlib import Path
import folium
from streamlit_folium import st_folium
import plotly.express as px
import plotly.graph_objects as go

# Add project root to system path for imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))
sys.path.append(str(PROJECT_ROOT / "src"))

from src.utils import (
    PREPROCESSED_CRIME_DATA, MODELS_DIR, FEATURE_COLS, 
    RISK_METADATA_PATH, REPORTS_DIR
)
from src.prediction import CrimePredictionPipeline
from src.eda import (
    plot_top_crimes_plotly, plot_monthly_trends_plotly,
    plot_arrest_distribution_plotly, plot_district_crimes_plotly,
    plot_domestic_crimes_plotly
)

# Page configuration
st.set_page_config(
    page_title="AI-Based Future Crime Prediction System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium CSS for dark theme glassmorphism styling
st.markdown("""
<style>
    /* Main body styling */
    .stApp {
        background-color: #0E1117;
        color: #E0E2E6;
        font-family: 'Inter', sans-serif;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #161A24 !important;
        border-right: 1px solid #2B303C;
    }
    
    /* Style all native streamlit border containers like cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: rgba(22, 26, 36, 0.7) !important;
        border: 1px solid rgba(43, 48, 60, 0.8) !important;
        border-radius: 12px !important;
        padding: 24px !important;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.3) !important;
        margin-bottom: 20px !important;
    }
    
    /* Small KPI Card */
    .kpi-card {
        background: rgba(30, 36, 50, 0.7);
        border-radius: 8px;
        padding: 16px;
        border-left: 5px solid #E74C3C;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.2);
        margin-bottom: 15px;
    }
    
    .kpi-card.green {
        border-left-color: #2ECC71;
    }
    .kpi-card.blue {
        border-left-color: #3498DB;
    }
    
    .kpi-title {
        font-size: 0.85rem;
        text-transform: uppercase;
        color: #8A92A6;
        margin-bottom: 5px;
        font-weight: 600;
    }
    
    .kpi-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    
    .kpi-desc {
        font-size: 0.75rem;
        color: #A0A5B5;
        margin-top: 5px;
    }
    
    /* Header decoration */
    .main-title {
        background: linear-gradient(90deg, #E74C3C, #F39C12);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.5rem;
        margin-bottom: 5px;
    }
    
    .sub-title {
        font-size: 1.1rem;
        color: #8A92A6;
        margin-bottom: 30px;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to check if models exist
def check_models_trained():
    required_files = ["xgb_model.pkl", "kmeans_model.pkl", "label_encoder.pkl", "risk_metadata.json"]
    return all(os.path.exists(os.path.join(MODELS_DIR, f)) for f in required_files)

# Navigation Menu
st.sidebar.markdown("<div style='text-align: center; padding: 10px;'><h2 style='color:#E74C3C;'>🛡️ SECURE AI</h2><p style='color:#8A92A6; font-size:0.8rem;'>Future Crime Prediction System</p></div>", unsafe_allow_html=True)
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION MENU",
    ["🏠 Home / Overview", "📊 Crime Analysis Dashboard", "📍 Hotspot Detection Map", "🔮 Future Crime Predictor"]
)



# Check model status
models_ready = check_models_trained()

# ----------------- PAGE 1: HOME / OVERVIEW -----------------
if page == "🏠 Home / Overview":
    st.markdown("<h1 class='main-title'>AI-Based Future Crime Prediction System</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-title'>An interactive predictive platform for spatiotemporal crime analysis</p>", unsafe_allow_html=True)
    
    with st.container(border=True):
        st.subheader("Welcome to the Crime Prediction Framework")
        st.write("""
        This system analyzes historical crime data to identify high-risk areas, detect geographic hotspots, and predict future crime occurrences.
        
        **🛠️ Navigation Guide:**
        - **📊 Crime Analysis Dashboard**: Explore interactive visualizations of historical trends, frequencies, and distributions.
        - **📍 Hotspot Detection Map**: Visualize geographic clusters and localized hotspot regions using K-Means.
        - **🔮 Future Crime Predictor**: Input spatiotemporal parameters to forecast future crime types and probabilities.
        """)
        
    with st.container(border=True):
        st.subheader("⚙️ System Status")
        if models_ready:
            st.success("✅ Prediction Engine is fully trained and online.")
            if os.path.exists(PREPROCESSED_CRIME_DATA):
                df = pd.read_csv(PREPROCESSED_CRIME_DATA)
                st.metric(label="Analyzed Historical Crime Logs", value=f"{len(df):,}")
        else:
            st.warning("⚠️ Prediction Engine is offline. Train models first.")

# ----------------- PAGE 2: CRIME ANALYSIS -----------------
elif page == "📊 Crime Analysis Dashboard":
    st.markdown("<h1 class='main-title'>Exploratory Data Analysis (EDA)</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-title'>Interactive data visualization of historical crime trends, distributions, and divisions</p>", unsafe_allow_html=True)
    
    if not os.path.exists(PREPROCESSED_CRIME_DATA):
        st.warning("Preprocessed data file not found. Please run preprocessing first.")
    else:
        # Load data (cached for performance)
        @st.cache_data
        def load_eda_data():
            return pd.read_csv(PREPROCESSED_CRIME_DATA)
            
        df = load_eda_data()
        
        # Interactive filters
        with st.container(border=True):
            st.write("### 🎛️ Filter Historical Data")
            col_f1, col_f2, col_f3 = st.columns(3)
            with col_f1:
                selected_years = st.multiselect("Select Years", sorted(df["Year"].unique()), default=sorted(df["Year"].unique()))
            with col_f2:
                selected_districts = st.multiselect("Select Police Districts", sorted(df["District"].unique()), default=sorted(df["District"].unique())[:5])
            with col_f3:
                crime_filter = st.multiselect("Select Crime Types", sorted(df["Primary Type"].unique()), default=[])
                
            # Apply filters
            filtered_df = df[(df["Year"].isin(selected_years)) & (df["District"].isin(selected_districts))]
            if crime_filter:
                filtered_df = filtered_df[filtered_df["Primary Type"].isin(crime_filter)]
                
            st.write(f"Showing **{len(filtered_df):,}** records out of **{len(df):,}** based on filter criteria.")
        
        # Grid of Charts
        row1_col1, row1_col2 = st.columns(2)
        with row1_col1:
            st.plotly_chart(plot_top_crimes_plotly(filtered_df), use_container_width=True)
        with row1_col2:
            st.plotly_chart(plot_monthly_trends_plotly(filtered_df), use_container_width=True)
            
        row2_col1, row2_col2, row2_col3 = st.columns([2, 1, 1])
        with row2_col1:
            st.plotly_chart(plot_district_crimes_plotly(filtered_df), use_container_width=True)
        with row2_col2:
            st.plotly_chart(plot_arrest_distribution_plotly(filtered_df), use_container_width=True)
        with row2_col3:
            st.plotly_chart(plot_domestic_crimes_plotly(filtered_df), use_container_width=True)

# ----------------- PAGE 3: HOTSPOT DETECTION -----------------
elif page == "📍 Hotspot Detection Map":
    st.markdown("<h1 class='main-title'>Crime Hotspot Geolocation Analysis</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-title'>Spatial hotspot mapping utilizing unsupervised K-Means clustering on geographic coordinates</p>", unsafe_allow_html=True)
    
    if not os.path.exists(RISK_METADATA_PATH):
        st.warning("Risk metadata (K-Means centroids) not found. Run hotspot_detection.py first.")
    else:
        with open(RISK_METADATA_PATH, "r") as f:
            meta = json.load(f)
            
        centroids = meta.get("centroids", [])
        risk_mapping = meta.get("risk_mapping", {})
        cluster_counts = meta.get("cluster_freq", {})
        
        col_m1, col_m2 = st.columns([2, 1])
        
        with col_m2:
            with st.container(border=True):
                st.subheader("💡 Hotspot Clusters & Risk Categorization")
                st.write("""
                Unsupervised K-Means clustering segments crimes into geographic nodes based on Latitude and Longitude. 
                Each cluster's risk level is determined by historical crime density:
                """)
                
                # Show summary of clusters
                cluster_data = []
                for idx, coord in enumerate(centroids):
                    risk = risk_mapping.get(str(idx), "Medium")
                    density = cluster_counts.get(str(idx), 0)
                    cluster_data.append({
                        "Cluster ID": idx,
                        "Latitude": round(coord[0], 4),
                        "Longitude": round(coord[1], 4),
                        "Crime Density Index": f"{density:.2f}%",
                        "Assigned Risk": risk
                    })
                
                cluster_df = pd.DataFrame(cluster_data)
                st.dataframe(cluster_df, use_container_width=True, hide_index=True)
            
        with col_m1:
            with st.container(border=True):
                st.subheader("🗺️ Chicago Crime Hotspots Map")
                
                # Map starting coordinate (Chicago downtown)
                chicago_map = folium.Map(location=[41.8781, -87.6298], zoom_start=11, tiles="CartoDB dark_matter")
                
                # Color code markers
                colors = {"Low": "green", "Medium": "orange", "High": "red"}
                
                for idx, centroid in enumerate(centroids):
                    risk = risk_mapping.get(str(idx), "Medium")
                    folium.CircleMarker(
                        location=centroid,
                        radius=15 + (float(cluster_counts.get(str(idx), 10)) / 5), # Radius proportional to density
                        popup=f"Hotspot Node {idx}<br>Risk: {risk}<br>Density Index: {cluster_counts.get(str(idx), 0):.2f}%",
                        color=colors[risk],
                        fill=True,
                        fill_color=colors[risk],
                        fill_opacity=0.6
                    ).add_to(chicago_map)
                    
                # Render map in Streamlit
                st_folium(chicago_map, width=800, height=500, returned_objects=[])

# ----------------- PAGE 4: FUTURE CRIME PREDICTOR -----------------
elif page == "🔮 Future Crime Predictor":
    st.markdown("<h1 class='main-title'>Future Crime Category Predictor</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-title'>Predicts likely crime categories using an advanced multi-class XGBoost model</p>", unsafe_allow_html=True)
    
    if not models_ready:
        st.warning("⚠️ Machine Learning models are not trained yet. Deploy models to run predictions.")
    else:
        # Create pipeline instance
        try:
            pipeline = CrimePredictionPipeline()
        except Exception as e:
            st.error(f"Error loading prediction models: {e}")
            st.stop()
            
        with st.container(border=True):
            st.subheader("⌨️ Input Spatiotemporal Features")
            
            col_i1, col_i2 = st.columns(2)
            with col_i1:
                st.markdown("**📍 Geography**")
                district = st.number_input("Police District (1-24)", min_value=1, max_value=24, value=3)
                ward = st.number_input("Ward Division (1-50)", min_value=1, max_value=50, value=5)
                latitude = st.number_input("Latitude Coordinate", min_value=41.60, max_value=42.10, value=41.880, format="%.5f")
                longitude = st.number_input("Longitude Coordinate", min_value=-88.00, max_value=-87.50, value=-87.630, format="%.5f")
                
            with col_i2:
                st.markdown("**📅 Date Parameters**")
                year = st.number_input("Year", min_value=2000, max_value=2030, value=2026)
                month = st.slider("Month (1-12)", min_value=1, max_value=12, value=6)
                
            predict_btn = st.button("🔮 PREDICT CRIME TRENDS", type="primary", use_container_width=True)
        
        if predict_btn:
            # Determine dynamic parameters from system time
            now = datetime.now()
            current_day = now.day
            current_hour = now.hour
            current_weekday = now.weekday()
            
            # Run prediction pipeline
            res = pipeline.predict_crime(
                district=district,
                ward=ward,
                latitude=latitude,
                longitude=longitude,
                year=year,
                month=month,
                day=current_day,
                hour=current_hour,
                weekday=current_weekday,
                arrest=0,
                domestic=0
            )
            
            # Display output in a single clean visual card
            with st.container(border=True):
                st.markdown("### 🏆 Prediction Verdict")
                st.markdown(f"<div style='font-size:1.3rem; color:#8A92A6;'>Most Likely Crime Type:</div>", unsafe_allow_html=True)
                st.markdown(f"<div style='font-size:2.5rem; font-weight:800; color:#E74C3C;'>{res['predicted_crime']}</div>", unsafe_allow_html=True)
                st.markdown(f"<div style='font-size:1.2rem; margin-top:10px;'>Confidence Score: <strong style='color:#2ECC71;'>{res['confidence_score']}%</strong></div>", unsafe_allow_html=True)
                
                # Progress bar for confidence
                st.progress(res["confidence_score"] / 100)
