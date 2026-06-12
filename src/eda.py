import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
import os
from utils import PREPROCESSED_CRIME_DATA, REPORTS_DIR

# Set seaborn style for static reports
sns.set_theme(style="darkgrid")

def plot_top_crimes_plotly(df):
    """Generates an interactive Plotly horizontal bar chart of top 10 crime types."""
    crime_counts = df["Primary Type"].value_counts().head(10).reset_index()
    crime_counts.columns = ["Crime Type", "Count"]
    
    fig = px.bar(
        crime_counts,
        x="Count",
        y="Crime Type",
        orientation="h",
        title="Top 10 Crime Categories",
        labels={"Count": "Number of Occurrences", "Crime Type": "Crime Category"},
        color="Count",
        color_continuous_scale="Viridis",
        template="plotly_dark"
    )
    fig.update_layout(yaxis={'categoryorder':'total ascending'}, margin=dict(l=20, r=20, t=40, b=20))
    return fig

def plot_top_crimes_matplotlib(df):
    """Generates and saves a static matplotlib bar chart of top 10 crimes."""
    plt.figure(figsize=(10, 6))
    crime_counts = df["Primary Type"].value_counts().head(10)
    sns.barplot(x=crime_counts.values, y=crime_counts.index, palette="viridis")
    plt.title("Top 10 Crime Categories")
    plt.xlabel("Number of Occurrences")
    plt.ylabel("Crime Category")
    plt.tight_layout()
    img_path = REPORTS_DIR / "top_10_crimes.png"
    plt.savefig(img_path)
    plt.close()
    return img_path

def plot_monthly_trends_plotly(df):
    """Generates an interactive Plotly line chart of monthly crime counts."""
    monthly_crime = df.groupby("Month").size().reset_index(name="Count")
    month_names = {
        1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"
    }
    monthly_crime["Month Name"] = monthly_crime["Month"].map(month_names)
    
    fig = px.line(
        monthly_crime,
        x="Month Name",
        y="Count",
        title="Monthly Crime Trends (Seasonal Analysis)",
        labels={"Count": "Number of Crimes", "Month Name": "Month"},
        markers=True,
        template="plotly_dark"
    )
    # Ensure chronological order
    fig.update_xaxes(categoryorder="array", categoryarray=list(month_names.values()))
    fig.update_traces(line_color="#E74C3C", line_width=3)
    return fig

def plot_monthly_trends_matplotlib(df):
    """Generates and saves a static line chart of monthly crime counts."""
    plt.figure(figsize=(10, 5))
    monthly_crime = df.groupby("Month").size()
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    # Reindex in case some months are missing
    monthly_crime = monthly_crime.reindex(range(1, 13), fill_value=0)
    
    plt.plot(months, monthly_crime.values, marker='o', color='#E74C3C', linewidth=2)
    plt.title("Monthly Crime Trends")
    plt.xlabel("Month")
    plt.ylabel("Number of Crimes")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    img_path = REPORTS_DIR / "monthly_crime_trends.png"
    plt.savefig(img_path)
    plt.close()
    return img_path

def plot_arrest_distribution_plotly(df):
    """Generates an interactive Plotly donut chart of arrest distribution."""
    arrest_counts = df["Arrest"].value_counts().reset_index()
    arrest_counts.columns = ["Arrested", "Count"]
    arrest_counts["Arrested"] = arrest_counts["Arrested"].map({1: "Arrested", 0: "Not Arrested"})
    
    fig = px.pie(
        arrest_counts,
        names="Arrested",
        values="Count",
        title="Arrest Distribution Rate",
        hole=0.4,
        color_discrete_sequence=["#2ECC71", "#E74C3C"],
        template="plotly_dark"
    )
    fig.update_traces(textinfo="percent+label")
    return fig

def plot_arrest_distribution_matplotlib(df):
    """Generates and saves a static pie chart of arrest distribution."""
    plt.figure(figsize=(6, 6))
    arrest_counts = df["Arrest"].value_counts()
    labels = ["Not Arrested" if k == 0 else "Arrested" for k in arrest_counts.index]
    colors = ["#E74C3C", "#2ECC71"]
    plt.pie(arrest_counts.values, labels=labels, autopct='%1.1f%%', colors=colors, startangle=140, explode=(0, 0.1))
    plt.title("Arrest Distribution")
    plt.tight_layout()
    img_path = REPORTS_DIR / "arrest_distribution.png"
    plt.savefig(img_path)
    plt.close()
    return img_path

def plot_district_crimes_plotly(df):
    """Generates an interactive Plotly bar chart of district-wise crimes."""
    district_counts = df["District"].value_counts().reset_index()
    district_counts.columns = ["District", "Count"]
    district_counts["District"] = district_counts["District"].astype(str)
    
    fig = px.bar(
        district_counts,
        x="District",
        y="Count",
        title="District-wise Crime Distribution",
        labels={"Count": "Crime Count", "District": "Police District"},
        color="Count",
        color_continuous_scale="Reds",
        template="plotly_dark"
    )
    # Order x-axis by district count
    fig.update_layout(xaxis={'categoryorder':'total descending'}, margin=dict(l=20, r=20, t=40, b=20))
    return fig

def plot_district_crimes_matplotlib(df):
    """Generates and saves a static bar chart of district crimes."""
    plt.figure(figsize=(12, 6))
    district_counts = df["District"].value_counts()
    sns.barplot(x=district_counts.index, y=district_counts.values, palette="Reds_r")
    plt.title("District-wise Crime Counts")
    plt.xlabel("District ID")
    plt.ylabel("Crime Count")
    plt.tight_layout()
    img_path = REPORTS_DIR / "district_crimes.png"
    plt.savefig(img_path)
    plt.close()
    return img_path

def plot_domestic_crimes_plotly(df):
    """Generates an interactive Plotly pie chart comparing domestic vs non-domestic crimes."""
    domestic_counts = df["Domestic"].value_counts().reset_index()
    domestic_counts.columns = ["Domestic", "Count"]
    domestic_counts["Domestic"] = domestic_counts["Domestic"].map({1: "Domestic Crime", 0: "Non-Domestic Crime"})
    
    fig = px.pie(
        domestic_counts,
        names="Domestic",
        values="Count",
        title="Domestic vs Non-Domestic Crimes",
        hole=0.4,
        color_discrete_sequence=["#3498DB", "#F1C40F"],
        template="plotly_dark"
    )
    fig.update_traces(textinfo="percent+label")
    return fig

def plot_domestic_crimes_matplotlib(df):
    """Generates and saves a static pie chart for domestic vs non-domestic crimes."""
    plt.figure(figsize=(6, 6))
    domestic_counts = df["Domestic"].value_counts()
    labels = ["Non-Domestic" if k == 0 else "Domestic" for k in domestic_counts.index]
    colors = ["#3498DB", "#F1C40F"]
    plt.pie(domestic_counts.values, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90, explode=(0, 0.1))
    plt.title("Domestic vs Non-Domestic Crimes")
    plt.tight_layout()
    img_path = REPORTS_DIR / "domestic_vs_non_domestic.png"
    plt.savefig(img_path)
    plt.close()
    return img_path

def generate_all_static_reports():
    """Script function to load preprocessed data and export all static figures to the reports/ directory."""
    if not os.path.exists(PREPROCESSED_CRIME_DATA):
        print(f"Preprocessed data not found at {PREPROCESSED_CRIME_DATA}. Preprocessing now...")
        from preprocessing import preprocess_data
        preprocess_data()
        
    df = pd.read_csv(PREPROCESSED_CRIME_DATA)
    print("Generating and saving static charts in reports/ directory...")
    
    p1 = plot_top_crimes_matplotlib(df)
    p2 = plot_monthly_trends_matplotlib(df)
    p3 = plot_arrest_distribution_matplotlib(df)
    p4 = plot_district_crimes_matplotlib(df)
    p5 = plot_domestic_crimes_matplotlib(df)
    
    print(f"Successfully generated and saved reports:\n - {p1}\n - {p2}\n - {p3}\n - {p4}\n - {p5}")

if __name__ == "__main__":
    generate_all_static_reports()
