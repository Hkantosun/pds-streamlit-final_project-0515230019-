"""
Online Shoppers Purchasing Intention - Classification App
Programming for Data Science - Term Project

Run locally with:  streamlit run app.py
"""

import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Relative path so the app works both locally and on Streamlit Community Cloud.
DATA_PATH = "data/online_shoppers_intention.csv"
TARGET = "Revenue"
DATASET_URL = (
    "https://archive.ics.uci.edu/dataset/468/"
    "online+shoppers+purchasing+intention+dataset"
)

# ---------------------------------------------------------------------------
# Page configuration (must be the first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Online Shoppers Purchasing Intention",
    page_icon="🛒",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    """Read the CSV once and cache it, so reruns of the app stay fast."""
    return pd.read_csv(path)


df = load_data(DATA_PATH)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🛒 Will this visitor buy? Online Shoppers Purchasing Intention")
st.caption(
    "A Streamlit app that walks through a full classification workflow: "
    "data overview, visualization, pre-processing, feature importance, "
    "model training and prediction."
)

# ---------------------------------------------------------------------------
# Sidebar - model results will be shown here (filled in Tab 5)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Model performance")
    st.info("The model will be added in Tab 5. Accuracy and error rate will appear here.")

# ---------------------------------------------------------------------------
# Tabs - one tab per step of the workflow
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1. Data Overview",
        "2. Data Visualization",
        "3. Pre-processing",
        "4. Feature Importance",
        "5. Classification Model",
        "6. Make a Prediction",
    ]
)

# --- Tab 1: Data Overview (first version) ---------------------------------
with tab1:
    st.subheader("Dataset")
    st.markdown(
        f"**Online Shoppers Purchasing Intention Dataset** - UCI Machine Learning "
        f"Repository ([link]({DATASET_URL}))."
    )
    st.write(f"Shape: **{df.shape[0]} rows x {df.shape[1]} columns**")
    st.dataframe(df.head(20))

# --- Remaining tabs: placeholders, built step by step ----------------------
with tab2:
    st.info("Coming soon: histogram, box plot and scatter plot with explanations.")
with tab3:
    st.info("Coming soon: missing values, correlation heatmap, encoding and scale check.")
with tab4:
    st.info("Coming soon: Random Forest feature importance and chi-squared test.")
with tab5:
    st.info("Coming soon: train/test split and a leakage-free Random Forest pipeline.")
with tab6:
    st.info("Coming soon: enter visitor session values and get a prediction.")
