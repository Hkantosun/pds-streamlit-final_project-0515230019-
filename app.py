"""
Online Shoppers Purchasing Intention - Classification App
Programming for Data Science - Term Project

Run locally with:  streamlit run app.py
"""

import matplotlib.pyplot as plt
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

# Predictive variables, grouped by type. OperatingSystems, Browser, Region and
# TrafficType are stored as integers, but they are category codes (e.g. Region 3
# is not "more" than Region 1), so they are treated as categorical.
NUMERIC_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]
CATEGORICAL_FEATURES = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]

# Short description of every column (based on the UCI dataset page).
VARIABLE_INFO = {
    "Administrative": "Number of administrative pages (e.g. account, login) visited in the session",
    "Administrative_Duration": "Total time (seconds) spent on administrative pages",
    "Informational": "Number of informational pages (e.g. contact, about us) visited",
    "Informational_Duration": "Total time (seconds) spent on informational pages",
    "ProductRelated": "Number of product-related pages visited",
    "ProductRelated_Duration": "Total time (seconds) spent on product-related pages",
    "BounceRates": "Average bounce rate of the visited pages (share of visitors who left after that single page)",
    "ExitRates": "Average exit rate of the visited pages (share of page views that were the last in a session)",
    "PageValues": "Average value of the visited pages, based on pages that led to purchases in the past",
    "SpecialDay": "Closeness of the visit date to a special day such as Valentine's Day (0 = not close, 1 = very close)",
    "Month": "Month of the visit",
    "OperatingSystems": "Operating system of the visitor (coded as an integer)",
    "Browser": "Browser of the visitor (coded as an integer)",
    "Region": "Geographic region of the visitor (coded as an integer)",
    "TrafficType": "Traffic source that brought the visitor, e.g. banner, SMS, direct (coded as an integer)",
    "VisitorType": "New_Visitor, Returning_Visitor or Other",
    "Weekend": "Whether the visit happened on a weekend",
    "Revenue": "TARGET - whether the session ended with a purchase",
}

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

# --- Tab 1: Data Overview ---------------------------------------------------
with tab1:
    # 1) Problem definition and relevance
    st.subheader("The problem and why it matters")
    st.markdown(
        """
Online shopping keeps growing, but **only a small share of website visits end
with a purchase** - in this dataset roughly 1 in 6 sessions. Most visitors browse
and leave. If an online store can tell *during* a session whether a visitor is
likely to buy, it can react in real time: show a discount or free-shipping offer
to hesitant visitors, offer live chat help, or avoid spending ad budget on
sessions that will not convert.

**Who benefits:** e-commerce companies and their marketing teams (higher
conversion, better-targeted campaigns), and shoppers (more relevant offers
instead of random pop-ups).

**Question:** *Based on how a visitor behaves on the website, will this session
end with a purchase?*
"""
    )

    # 2) Dataset source and what one row means
    st.subheader("Dataset")
    st.markdown(
        f"""
- **Name:** Online Shoppers Purchasing Intention Dataset
- **Creators:** C. Okan Sakar, Yomi Kastro
- **Source:** UCI Machine Learning Repository - [link]({DATASET_URL}) (license: CC BY 4.0)
- **Each row** is **one browsing session** of a visitor on an online store,
  collected over one year. Each session belongs to a different user, so the
  data is not biased towards a single user, a campaign or a special day.
"""
    )

    # 3) Data preview, shape and data types
    st.markdown(f"**Shape:** {df.shape[0]:,} rows x {df.shape[1]} columns")
    st.dataframe(df.head(20))

    col_types, col_desc = st.columns([1, 2])
    with col_types:
        st.markdown("**Data types**")
        dtypes_table = df.dtypes.astype(str).rename("dtype").to_frame()
        st.dataframe(dtypes_table)
    with col_desc:
        st.markdown("**Summary statistics of the numeric variables** (`describe()`)")
        st.dataframe(df[NUMERIC_FEATURES].describe().T.round(3))

    # 4) Target and predictive variables
    st.subheader("Target and predictive variables")
    st.markdown(
        f"""
- **Target:** `{TARGET}` (True = the session ended with a purchase, False = no purchase).
  This is a **binary classification** problem.
- **Predictive variables:** {len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)} in total -
  {len(NUMERIC_FEATURES)} numeric and {len(CATEGORICAL_FEATURES)} categorical.
"""
    )
    variables_table = pd.DataFrame(
        {
            "Variable": list(VARIABLE_INFO.keys()),
            "Role": [
                "Target" if col == TARGET else "Predictor" for col in VARIABLE_INFO
            ],
            "Type": [
                "Numeric" if col in NUMERIC_FEATURES else "Categorical"
                for col in VARIABLE_INFO
            ],
            "Description": list(VARIABLE_INFO.values()),
        }
    )
    st.dataframe(variables_table, hide_index=True)

    # 5) Class distribution of the target
    st.subheader("Class distribution of the target")
    class_counts = df[TARGET].value_counts()
    class_share = df[TARGET].value_counts(normalize=True) * 100

    col_chart, col_text = st.columns([3, 2])
    with col_chart:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        bars = ax.bar(
            ["No purchase (False)", "Purchase (True)"],
            [class_counts[False], class_counts[True]],
            color=["#9aa5b1", "#2a9d8f"],
        )
        # Write the count and the percentage on top of each bar.
        for bar, label in zip(bars, [False, True]):
            ax.annotate(
                f"{class_counts[label]:,} ({class_share[label]:.1f}%)",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha="center",
                va="bottom",
            )
        ax.set_title("Number of sessions per class of Revenue")
        ax.set_xlabel("Revenue")
        ax.set_ylabel("Number of sessions")
        ax.set_ylim(0, class_counts.max() * 1.15)
        st.pyplot(fig)
        plt.close(fig)
    with col_text:
        st.markdown(
            f"""
The classes are **imbalanced**: {class_share[False]:.1f}% of the sessions end
without a purchase and only {class_share[True]:.1f}% end with one.

What this means for the next steps:
- A useless model that always says "no purchase" would already reach about
  **{class_share[False]:.1f}% accuracy**. Our model must beat this baseline.
- The train/test split will be **stratified**, so both sets keep the same
  class ratio.
"""
        )

    # 6) Quick data quality facts (handled in detail in Tab 3)
    st.subheader("Data quality at a glance")
    q1, q2, q3 = st.columns(3)
    q1.metric("Missing values", int(df.isna().sum().sum()))
    q2.metric("Duplicate rows", int(df.duplicated().sum()))
    q3.metric("Sessions with a purchase", f"{class_counts[True]:,}")
    st.caption("Missing values and duplicate rows are examined in Tab 3 (Pre-processing).")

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
