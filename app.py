"""
Online Shoppers Purchasing Intention - Classification App
Programming for Data Science - Term Project

Run locally with:  streamlit run app.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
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

# One fixed colour per class, used in every chart of the app.
CLASS_COLORS = {False: "#9aa5b1", True: "#2a9d8f"}
CLASS_ORDER = [False, True]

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
# Helper functions for the chart explanations (Tab 2)
# These compute the numbers that are quoted in the explanation text, so the
# text stays correct when the user selects another variable.
# ---------------------------------------------------------------------------
def describe_skewness(series: pd.Series) -> str:
    """Return a short sentence about the shape of a distribution."""
    skew = series.skew()
    zero_share = (series == 0).mean() * 100
    if skew > 1:
        shape = (
            "**strongly right-skewed**: most sessions have small values and a "
            "few sessions have very large ones (long tail to the right)"
        )
    elif skew > 0.5:
        shape = "**moderately right-skewed**"
    elif skew < -0.5:
        shape = "**left-skewed**"
    else:
        shape = "**roughly symmetric**"
    return (
        f"The distribution is {shape} (skewness = {skew:.2f}). "
        f"{zero_share:.1f}% of the sessions have the value 0."
    )


def describe_class_difference(data: pd.DataFrame, column: str) -> str:
    """Compare a numeric variable between buyers and non-buyers."""
    buyers = data.loc[data[TARGET], column]
    non_buyers = data.loc[~data[TARGET], column]
    # Difference of the class means, measured in standard deviations of the
    # whole column, so different variables can be compared on one scale.
    effect = abs(buyers.mean() - non_buyers.mean()) / data[column].std()
    if effect > 0.5:
        verdict = (
            "The classes **clearly differ**, so this variable is likely a "
            "**strong predictor** of a purchase."
        )
    elif effect > 0.2:
        verdict = (
            "The classes **differ moderately**, so this variable is likely "
            "**useful**, but not decisive on its own."
        )
    else:
        verdict = (
            "The two classes **overlap heavily**, so this variable is "
            "probably a **weak predictor** on its own."
        )
    return (
        f"Buyers: median = {buyers.median():.3g}, mean = {buyers.mean():.3g}. "
        f"Non-buyers: median = {non_buyers.median():.3g}, "
        f"mean = {non_buyers.mean():.3g}. {verdict}"
    )


def describe_correlation(r: float) -> str:
    """Translate a Pearson correlation coefficient into words."""
    strength = abs(r)
    if strength >= 0.7:
        level = "strong"
    elif strength >= 0.4:
        level = "moderate"
    elif strength >= 0.2:
        level = "weak"
    else:
        level = "very weak / no"
    direction = "positive" if r > 0 else "negative"
    return f"{level} {direction}" if level != "very weak / no" else level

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
    st.markdown(
        "Three chart types are used: a **histogram** (distribution of one "
        "variable), a **box plot** (one variable compared across the two "
        "classes) and a **scatter plot** (relation of two variables, coloured "
        "by class). You can choose the variables; the explanation next to each "
        "chart is updated with the numbers of the selected variable. All charts "
        "use the whole dataset, because they only explore the data and do not "
        "change what the model learns from."
    )

    # ------------------------------------------------------------------
    # Chart 1 - Histogram
    # ------------------------------------------------------------------
    st.subheader("1. Histogram - distribution of a numeric variable")
    hist_col = st.selectbox(
        "Variable for the histogram",
        NUMERIC_FEATURES,
        index=NUMERIC_FEATURES.index("PageValues"),
        key="hist_col",
    )
    use_log = st.checkbox(
        "Show on a log scale, log(1 + x) - only for display, the data is not changed",
        value=True,
        key="hist_log",
    )

    chart, text = st.columns([3, 2])
    with chart:
        plot_df = df[[hist_col, TARGET]].copy()
        x_label = hist_col
        if use_log:
            # log1p = log(1 + x); it works with the many zero values.
            plot_df[hist_col] = np.log1p(plot_df[hist_col])
            x_label = f"log(1 + {hist_col})"

        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(
            data=plot_df,
            x=hist_col,
            hue=TARGET,
            hue_order=CLASS_ORDER,
            palette=CLASS_COLORS,
            bins=40,
            stat="density",       # density instead of counts ...
            common_norm=False,    # ... each class sums to 1, so the small
            element="step",       # "True" class is still visible
            ax=ax,
        )
        ax.set_title(f"Distribution of {hist_col} by Revenue")
        ax.set_xlabel(x_label)
        ax.set_ylabel("Density (each class scaled separately)")
        st.pyplot(fig)
        plt.close(fig)

    with text:
        st.markdown("**What the chart shows**")
        st.markdown(
            f"The distribution of `{hist_col}` for sessions without a purchase "
            f"(grey) and with a purchase (green). "
            + describe_skewness(df[hist_col])
        )
        st.markdown("**What it means for the classification**")
        st.markdown(describe_class_difference(df, hist_col))
        if hist_col == "PageValues":
            pv_buy = df.loc[df["PageValues"] > 0, TARGET].mean() * 100
            pv_zero = df.loc[df["PageValues"] == 0, TARGET].mean() * 100
            st.markdown(
                f"**Key observation:** sessions with `PageValues` > 0 end with a "
                f"purchase in **{pv_buy:.1f}%** of the cases, sessions with "
                f"`PageValues` = 0 only in **{pv_zero:.1f}%**. Visiting pages "
                f"that led to purchases before is the strongest signal we see. "
                f"The tall bar at 0 shows that almost all non-buyers have "
                f"`PageValues` = 0, while most buyers lie to the right of it."
            )

    st.divider()

    # ------------------------------------------------------------------
    # Chart 2 - Box plot
    # ------------------------------------------------------------------
    st.subheader("2. Box plot - a numeric variable across the two classes")
    box_col = st.selectbox(
        "Variable for the box plot",
        NUMERIC_FEATURES,
        index=NUMERIC_FEATURES.index("ExitRates"),
        key="box_col",
    )
    show_outliers = st.checkbox("Show outliers", value=True, key="box_outliers")

    chart, text = st.columns([3, 2])
    with chart:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(
            data=df,
            x=TARGET,
            y=box_col,
            hue=TARGET,
            order=CLASS_ORDER,
            hue_order=CLASS_ORDER,
            palette=CLASS_COLORS,
            showfliers=show_outliers,
            legend=False,
            ax=ax,
        )
        ax.set_title(f"{box_col} for sessions without / with a purchase")
        ax.set_xticks([0, 1], ["No purchase (False)", "Purchase (True)"])
        ax.set_xlabel("Revenue")
        ax.set_ylabel(box_col)
        st.pyplot(fig)
        plt.close(fig)

    with text:
        # Share of outliers with the 1.5 x IQR rule (the same rule the box
        # plot uses to draw the points beyond the whiskers).
        q1, q3 = df[box_col].quantile([0.25, 0.75])
        iqr = q3 - q1
        outlier_share = (
            (df[box_col] < q1 - 1.5 * iqr) | (df[box_col] > q3 + 1.5 * iqr)
        ).mean() * 100

        st.markdown("**What the chart shows**")
        st.markdown(
            f"The box is the middle 50% of the sessions, the line in it is the "
            f"median, and the points are outliers (beyond 1.5 x IQR). "
            f"{outlier_share:.1f}% of all sessions are outliers for `{box_col}`."
        )
        st.markdown("**What it means for the classification**")
        st.markdown(describe_class_difference(df, box_col))
        if box_col == "ExitRates":
            st.markdown(
                "**Key observation:** buyers leave the site from fewer of the "
                "pages they view - their exit rates are clearly lower. The "
                "outliers are real visitor behaviour (e.g. one-page sessions), "
                "not data errors, so we keep them; Random Forest is not "
                "sensitive to them."
            )

    st.divider()

    # ------------------------------------------------------------------
    # Chart 3 - Scatter plot
    # ------------------------------------------------------------------
    st.subheader("3. Scatter plot - two numeric variables coloured by class")
    sc_left, sc_right = st.columns(2)
    with sc_left:
        x_col = st.selectbox(
            "X axis",
            NUMERIC_FEATURES,
            index=NUMERIC_FEATURES.index("BounceRates"),
            key="scatter_x",
        )
    with sc_right:
        y_col = st.selectbox(
            "Y axis",
            NUMERIC_FEATURES,
            index=NUMERIC_FEATURES.index("ExitRates"),
            key="scatter_y",
        )

    chart, text = st.columns([3, 2])
    with chart:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.scatterplot(
            data=df,
            x=x_col,
            y=y_col,
            hue=TARGET,
            hue_order=CLASS_ORDER,  # buyers are drawn last, i.e. on top
            palette=CLASS_COLORS,
            alpha=0.5,
            s=14,
            edgecolor=None,
            ax=ax,
        )
        ax.set_title(f"{y_col} vs {x_col}, coloured by Revenue")
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        st.pyplot(fig)
        plt.close(fig)

    with text:
        st.markdown("**What the chart shows**")
        if x_col == y_col:
            st.warning("Please choose two different variables.")
        else:
            r = df[x_col].corr(df[y_col])
            st.markdown(
                f"Each point is one session. The Pearson correlation between "
                f"`{x_col}` and `{y_col}` is **r = {r:.2f}** "
                f"({describe_correlation(r)} relationship)."
            )
            st.markdown("**What it means for the classification**")
            if abs(r) >= 0.7:
                st.markdown(
                    "The two variables carry **almost the same information** "
                    "(redundant). This is checked again with the correlation "
                    "heatmap in Tab 3."
                )
            else:
                st.markdown(
                    "The two variables carry **different information**, so "
                    "using both can help the model."
                )
            if {x_col, y_col} == {"BounceRates", "ExitRates"}:
                # Sessions in the top-right corner: both rates at least 0.15.
                corner = df[(df["BounceRates"] >= 0.15) & (df["ExitRates"] >= 0.15)]
                st.markdown(
                    f"**Key observation:** buyers (green) are concentrated in "
                    f"the lower-left corner (low bounce and exit rates). In the "
                    f"top-right corner (both rates >= 0.15, the maximum is 0.2) "
                    f"there are {len(corner)} sessions and only "
                    f"{corner[TARGET].mean() * 100:.1f}% of them end with a "
                    f"purchase - typically visitors who opened one page and "
                    f"left immediately."
                )
with tab3:
    st.info("Coming soon: missing values, correlation heatmap, encoding and scale check.")
with tab4:
    st.info("Coming soon: Random Forest feature importance and chi-squared test.")
with tab5:
    st.info("Coming soon: train/test split and a leakage-free Random Forest pipeline.")
with tab6:
    st.info("Coming soon: enter visitor session values and get a prediction.")
