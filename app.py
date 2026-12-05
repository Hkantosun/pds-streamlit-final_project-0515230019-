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
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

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

# Model settings
TEST_SIZE = 0.2      # 80% training / 20% test
RANDOM_STATE = 42    # fixed seed: same split and same forest on every run
N_TREES = 200        # number of decision trees in the Random Forest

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
# Pre-processing used by the model
# ---------------------------------------------------------------------------
def build_preprocessor(
    numeric: list[str] = NUMERIC_FEATURES,
    categorical: list[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """One-hot encode the categorical predictors, keep the numeric ones as they are.

    This object is NOT fitted here. In Tab 5 it is placed inside a Pipeline and
    fitted on the training set only, so no information from the test set leaks
    into it. handle_unknown="ignore" means that a category that was not seen in
    the training set (e.g. a month that is missing from the data) does not
    crash the prediction - it is simply encoded as all zeros.

    The two lists can be shortened to build the same pre-processing for a
    subset of the variables (used for the top-k comparison in Tab 4).
    """
    transformers = []
    if categorical:
        transformers.append(
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            )
        )
    if numeric:
        # Numeric columns are passed through without scaling, because the
        # Random Forest model does not need it (see the scale check in Tab 3).
        transformers.append(("numeric", "passthrough", numeric))
    return ColumnTransformer(transformers=transformers)


# ---------------------------------------------------------------------------
# Train/test split and model training (used in Tabs 4, 5 and 6)
# ---------------------------------------------------------------------------
@st.cache_data
def split_data(data: pd.DataFrame):
    """Split once into 80% training and 20% test data.

    stratify=y keeps the share of buyers (~15.5%) equal in both sets, and the
    fixed random_state makes the split the same every time the app runs.
    """
    X = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = data[TARGET]
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )


X_train, X_test, y_train, y_test = split_data(df)


def make_model(features: list[str]) -> Pipeline:
    """Build the (unfitted) model: pre-processing + Random Forest in one Pipeline."""
    # Keep the original column order, so the full feature list always gives
    # exactly the same model.
    numeric = [c for c in NUMERIC_FEATURES if c in features]
    categorical = [c for c in CATEGORICAL_FEATURES if c in features]
    return Pipeline(
        [
            ("preprocessing", build_preprocessor(numeric, categorical)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=N_TREES, random_state=RANDOM_STATE, n_jobs=-1
                ),
            ),
        ]
    )


@st.cache_resource
def train_model(features: tuple[str, ...]) -> Pipeline:
    """Fit the pipeline on the TRAINING set only and cache the fitted model.

    The one-hot encoder learns its categories and the forest learns its trees
    from X_train / y_train; the test set is never seen during fitting.
    """
    model = make_model(list(features))
    model.fit(X_train[list(features)], y_train)
    return model


@st.cache_data
def cross_validate_on_train(features: tuple[str, ...]) -> np.ndarray:
    """5-fold cross-validation accuracy on the training set.

    Inside each fold the whole pipeline is fitted again on 4/5 of the training
    data, so this check is also leakage-free. It shows whether the test
    accuracy is stable or just a lucky split.
    """
    return cross_val_score(
        make_model(list(features)), X_train[list(features)], y_train, cv=5
    )


ALL_FEATURES = tuple(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
model = train_model(ALL_FEATURES)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
error_rate = 1 - accuracy
# Baseline: always predict the most frequent class of the training set.
majority_class = y_train.mode()[0]
baseline_accuracy = (y_test == majority_class).mean()


def original_variable(encoded_name: str) -> str:
    """Map an encoded column name back to its original variable.

    Examples: "numeric__PageValues" -> "PageValues",
              "categorical__Month_Nov" -> "Month".
    The transformer prefix is used, so "Administrative_Duration" (numeric) is
    never mistaken for a category of "Administrative".
    """
    kind, name = encoded_name.split("__", 1)
    if kind == "numeric":
        return name
    return next(c for c in CATEGORICAL_FEATURES if name.startswith(c + "_"))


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
    st.caption(f"Random Forest ({N_TREES} trees), evaluated on the test set ({len(X_test):,} sessions)")
    st.metric("Accuracy", f"{accuracy * 100:.2f}%")
    st.metric("Error rate (1 - accuracy)", f"{error_rate * 100:.2f}%")
    st.metric(
        "Baseline accuracy",
        f"{baseline_accuracy * 100:.2f}%",
        help="Accuracy of a model that always predicts 'no purchase'.",
    )
    st.caption(
        f"The model is {(accuracy - baseline_accuracy) * 100:.1f} percentage "
        f"points better than always guessing 'no purchase'. Details in Tab 5."
    )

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
    st.info(
        "**Data leakage note.** In this tab the techniques are *demonstrated on "
        "the whole dataset* to explore and explain the data. The data used for "
        "modelling is prepared differently: every step that learns something "
        "from the data (here: the list of categories of the one-hot encoder) is "
        "placed inside a scikit-learn `Pipeline` and **fitted on the training "
        "set only** in Tab 5. The same fitted pipeline is then applied to the "
        "test set and to the user's input in Tab 6."
    )

    # ------------------------------------------------------------------
    # Step 1 - Missing values
    # ------------------------------------------------------------------
    st.subheader("Step 1 - Missing value detection")
    missing = df.isna().sum().rename("Missing values").to_frame()
    missing["Share (%)"] = (missing["Missing values"] / len(df) * 100).round(2)

    chart, text = st.columns([1, 1])
    with chart:
        st.dataframe(missing)
    with text:
        st.markdown(
            f"""
**Result: the dataset has no missing values** ({int(df.isna().sum().sum())}
missing cells in {df.shape[0]:,} rows x {df.shape[1]} columns).

**Decision:** no imputation is needed, so the pipeline does not contain a
`SimpleImputer`. The prediction form in Tab 6 also requires a value for every
variable, so the model never receives an empty input.
"""
        )

    st.divider()

    # ------------------------------------------------------------------
    # Step 2 - Duplicate rows
    # ------------------------------------------------------------------
    st.subheader("Step 2 - Duplicate rows")
    dup_mask = df.duplicated(keep=False)  # all copies of a repeated row
    extra_copies = int(df.duplicated().sum())  # copies beyond the first one

    st.markdown(
        f"{extra_copies} rows are exact copies of another row "
        f"({int(dup_mask.sum())} rows are involved in total). "
        f"Summary of these rows:"
    )
    st.dataframe(df.loc[dup_mask, NUMERIC_FEATURES + [TARGET]].describe().T.round(3))
    st.markdown(
        f"""
**What we see:** every duplicated row is a *one-page visit*: 1-2 product pages,
0 seconds of duration, bounce and exit rates of 0.2 (the maximum), `PageValues`
= 0, and **none of them ended with a purchase**
({int(df.loc[dup_mask, TARGET].sum())} purchases).

**Decision: we keep them.** Each row of this dataset is a session of a
different user. Such short visits have so few possible values that different
visitors produce identical rows - they are real, very common sessions, not
copying errors. Removing them would make bounce visits look rarer than they are
in reality.
"""
    )

    st.divider()

    # ------------------------------------------------------------------
    # Step 3 - Correlation analysis with a heatmap
    # ------------------------------------------------------------------
    st.subheader("Step 3 - Correlation analysis of the numeric variables")
    corr = df[NUMERIC_FEATURES].corr()

    chart, text = st.columns([3, 2])
    with chart:
        fig, ax = plt.subplots(figsize=(8, 6.5))
        # Hide the upper triangle: it is a mirror of the lower one.
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(
            corr,
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            linewidths=0.5,
            cbar_kws={"label": "Pearson correlation (r)"},
            ax=ax,
        )
        ax.set_title("Correlation heatmap of the numeric predictors")
        st.pyplot(fig)
        plt.close(fig)

    with text:
        # List the pairs with |r| >= 0.5, strongest first.
        pairs = (
            corr.where(np.triu(np.ones_like(corr, dtype=bool), k=1))
            .stack()
            .rename("r")
            .reset_index()
            .rename(columns={"level_0": "Variable 1", "level_1": "Variable 2"})
        )
        pairs = pairs.loc[pairs["r"].abs() >= 0.5]
        pairs = pairs.reindex(pairs["r"].abs().sort_values(ascending=False).index)
        st.markdown("**Strongly related pairs (|r| >= 0.5)**")
        st.dataframe(pairs.round(2), hide_index=True)
        st.markdown(
            """
**Interpretation:**
- `BounceRates` and `ExitRates` are almost the same signal (r = 0.91), as the
  scatter plot in Tab 2 already showed.
- Each *page count* is strongly related to its own *duration* (more pages
  visited means more time spent), most strongly for product pages (r = 0.86).
- All other pairs are weak, so most variables add their own information.

**Decision: we keep all variables.** Random Forest is not harmed by redundant
variables (they only share the importance between them). Tab 4 checks which
of each pair is more useful for the prediction.
"""
        )

    st.divider()

    # ------------------------------------------------------------------
    # Step 4 - Encoding of the categorical variables
    # ------------------------------------------------------------------
    st.subheader("Step 4 - One-hot encoding of the categorical variables")
    n_categories = df[CATEGORICAL_FEATURES].nunique().rename("Number of categories")
    st.markdown(
        """
scikit-learn models only accept numbers. `Month` and `VisitorType` are text,
`Weekend` is True/False, and `OperatingSystems`, `Browser`, `Region` and
`TrafficType` are integer *codes* - their order means nothing (Region 3 is not
"more" than Region 1). Feeding these codes as numbers would invent an order
that does not exist, so **all 7 categorical variables are one-hot encoded**:
every category becomes its own 0/1 column.
"""
    )

    # Demonstration only: fit the encoder on the whole dataset to show the result.
    demo_preprocessor = build_preprocessor()
    encoded = demo_preprocessor.fit_transform(df[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    # get_feature_names_out() returns names like "categorical__Month_Feb";
    # the prefix before "__" is removed to make the table easier to read.
    encoded_names = [
        name.split("__", 1)[1] for name in demo_preprocessor.get_feature_names_out()
    ]
    encoded_df = pd.DataFrame(encoded, columns=encoded_names)

    before, after = st.columns([2, 3])
    with before:
        st.markdown(f"**Before** - {len(CATEGORICAL_FEATURES)} categorical columns")
        st.dataframe(df[CATEGORICAL_FEATURES].head(5))
        st.dataframe(n_categories.to_frame())
    with after:
        month_cols = [c for c in encoded_names if c.startswith("Month_")]
        visitor_cols = [c for c in encoded_names if c.startswith("VisitorType_")]
        st.markdown(
            f"**After** - the `Month` and `VisitorType` columns of the same 5 rows "
            f"(in total {len(encoded_names) - len(NUMERIC_FEATURES)} one-hot columns)"
        )
        st.dataframe(encoded_df[month_cols + visitor_cols].head(5).astype(int))
        st.markdown(
            f"""
The predictor table grows from **{len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)}
columns** to **{len(encoded_names)} columns** ({len(NUMERIC_FEATURES)} numeric +
{len(encoded_names) - len(NUMERIC_FEATURES)} one-hot). Note that the data
contains only {df["Month"].nunique()} months (January and April are missing).
The encoder uses `handle_unknown="ignore"`, so an unseen category in the user's
input does not crash the app.
"""
        )

    st.divider()

    # ------------------------------------------------------------------
    # Step 5 - Scale check and outliers
    # ------------------------------------------------------------------
    st.subheader("Step 5 - Scale check: is normalization needed?")
    ranges = df[NUMERIC_FEATURES].agg(["min", "max", "mean", "std"]).T
    ranges["range"] = ranges["max"] - ranges["min"]
    ranges = ranges.sort_values("range", ascending=False)

    chart, text = st.columns([3, 2])
    with chart:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.barh(ranges.index, ranges["range"], color="#457b9d")
        ax.set_xscale("log")  # ranges go from 0.2 to ~64,000
        ax.invert_yaxis()      # largest range on top
        ax.set_title("Value range (max - min) of each numeric variable")
        ax.set_xlabel("Range (log scale)")
        st.pyplot(fig)
        plt.close(fig)
    with text:
        st.dataframe(ranges[["min", "max", "range"]].round(2), width="content")

    st.markdown(
        f"""
**What we see:** the scales are very different. `ProductRelated_Duration`
goes up to {df["ProductRelated_Duration"].max():,.0f} seconds, while
`BounceRates` and `ExitRates` never exceed {df["ExitRates"].max():.1f} and
`SpecialDay` lies between 0 and 1. Tab 2 also showed that most variables are
strongly right-skewed with many outliers.

**Decision: no normalization / standardization.** We use a **Random Forest**
(see Tab 5). Its decision trees split one variable at a time with a threshold
(e.g. "`PageValues` > 0.5?"), so the result does not change if a variable is
multiplied or shifted - the scale does not matter. A distance-based model such
as **kNN would need scaling**, because `ProductRelated_Duration` would dominate
every distance. For the same reason the **outliers are kept**: they are real
sessions (e.g. very long visits), not errors, and tree splits are not pulled by
extreme values like a mean or a distance is.
"""
    )

    st.divider()

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    st.subheader("Summary - what goes into the model")
    summary = pd.DataFrame(
        {
            "Step": [
                "Missing values",
                "Duplicate rows",
                "Correlation analysis",
                "Categorical encoding",
                "Scaling",
                "Outliers",
            ],
            "Finding": [
                "None",
                f"{extra_copies} identical one-page visits",
                "BounceRates ~ ExitRates (r = 0.91), page counts ~ durations",
                "7 categorical variables, 3 to 20 categories each",
                "Ranges from 0.2 to ~64,000",
                "Many, but real behaviour",
            ],
            "Decision in the model pipeline": [
                "No imputer",
                "Kept",
                "All variables kept; compared in Tab 4",
                "OneHotEncoder(handle_unknown='ignore'), fitted on the training set",
                "Not needed for Random Forest",
                "Kept",
            ],
        }
    )
    st.dataframe(summary, hide_index=True)
with tab4:
    st.markdown(
        f"""
Which predictive variables matter most for the purchase decision? Three
techniques are used, each chosen for the data type it fits:

| Technique | Applied to | Why |
|---|---|---|
| **Random Forest feature importance** | all 17 variables | It comes from the model we actually use (Tab 5) and handles numeric and categorical variables together. |
| **Chi-squared test** | the 7 categorical variables | Tests whether a category (e.g. the month) and the target are related. |
| **Correlation coefficient** | the 10 numeric variables | Measures the linear relation of each numeric variable with the target (True = 1, False = 0). |

All three are computed on the **training set only** ({len(X_train):,} sessions),
so the test set stays unseen.
"""
    )

    # ------------------------------------------------------------------
    # Technique 1 - Random Forest feature importance
    # ------------------------------------------------------------------
    st.subheader("1. Random Forest feature importance")
    encoded_names = model.named_steps["preprocessing"].get_feature_names_out()
    raw_importance = pd.Series(
        model.named_steps["classifier"].feature_importances_, index=encoded_names
    )
    # One-hot encoding splits e.g. Month into 10 columns; their importances are
    # summed to get one value per original variable.
    rf_importance = (
        raw_importance.groupby([original_variable(n) for n in encoded_names])
        .sum()
        .sort_values(ascending=False)
        .rename("Importance")
    )

    chart, text = st.columns([3, 2])
    with chart:
        fig, ax = plt.subplots(figsize=(7, 5.5))
        colors = [
            "#2a9d8f" if v in NUMERIC_FEATURES else "#e9c46a"
            for v in rf_importance.index
        ]
        ax.barh(rf_importance.index, rf_importance.values, color=colors)
        ax.invert_yaxis()  # most important on top
        ax.set_title("Random Forest importance per variable (training set)")
        ax.set_xlabel("Mean decrease in impurity (sums to 1)")
        ax.legend(
            handles=[
                plt.Rectangle((0, 0), 1, 1, color="#2a9d8f"),
                plt.Rectangle((0, 0), 1, 1, color="#e9c46a"),
            ],
            labels=["Numeric", "Categorical"],
            loc="lower right",
        )
        st.pyplot(fig)
        plt.close(fig)
    with text:
        rf_table = rf_importance.to_frame()
        rf_table["Rank"] = range(1, len(rf_table) + 1)
        st.dataframe(rf_table[["Rank", "Importance"]].round(4))
        st.caption(
            "Importance = how much a variable reduces the impurity (Gini) of the "
            "tree splits, averaged over all trees. The values sum to 1."
        )

    st.divider()

    # ------------------------------------------------------------------
    # Technique 2 - Chi-squared test for the categorical variables
    # ------------------------------------------------------------------
    st.subheader("2. Chi-squared test (categorical variables)")
    chi_rows = []
    for col in CATEGORICAL_FEATURES:
        # Contingency table: how many buyers / non-buyers in every category.
        table = pd.crosstab(X_train[col], y_train)
        chi2_stat, p_value, dof, _ = chi2_contingency(table)
        chi_rows.append(
            {"Variable": col, "Chi-squared": chi2_stat, "df": dof, "p-value": p_value}
        )
    chi_table = pd.DataFrame(chi_rows).sort_values("p-value").reset_index(drop=True)
    chi_table["Related to the target? (p < 0.05)"] = np.where(
        chi_table["p-value"] < 0.05, "Yes", "No"
    )

    chart, text = st.columns([3, 2])
    with chart:
        fig, ax = plt.subplots(figsize=(7, 4))
        # -log10(p): larger bar = smaller p-value = stronger evidence.
        strength = -np.log10(chi_table["p-value"].clip(lower=1e-300))
        bar_colors = np.where(chi_table["p-value"] < 0.05, "#e9c46a", "#cccccc")
        ax.barh(chi_table["Variable"], strength, color=bar_colors)
        ax.axvline(-np.log10(0.05), color="red", linestyle="--", label="p = 0.05")
        ax.invert_yaxis()
        ax.set_title("Chi-squared test of each categorical variable vs Revenue")
        ax.set_xlabel("-log10(p-value)  (longer bar = stronger relation)")
        ax.legend(loc="lower right")
        st.pyplot(fig)
        plt.close(fig)
    with text:
        show = chi_table.copy()
        show["Chi-squared"] = show["Chi-squared"].round(1)
        show["p-value"] = show["p-value"].map(lambda v: f"{v:.2e}")
        st.dataframe(show, hide_index=True)
        st.caption(
            "The variables have different numbers of categories (df), so they are "
            "ranked by p-value, not by the raw chi-squared value."
        )

    st.divider()

    # ------------------------------------------------------------------
    # Technique 3 - Correlation of the numeric variables with the target
    # ------------------------------------------------------------------
    st.subheader("3. Correlation coefficient with the target (numeric variables)")
    target_corr = (
        X_train[NUMERIC_FEATURES]
        .corrwith(y_train.astype(int))
        .rename("r")
        .to_frame()
    )
    target_corr["|r|"] = target_corr["r"].abs()
    target_corr = target_corr.sort_values("|r|", ascending=False)

    chart, text = st.columns([3, 2])
    with chart:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.barh(
            target_corr.index,
            target_corr["r"],
            color=np.where(target_corr["r"] > 0, "#2a9d8f", "#e76f51"),
        )
        ax.axvline(0, color="black", linewidth=0.8)
        ax.invert_yaxis()
        ax.set_title("Correlation of each numeric variable with Revenue")
        ax.set_xlabel("Pearson r  (green = more buying, red = less buying)")
        st.pyplot(fig)
        plt.close(fig)
    with text:
        st.dataframe(target_corr.round(3))

    st.divider()

    # ------------------------------------------------------------------
    # Interpretation and comparison
    # ------------------------------------------------------------------
    st.subheader("Interpretation - do the rankings make sense?")
    top_var = rf_importance.index[0]
    region_p = float(chi_table.loc[chi_table["Variable"] == "Region", "p-value"].iloc[0])
    region_rank = int(rf_table.loc["Region", "Rank"])
    st.markdown(
        f"""
**Most important:** all three techniques put **`{top_var}`** clearly first
(RF importance {rf_importance.iloc[0]:.2f}, correlation r =
{target_corr.loc["PageValues", "r"]:.2f}). This matches Tab 2: sessions that
visit pages which led to purchases before are very likely to end with a
purchase. **`ExitRates`** is the next strongest numeric signal in both RF
and correlation (negative: visitors who leave from many of their pages rarely
buy), followed by the **product-page activity** (`ProductRelated`,
`ProductRelated_Duration`) - more time with products means more interest.

**Categorical variables:** the chi-squared test shows that `Month`,
`TrafficType` and `VisitorType` are strongly related to buying (very small
p-values). This makes sense: November (pre-Christmas, Black Friday) has the
highest purchase rate, February almost none, and new visitors buy more often
than returning ones in this data.

**Least important:** `SpecialDay` is last in the RF ranking. `Weekend` and
`VisitorType` are also low in RF, although they are significant in the
chi-squared test - a significant relation is not always a *large* one, and the
forest can often get the same information from other variables.

**Where the techniques disagree:** `Region` has rank {region_rank} in RF, but
the chi-squared test finds **no relation** with buying (p = {region_p:.2f}).
Impurity-based RF importance is known to favour variables with **many
categories / many possible split points**, so part of Region's importance is
the forest fitting noise. This is why we compare more than one technique.

**Redundant pairs (Tab 3):** `BounceRates` ranks below `ExitRates` in all
methods, and the page counts rank close to their durations - correlated
variables share the importance between them.
"""
    )

    st.divider()

    # ------------------------------------------------------------------
    # Optional: feature selection with the top-k variables
    # ------------------------------------------------------------------
    st.subheader("Feature selection: is a smaller model just as good?")
    k = st.slider(
        "Number of top variables (k) from the RF ranking",
        min_value=1,
        max_value=len(ALL_FEATURES),
        value=5,
        key="top_k",
    )
    top_k = rf_importance.index[:k].tolist()
    # The top-k model is trained exactly like the full one (training set only).
    top_k_model = train_model(tuple(top_k))
    top_k_accuracy = accuracy_score(y_test, top_k_model.predict(X_test[top_k]))

    c1, c2, c3 = st.columns(3)
    c1.metric(f"Accuracy with top {k} variables", f"{top_k_accuracy * 100:.2f}%")
    c2.metric(f"Accuracy with all {len(ALL_FEATURES)} variables", f"{accuracy * 100:.2f}%")
    c3.metric(
        "Difference",
        f"{(top_k_accuracy - accuracy) * 100:+.2f} pp",
    )
    st.caption(f"Top {k}: " + ", ".join(f"`{v}`" for v in top_k))
    st.markdown(
        """
**Decision: the final model uses all 17 variables.** A handful of variables
already gets close to the full accuracy (`PageValues` alone already beats the
baseline), which confirms the ranking. However, the full model is
at least as accurate, Random Forest copes well with less useful variables, and
differences below about 1 percentage point are within the random variation of
one test split. **PCA is not used**: only two pairs of variables are strongly
correlated (Tab 3), and principal components would make the model much harder
to explain.
"""
    )
with tab5:
    # ------------------------------------------------------------------
    # Step 1 - Train/test split
    # ------------------------------------------------------------------
    st.subheader("Step 1 - Train/test split")
    split_table = pd.DataFrame(
        {
            "Sessions": [len(X_train), len(X_test)],
            "Share of all data": [
                f"{len(X_train) / len(df) * 100:.0f}%",
                f"{len(X_test) / len(df) * 100:.0f}%",
            ],
            "Purchases (True)": [int(y_train.sum()), int(y_test.sum())],
            "Purchase rate": [
                f"{y_train.mean() * 100:.1f}%",
                f"{y_test.mean() * 100:.1f}%",
            ],
        },
        index=["Training set", "Test set"],
    )
    chart, text = st.columns([3, 2])
    with chart:
        st.dataframe(split_table)
    with text:
        st.markdown(
            f"""
The data is split **{int((1 - TEST_SIZE) * 100)}/{int(TEST_SIZE * 100)}** with
`random_state={RANDOM_STATE}` (the same split on every run) and
`stratify=y`, so both sets keep the same purchase rate. The model learns only
from the training set; the test set is used once, at the end, to measure how
well the model works on sessions it has never seen.
"""
        )

    st.divider()

    # ------------------------------------------------------------------
    # Step 2 - The model and why it was chosen
    # ------------------------------------------------------------------
    st.subheader("Step 2 - Model: Random Forest in a leakage-free Pipeline")
    chart, text = st.columns([1, 1])
    with chart:
        st.code(
            f"""Pipeline([
  ("preprocessing", ColumnTransformer([
      ("categorical", OneHotEncoder(handle_unknown="ignore"),
       {len(CATEGORICAL_FEATURES)} categorical columns),
      ("numeric", "passthrough",
       {len(NUMERIC_FEATURES)} numeric columns),
  ])),
  ("classifier", RandomForestClassifier(
      n_estimators={N_TREES}, random_state={RANDOM_STATE})),
])

model.fit(X_train, y_train)   # learns from the training set only
model.predict(X_test)         # same steps, applied unchanged""",
            language="python",
        )
    with text:
        st.markdown(
            """
**Why a Pipeline?** The one-hot encoder learns the list of categories from
the data. Inside the Pipeline it is fitted together with the model on the
**training set only**, and exactly the same fitted steps are applied to the
test set and to the user's input in Tab 6. Nothing from the test set is used
while training, so there is **no data leakage**. No scaler and no imputer are
needed (Tab 3: no missing values, Random Forest is not sensitive to scale).

**Why Random Forest and not kNN?**
- The data mixes numeric and one-hot categorical columns, with very different
  scales and strong skewness (Tabs 2-3). Trees split one variable at a time,
  so they need no scaling and are robust to the many outliers. kNN measures
  distances and would be dominated by large-scale variables such as
  `ProductRelated_Duration`.
- With 75 encoded columns, kNN distances become less meaningful, while a
  forest picks the useful columns by itself.
- An ensemble of 200 trees, each trained on a random sample of rows and
  variables, is much less prone to overfitting than a single tree.
- It provides the feature importances used in Tab 4.

The default hyperparameters of scikit-learn are used. They were **not tuned
on the test set**, because that would make the test accuracy look better than
it really is.
"""
        )

    st.divider()

    # ------------------------------------------------------------------
    # Step 3 - Results on the test set
    # ------------------------------------------------------------------
    st.subheader("Step 3 - Performance on the test set")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    m2.metric("Error rate (1 - accuracy)", f"{error_rate * 100:.2f}%")
    m3.metric("Baseline (always 'no purchase')", f"{baseline_accuracy * 100:.2f}%")
    cv_scores = cross_validate_on_train(ALL_FEATURES)
    m4.metric(
        "5-fold CV accuracy (training set)",
        f"{cv_scores.mean() * 100:.2f}%",
        help=f"Standard deviation over the 5 folds: {cv_scores.std() * 100:.2f} pp",
    )

    cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
    report = pd.DataFrame(
        classification_report(
            y_test,
            y_pred,
            labels=CLASS_ORDER,
            target_names=["No purchase (False)", "Purchase (True)"],
            output_dict=True,
        )
    ).T

    chart, text = st.columns([2, 3])
    with chart:
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["No purchase", "Purchase"],
            yticklabels=["No purchase", "Purchase"],
            ax=ax,
        )
        ax.set_title("Confusion matrix (test set)")
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
        st.pyplot(fig)
        plt.close(fig)
    with text:
        st.markdown("**Precision and recall per class**")
        st.dataframe(report.round(3))

    tn, fp, fn, tp = cm.ravel()
    recall_buyers = tp / (tp + fn)
    precision_buyers = tp / (tp + fp)
    st.markdown(
        f"""
**Interpretation (honest results):**
- The model classifies **{accuracy * 100:.2f}%** of the test sessions
  correctly (error rate {error_rate * 100:.2f}%). This is
  **{(accuracy - baseline_accuracy) * 100:.1f} percentage points above the
  baseline** of always predicting "no purchase". The cross-validation accuracy
  on the training set ({cv_scores.mean() * 100:.2f}% ± {cv_scores.std() * 100:.2f})
  is very similar, so the test result is not a lucky split.
- Because of the class imbalance, accuracy alone hides an important weakness:
  of the {tp + fn} real buyers in the test set, the model finds
  **{tp} ({recall_buyers * 100:.0f}% recall)** and misses {fn}. When it does
  predict a purchase, it is right in **{precision_buyers * 100:.0f}%** of the
  cases (precision).
- For the business use case this is still useful: the sessions flagged as
  "purchase" are mostly real buyers, and a store could focus offers on the
  sessions with a high predicted probability (shown in Tab 6).
"""
    )
# @st.fragment: clicking a button or "Predict" in this tab reruns only this
# function, not the whole app with all its charts, so the tab reacts quickly.
@st.fragment
def prediction_tab():
    st.markdown(
        "Enter the values of a browsing session and click **Predict**. The input "
        "goes through **the same fitted pipeline** as the training and test data "
        "(the one-hot encoder learned on the training set, then the Random "
        "Forest), so it is processed exactly like the data the model learned from."
    )

    # Integer counts get whole-number inputs, the other numeric variables decimals.
    COUNT_FEATURES = ["Administrative", "Informational", "ProductRelated"]
    CODE_FEATURES = ["OperatingSystems", "Browser", "Region", "TrafficType"]
    # Month names in calendar order (the data has no January and April).
    MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    def widget_key(column: str) -> str:
        return f"input_{column}"

    def to_widget_value(column: str, value):
        """Convert a value from the data to the type its input widget expects."""
        if column in COUNT_FEATURES or column in CODE_FEATURES:
            return int(value)  # counts and integer category codes
        if column == "Weekend":
            return bool(value)
        if column in NUMERIC_FEATURES:
            return float(value)
        return value

    def fill_inputs(row: pd.Series) -> None:
        """Write one session into the input widgets (via st.session_state)."""
        for column in ALL_FEATURES:
            st.session_state[widget_key(column)] = to_widget_value(column, row[column])

    def fill_typical() -> None:
        # Default values: median of each numeric variable and most frequent
        # category, both computed on the training set.
        typical = pd.Series(
            {c: X_train[c].median() for c in NUMERIC_FEATURES}
            | {c: X_train[c].mode()[0] for c in CATEGORICAL_FEATURES}
        )
        fill_inputs(typical)
        st.session_state["loaded_example"] = None

    def fill_example(buyer: bool) -> None:
        """Load a random real session of the test set (buyer or non-buyer)."""
        pool = X_test[y_test == buyer]
        fill_inputs(pool.sample(1).iloc[0])
        # Remember the real outcome, to compare it with the prediction.
        st.session_state["loaded_example"] = buyer

    # Fill the form with typical values the first time the tab is shown.
    if widget_key("PageValues") not in st.session_state:
        fill_typical()

    st.markdown("**Quick start** - load values into the form:")
    b1, b2, b3 = st.columns(3)
    b1.button("Typical session (training medians)", on_click=fill_typical, width="stretch")
    b2.button(
        "Random real buyer from the test set",
        on_click=fill_example,
        args=(True,),
        width="stretch",
    )
    b3.button(
        "Random real non-buyer from the test set",
        on_click=fill_example,
        args=(False,),
        width="stretch",
    )

    with st.form("prediction_form"):
        col_pages, col_metrics, col_context = st.columns(3)

        with col_pages:
            st.markdown("**Pages visited and time spent**")
            for column in [
                "Administrative",
                "Administrative_Duration",
                "Informational",
                "Informational_Duration",
                "ProductRelated",
                "ProductRelated_Duration",
            ]:
                is_count = column in COUNT_FEATURES
                st.number_input(
                    column,
                    min_value=0 if is_count else 0.0,
                    step=1 if is_count else 10.0,
                    key=widget_key(column),
                    help=VARIABLE_INFO[column],
                )

        with col_metrics:
            st.markdown("**Google Analytics metrics**")
            for column in ["BounceRates", "ExitRates"]:
                st.slider(
                    column,
                    min_value=0.0,
                    max_value=0.2,  # the maximum value in the data
                    step=0.001,
                    format="%.3f",
                    key=widget_key(column),
                    help=VARIABLE_INFO[column],
                )
            st.number_input(
                "PageValues",
                min_value=0.0,
                step=1.0,
                key=widget_key("PageValues"),
                help=VARIABLE_INFO["PageValues"],
            )
            st.select_slider(
                "SpecialDay",
                options=sorted(X_train["SpecialDay"].unique().tolist()),
                key=widget_key("SpecialDay"),
                help=VARIABLE_INFO["SpecialDay"],
            )

        with col_context:
            st.markdown("**Visit context**")
            st.selectbox(
                "Month", MONTH_ORDER, key=widget_key("Month"), help=VARIABLE_INFO["Month"]
            )
            st.selectbox(
                "VisitorType",
                sorted(X_train["VisitorType"].unique()),
                key=widget_key("VisitorType"),
                help=VARIABLE_INFO["VisitorType"],
            )
            st.selectbox(
                "Weekend", [False, True], key=widget_key("Weekend"), help=VARIABLE_INFO["Weekend"]
            )
            # The category codes offered are exactly those seen in the training set.
            for column in CODE_FEATURES:
                st.selectbox(
                    column,
                    sorted(int(v) for v in X_train[column].unique()),
                    key=widget_key(column),
                    help=VARIABLE_INFO[column],
                )

        submitted = st.form_submit_button("Predict", type="primary", width="stretch")

    if submitted:
        # One-row DataFrame with the same columns (and order) as X_train.
        user_input = pd.DataFrame(
            [{column: st.session_state[widget_key(column)] for column in ALL_FEATURES}]
        )
        prediction = bool(model.predict(user_input)[0])
        # predict_proba returns one column per class, in the order of model.classes_.
        probabilities = dict(zip(model.classes_, model.predict_proba(user_input)[0]))
        p_buy = probabilities[True]

        result, reliability = st.columns([3, 2])
        with result:
            st.subheader("Prediction")
            if prediction:
                st.success(f"### ✅ Purchase\nThe model predicts that this session **ends with a purchase**.")
            else:
                st.error(f"### ❌ No purchase\nThe model predicts that this session **does not end with a purchase**.")

            fig, ax = plt.subplots(figsize=(6, 1.6))
            ax.barh(
                ["No purchase", "Purchase"],
                [probabilities[False], p_buy],
                color=[CLASS_COLORS[False], CLASS_COLORS[True]],
            )
            for i, v in enumerate([probabilities[False], p_buy]):
                ax.text(min(v + 0.01, 0.9), i, f"{v * 100:.1f}%", va="center")
            ax.axvline(0.5, color="red", linestyle="--", linewidth=1)
            ax.set_xlim(0, 1)
            ax.set_xlabel("Predicted probability (share of the 200 trees voting for the class)")
            ax.set_title("Class probabilities")
            st.pyplot(fig)
            plt.close(fig)

        with reliability:
            st.subheader("How reliable is it?")
            st.metric("Model accuracy (test set)", f"{accuracy * 100:.2f}%")
            st.metric("Error rate (test set)", f"{error_rate * 100:.2f}%")
            st.caption(
                f"About {error_rate * 100:.0f} in 100 test sessions were classified "
                f"wrongly. Probabilities close to 50% are less certain than "
                f"probabilities close to 0% or 100%. The model finds about half of "
                f"the real buyers (see Tab 5), so a 'no purchase' prediction with a "
                f"purchase probability of 30-50% still deserves attention."
            )

            real = st.session_state.get("loaded_example")
            if real is not None:
                st.info(
                    f"The loaded test session really ended with "
                    f"**{'a purchase' if real else 'no purchase'}** "
                    f"(valid if you did not change the values). The model "
                    f"was **{'right' if real == prediction else 'wrong'}** here."
                )

        with st.expander("Show what the model received (same pre-processing as the training data)"):
            st.markdown("**Your input** (one row, same columns as the training data):")
            st.dataframe(user_input, hide_index=True)
            encoded_input = model.named_steps["preprocessing"].transform(user_input)
            encoded_names = model.named_steps["preprocessing"].get_feature_names_out()
            encoded_row = pd.Series(encoded_input[0], index=encoded_names)
            st.markdown(
                f"**After the fitted one-hot encoder:** {len(encoded_names)} columns. "
                f"The one-hot columns that are 1 for your input:"
            )
            # Names look like "categorical__Month_Nov"; keep the active ones.
            active = [
                name.split("__", 1)[1]
                for name in encoded_names
                if name.startswith("categorical__") and encoded_row[name] == 1
            ]
            st.write(", ".join(f"`{c}`" for c in active))


with tab6:
    prediction_tab()
