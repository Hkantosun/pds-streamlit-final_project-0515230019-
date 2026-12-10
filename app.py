"""
Long Beach Animal Shelter - Will the animal leave the shelter alive?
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
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Relative path so the app works both locally and on Streamlit Community Cloud.
# The file is a privacy-trimmed copy of the public data, see data/make_dataset.py.
DATA_PATH = "data/longbeach.csv"
TARGET = "was_outcome_alive"
PORTAL_URL = (
    "https://data.longbeach.gov/explore/dataset/"
    "animal-shelter-intakes-and-outcomes/information/"
)
TIDYTUESDAY_URL = (
    "https://github.com/rfordatascience/tidytuesday/tree/main/data/2025/2025-03-04"
)

# Outcome types that are not a real outcome of the shelter stay. These rows
# cannot be labelled reliably, so they are removed (see Tab 3).
NOT_REAL_OUTCOMES = ["duplicate", "missing", "disposal"]

# Geographic area served by the shelter and its neighbours (greater Long Beach /
# Los Angeles / Orange County). Coordinates outside this fixed box are
# geocoding errors. The box is fixed in advance and not learned from the data,
# so using it before the train/test split cannot cause data leakage.
LAT_RANGE = (33.5, 34.2)
LON_RANGE = (-118.6, -117.6)

# Predictive variables, grouped by type. All of them are known on the day the
# animal arrives at the shelter.
NUMERIC_FEATURES = [
    "age_years",
    "intake_year",
    "intake_month",
    "latitude",
    "longitude",
]
CATEGORICAL_FEATURES = [
    "animal_type",
    "sex",
    "intake_condition",
    "intake_type",
    "intake_subtype",
    "primary_color",
    "secondary_color",
    "jurisdiction",
]
ALL_FEATURES = tuple(NUMERIC_FEATURES + CATEGORICAL_FEATURES)

# Short description of every modelling variable.
VARIABLE_INFO = {
    "age_years": "Age of the animal on the intake day, in years (intake date - date of birth)",
    "intake_year": "Year the animal arrived at the shelter (2017-2024)",
    "intake_month": "Month the animal arrived (1 = January ... 12 = December)",
    "latitude": "Latitude of the place where the animal came from (rounded to ~1 km)",
    "longitude": "Longitude of the place where the animal came from (rounded to ~1 km)",
    "animal_type": "Kind of animal: cat, dog, bird, wild, rabbit, reptile, ...",
    "sex": "Male, Female or Unknown",
    "intake_condition": "Health / behaviour condition at intake, e.g. normal, ill severe, injured mild",
    "intake_type": "Why the animal came in: stray, owner surrender, wildlife, confiscate, ...",
    "intake_subtype": "How it came in: over the counter (otc), picked up in the field, police, ...",
    "primary_color": "Main colour of the animal",
    "secondary_color": "Second colour ('none' = single-coloured)",
    "jurisdiction": "City the animal came from (Long Beach or a neighbouring city)",
    TARGET: "TARGET - True if the animal left the shelter alive",
}

# Model settings
TEST_SIZE = 0.2      # 80% training / 20% test
RANDOM_STATE = 42    # fixed seed: same split and same forest on every run
N_TREES = 100        # number of decision trees in the Random Forest
MIN_FREQUENCY = 30   # categories seen less often are grouped as "infrequent"

# One fixed colour and name per class, used in every chart of the app.
CLASS_ORDER = [False, True]
CLASS_COLORS = {False: "#e76f51", True: "#2a9d8f"}
CLASS_NAMES = {False: "Not alive", True: "Alive"}

# ---------------------------------------------------------------------------
# Page configuration (must be the first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Long Beach Animal Shelter Outcomes",
    page_icon="🐾",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Data loading and cleaning
# ---------------------------------------------------------------------------
@st.cache_data
def load_raw(path: str) -> pd.DataFrame:
    """Read the CSV once and cache it, so reruns of the app stay fast."""
    return pd.read_csv(path, parse_dates=["dob", "intake_date", "outcome_date"])


@st.cache_data
def prepare_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Deterministic cleaning steps, explained in Tab 3.

    None of these steps learns a value from the data (no mean, median or
    category list), so they can be applied before the train/test split
    without data leakage. Steps that DO learn from the data (imputation,
    encoding) are inside the model pipeline and fitted on the training set.
    """
    data = raw.copy()

    # 1) Keep only rows with a real, known outcome.
    data = data[data["outcome_type"].notna()]
    data = data[~data["outcome_type"].isin(NOT_REAL_OUTCOMES)]

    # 2) Clean the text columns: repeated spaces ("injured  severe") and a typo.
    for column in data.select_dtypes(include=["object", "str"]).columns:
        data[column] = data[column].str.replace(r"\s+", " ", regex=True).str.strip()
    data["intake_condition"] = data["intake_condition"].replace(
        {"ill moderatete": "ill moderate"}
    )

    # 3) Age on the intake day. A negative age (birth date after the intake
    #    date) is impossible, so it is treated as missing.
    age = (data["intake_date"] - data["dob"]).dt.days / 365.25
    data["age_years"] = age.where(age >= 0)

    # 4) Date parts that are known at intake.
    data["intake_year"] = data["intake_date"].dt.year
    data["intake_month"] = data["intake_date"].dt.month

    # 5) Coordinates outside the served area are geocoding errors -> missing.
    outside = ~(
        data["latitude"].between(*LAT_RANGE) & data["longitude"].between(*LON_RANGE)
    )
    data.loc[outside, ["latitude", "longitude"]] = np.nan

    # 6) "Spayed"/"Neutered" are recorded when the shelter sterilises an animal,
    #    which mostly happens right before an adoption -> information from the
    #    outcome. Only the sex itself is kept.
    data["sex"] = data["sex"].replace({"Neutered": "Male", "Spayed": "Female"})

    # 7) No secondary colour means a single-coloured animal, not missing data.
    data["secondary_color"] = data["secondary_color"].fillna("none")

    keep = list(ALL_FEATURES) + [TARGET, "outcome_type"]
    return data[keep].reset_index(drop=True)


raw_df = load_raw(DATA_PATH)
df = prepare_data(raw_df)


# ---------------------------------------------------------------------------
# Pre-processing used by the model
# ---------------------------------------------------------------------------
def build_preprocessor(
    numeric: list[str] = NUMERIC_FEATURES,
    categorical: list[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """Imputation + one-hot encoding. NOT fitted here.

    In Tab 5 this object is placed inside a Pipeline and fitted on the training
    set only, so the medians, the most frequent categories and the category
    lists are learned from the training data and no test information leaks in.

    - Numeric: missing values -> median of the training set. add_indicator=True
      adds a 0/1 column "age was missing", because a missing age is itself
      informative (mostly wild animals and birds, see Tab 3).
    - Categorical: missing values -> most frequent category, then one-hot
      encoding. Categories seen fewer than MIN_FREQUENCY times are grouped into
      one "infrequent" column, and an unknown category in the user's input is
      treated as infrequent instead of crashing the app.

    The two lists can be shortened to build the same pre-processing for a
    subset of the variables (used for the top-k comparison in Tab 4).
    """
    transformers = []
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="infrequent_if_exist",
                                min_frequency=MIN_FREQUENCY,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                categorical,
            )
        )
    if numeric:
        # No scaling: Random Forest does not need it (see the scale check in Tab 3).
        transformers.append(
            ("numeric", SimpleImputer(strategy="median", add_indicator=True), numeric)
        )
    return ColumnTransformer(transformers=transformers)


# ---------------------------------------------------------------------------
# Train/test split and model training (used in Tabs 4, 5 and 6)
# ---------------------------------------------------------------------------
@st.cache_data
def split_data(data: pd.DataFrame):
    """Split once into 80% training and 20% test data.

    stratify=y keeps the share of each class equal in both sets, and the fixed
    random_state makes the split the same every time the app runs.
    """
    X = data[list(ALL_FEATURES)]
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


# max_entries limits how many fitted models are kept in memory (top-k models
# of Tab 4), so the app stays within the memory limit of Streamlit Cloud.
@st.cache_resource(max_entries=2)
def train_model(features: tuple[str, ...]) -> Pipeline:
    """Fit the pipeline on the TRAINING set only and cache the fitted model.

    The imputers, the one-hot encoder and the trees all learn from
    X_train / y_train; the test set is never seen during fitting.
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


model = train_model(ALL_FEATURES)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
error_rate = 1 - accuracy
# Baseline: always predict the most frequent class of the training set.
majority_class = y_train.mode()[0]
baseline_accuracy = (y_test == majority_class).mean()


def original_variable(encoded_name: str) -> str:
    """Map an encoded column name back to its original variable.

    Examples: "numeric__age_years" -> "age_years",
              "numeric__missingindicator_age_years" -> "age_years",
              "categorical__animal_type_cat" -> "animal_type".
    The transformer prefix is used, so "intake_type" is never mistaken for
    "intake_subtype".
    """
    kind, name = encoded_name.split("__", 1)
    if kind == "numeric":
        return name.removeprefix("missingindicator_")
    return next(c for c in CATEGORICAL_FEATURES if name.startswith(c + "_"))


# ---------------------------------------------------------------------------
# Helper functions for the chart explanations (Tab 2)
# These compute the numbers that are quoted in the explanation text, so the
# text stays correct when the user selects another variable.
# ---------------------------------------------------------------------------
def describe_skewness(series: pd.Series) -> str:
    """Return a short sentence about the shape of a distribution."""
    skew = series.skew()
    if skew > 1:
        shape = (
            "**strongly right-skewed**: most animals have small values and a "
            "few have very large ones (long tail to the right)"
        )
    elif skew > 0.5:
        shape = "**moderately right-skewed**"
    elif skew < -1:
        shape = "**strongly left-skewed**"
    elif skew < -0.5:
        shape = "**moderately left-skewed**"
    else:
        shape = "**roughly symmetric**"
    missing = series.isna().mean() * 100
    return (
        f"The distribution is {shape} (skewness = {skew:.2f}). "
        f"{missing:.1f}% of the values are missing and not shown."
    )


def describe_class_difference(data: pd.DataFrame, column: str) -> str:
    """Compare a numeric variable between the two classes."""
    alive = data.loc[data[TARGET], column].dropna()
    not_alive = data.loc[~data[TARGET], column].dropna()
    # Difference of the class means, measured in standard deviations of the
    # whole column, so different variables can be compared on one scale.
    effect = abs(alive.mean() - not_alive.mean()) / data[column].std()
    if effect > 0.5:
        verdict = (
            "The classes **clearly differ**, so this variable is likely a "
            "**strong predictor** on its own."
        )
    elif effect > 0.2:
        verdict = (
            "The classes **differ moderately**, so this variable is likely "
            "**useful**, but not decisive on its own."
        )
    else:
        verdict = (
            "The two classes **overlap heavily**, so this variable is "
            "probably a **weak predictor** on its own (it may still help in "
            "combination with other variables)."
        )
    return (
        f"Alive: median = {alive.median():.3g}, mean = {alive.mean():.3g}. "
        f"Not alive: median = {not_alive.median():.3g}, "
        f"mean = {not_alive.mean():.3g}. {verdict}"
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
        return "very weak / no"
    direction = "positive" if r > 0 else "negative"
    return f"{level} {direction}"


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🐾 Will this animal leave the shelter alive?")
st.caption(
    "Long Beach Animal Shelter, 2017-2024. A Streamlit app that walks through a "
    "full classification workflow: data overview, visualization, "
    "pre-processing, feature importance, model training and prediction."
)

# ---------------------------------------------------------------------------
# Sidebar - model results (details in Tab 5)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Model performance")
    st.caption(
        f"Random Forest ({N_TREES} trees), evaluated on the test set "
        f"({len(X_test):,} animals)"
    )
    st.metric("Accuracy", f"{accuracy * 100:.2f}%")
    st.metric("Error rate (1 - accuracy)", f"{error_rate * 100:.2f}%")
    st.metric(
        "Baseline accuracy",
        f"{baseline_accuracy * 100:.2f}%",
        help="Accuracy of a model that always predicts 'alive'.",
    )
    st.caption(
        f"The model is {(accuracy - baseline_accuracy) * 100:.1f} percentage "
        f"points better than always guessing 'alive'. Details in Tab 5."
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
        f"""
Animal shelters take in thousands of animals every year - strays, animals
given up by their owners, injured wildlife. Most of them leave the shelter
alive (adopted, returned to their owner, transferred to a rescue group or
released), but in this data about **1 in 5 dies or is euthanised**. In recent
years many shelters in the USA have reported being at or over capacity, so
the staff has to decide quickly where care, foster homes and rescue partners
are needed most.

**Question:** *Using only what is known on the day an animal arrives (kind of
animal, age, health condition, how and where it was found, ...), will it
leave the shelter alive?*

**Who benefits:** shelter staff and veterinarians can spot animals at high
risk at intake and act early (medical treatment, foster placement, contacting
rescue groups); cities can see where and why at-risk animals come in; and in
the end the animals themselves. The model is a **decision-support tool**, not
a decision maker.
"""
    )

    # 2) Dataset source and what one row means
    st.subheader("Dataset")
    st.markdown(
        f"""
- **Name:** Long Beach Animal Shelter - Animal Shelter Intakes and Outcomes
- **Owner:** City of Long Beach Animal Care Services (California, USA),
  published on the city's open-data portal ([link]({PORTAL_URL}))
- **Copy used here:** TidyTuesday, 4 March 2025 ([link]({TIDYTUESDAY_URL})).
  For privacy, the street address, the exact geo point, the animal's name and
  ID were removed and the coordinates rounded to ~1 km before storing the file
  (`data/make_dataset.py`).
- **Each row** is **one shelter stay of one animal**: everything recorded when
  it arrived (intake) and how its stay ended (outcome), from 2017 to 2024.
"""
    )

    # 3) Data preview, shape and data types (file as stored in the repository)
    st.markdown(
        f"**The data as loaded:** {raw_df.shape[0]:,} rows x {raw_df.shape[1]} columns"
    )
    st.dataframe(raw_df.head(20))

    col_types, col_desc = st.columns([1, 2])
    with col_types:
        st.markdown("**Data types**")
        st.dataframe(raw_df.dtypes.astype(str).rename("dtype").to_frame())
    with col_desc:
        st.markdown(
            "**Summary of the numeric modelling variables** (`describe()`, after "
            "the cleaning of Tab 3)"
        )
        st.dataframe(df[NUMERIC_FEATURES].describe().T.round(2))
        st.caption(
            "`age_years`, `intake_year` and `intake_month` are computed from the "
            "dates `dob` and `intake_date` (see Tab 3)."
        )

    # 4) Target and predictive variables
    st.subheader("Target and predictive variables")
    st.markdown(
        f"""
- **Target:** `{TARGET}` - **True** if the animal left the shelter alive,
  **False** if it died or was euthanised. This is a **binary classification**
  problem. The table below shows how the detailed `outcome_type` values map
  to the target.
- **Predictive variables:** {len(ALL_FEATURES)} in total -
  {len(NUMERIC_FEATURES)} numeric and {len(CATEGORICAL_FEATURES)} categorical.
  All of them are **known at intake**. Columns that are only known at the end
  of the stay (outcome date, outcome type, ...) are *not* used, because they
  would reveal the answer (Tab 3).
"""
    )
    variables_table = pd.DataFrame(
        {
            "Variable": list(VARIABLE_INFO.keys()),
            "Role": ["Target" if c == TARGET else "Predictor" for c in VARIABLE_INFO],
            "Type": [
                "Numeric"
                if c in NUMERIC_FEATURES
                else ("Binary" if c == TARGET else "Categorical")
                for c in VARIABLE_INFO
            ],
            "Description": list(VARIABLE_INFO.values()),
        }
    )
    st.dataframe(variables_table, hide_index=True)

    outcome_map = (
        df.groupby("outcome_type")[TARGET]
        .agg(["first", "size"])
        .rename(columns={"first": TARGET, "size": "Animals"})
        .sort_values("Animals", ascending=False)
    )
    with st.expander("How the outcome types map to the target"):
        st.dataframe(outcome_map)

    # 5) Class distribution of the target
    st.subheader("Class distribution of the target")
    class_counts = df[TARGET].value_counts()
    class_share = df[TARGET].value_counts(normalize=True) * 100

    col_chart, col_text = st.columns([3, 2])
    with col_chart:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        bars = ax.bar(
            ["Not alive (False)", "Alive (True)"],
            [class_counts[False], class_counts[True]],
            color=[CLASS_COLORS[False], CLASS_COLORS[True]],
        )
        # Write the count and the percentage on top of each bar.
        for bar, label in zip(bars, CLASS_ORDER):
            ax.annotate(
                f"{class_counts[label]:,} ({class_share[label]:.1f}%)",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha="center",
                va="bottom",
            )
        ax.set_title(f"Number of animals per class of {TARGET}")
        ax.set_xlabel(TARGET)
        ax.set_ylabel("Number of animals")
        ax.set_ylim(0, class_counts.max() * 1.15)
        st.pyplot(fig)
        plt.close(fig)
    with col_text:
        st.markdown(
            f"""
The classes are **imbalanced**: {class_share[True]:.1f}% of the animals left
the shelter alive and {class_share[False]:.1f}% did not.

What this means for the next steps:
- A useless model that always says "alive" would already reach about
  **{class_share[True]:.1f}% accuracy**. Our model must beat this baseline.
- The train/test split will be **stratified**, so both sets keep the same
  class ratio.
- Besides accuracy we will check how many of the at-risk animals the model
  actually finds (recall, Tab 5).
"""
        )

    # 6) Quick data quality facts (handled in detail in Tab 3)
    st.subheader("Data quality at a glance")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Rows in the file", f"{len(raw_df):,}")
    q2.metric("Rows used (real outcome)", f"{len(df):,}")
    q3.metric("Animals with unknown age", f"{int(df['age_years'].isna().sum()):,}")
    q4.metric("Kinds of animals", df["animal_type"].nunique())
    st.caption("Removed rows, missing values and other data problems are handled in Tab 3.")

# --- Tab 2: Data Visualization ----------------------------------------------
with tab2:
    st.markdown(
        "Three chart types are used: a **histogram** (distribution of one "
        "variable), a **box plot** (one variable compared across the two "
        "classes) and a **scatter plot** (relation of two variables, coloured "
        "by class). Because most predictors are categorical, a fourth chart "
        "shows the **share of animals leaving alive per category**. You can "
        "choose the variables; the explanation next to each chart is updated "
        "with the numbers of the selected variable. All charts use the cleaned "
        "data of Tab 3 and only explore it - they do not change what the model "
        "learns from."
    )

    # ------------------------------------------------------------------
    # Chart 1 - Histogram
    # ------------------------------------------------------------------
    st.subheader("1. Histogram - distribution of a numeric variable")
    hist_col = st.selectbox(
        "Variable for the histogram",
        NUMERIC_FEATURES,
        index=NUMERIC_FEATURES.index("age_years"),
        key="hist_col",
    )
    use_log = st.checkbox(
        "Show on a log scale, log(1 + x) - only for display, the data is not changed",
        value=False,
        key="hist_log",
        disabled=hist_col in ("latitude", "longitude"),
    )

    chart, text = st.columns([3, 2])
    with chart:
        plot_df = df[[hist_col, TARGET]].dropna().copy()
        x_label = hist_col
        if use_log and hist_col not in ("latitude", "longitude"):
            # log1p = log(1 + x); it works with zero values.
            plot_df[hist_col] = np.log1p(plot_df[hist_col])
            x_label = f"log(1 + {hist_col})"
        # Whole-number variables get one bin per value.
        discrete = hist_col in ("intake_year", "intake_month")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(
            data=plot_df,
            x=hist_col,
            hue=TARGET,
            hue_order=CLASS_ORDER,
            palette=CLASS_COLORS,
            bins=60 if not discrete else "auto",
            discrete=discrete,
            stat="density",       # density instead of counts ...
            common_norm=False,    # ... each class sums to 1, so the smaller
            element="step",       # "not alive" class is still visible
            ax=ax,
        )
        ax.set_title(f"Distribution of {hist_col} by outcome")
        ax.set_xlabel(x_label)
        ax.set_ylabel("Density (each class scaled separately)")
        st.pyplot(fig)
        plt.close(fig)

    with text:
        st.markdown("**What the chart shows**")
        st.markdown(
            f"The distribution of `{hist_col}` for animals that did not leave "
            f"alive (red) and that left alive (green). "
            + describe_skewness(df[hist_col])
        )
        st.markdown("**What it means for the classification**")
        st.markdown(describe_class_difference(df, hist_col))
        if hist_col == "age_years":
            young = df["age_years"] < 0.25
            st.markdown(
                f"**Key observation:** {young.sum():,} animals "
                f"({young.mean() * 100:.0f}%) are younger than 3 months - "
                f"mostly kittens and puppies (the tall bars on the left). Old "
                f"animals are rare, so the distribution has a long right tail. "
                f"The red curve has more weight at very young ages: newborns "
                f"without a mother are fragile. The peaks at 1, 2, 3, ... years "
                f"appear because the shelter often *estimates* the birth date "
                f"in whole years."
            )
        elif hist_col == "intake_year":
            st.markdown(
                "**Key observation:** intakes dropped strongly in 2020-2021 "
                "(COVID-19 restrictions, fewer field pick-ups) and rose again "
                "afterwards. The share of animals leaving alive changes from "
                "year to year as well."
            )

    st.divider()

    # ------------------------------------------------------------------
    # Chart 2 - Box plot
    # ------------------------------------------------------------------
    st.subheader("2. Box plot - a numeric variable across the two classes")
    box_col = st.selectbox(
        "Variable for the box plot",
        NUMERIC_FEATURES,
        index=NUMERIC_FEATURES.index("age_years"),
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
        ax.set_title(f"{box_col} for animals not leaving / leaving alive")
        ax.set_xticks([0, 1], ["Not alive (False)", "Alive (True)"])
        ax.set_xlabel(TARGET)
        ax.set_ylabel(box_col)
        st.pyplot(fig)
        plt.close(fig)

    with text:
        # Share of outliers with the 1.5 x IQR rule (the same rule the box
        # plot uses to draw the points beyond the whiskers).
        values = df[box_col].dropna()
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        outlier_share = (
            (values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)
        ).mean() * 100

        st.markdown("**What the chart shows**")
        st.markdown(
            f"The box is the middle 50% of the animals, the line in it is the "
            f"median, and the points are outliers (beyond 1.5 x IQR). "
            f"{outlier_share:.1f}% of the known values are outliers for "
            f"`{box_col}`."
        )
        st.markdown("**What it means for the classification**")
        st.markdown(describe_class_difference(df, box_col))
        if box_col == "age_years":
            st.markdown(
                "**Key observation:** the boxes overlap a lot - age alone "
                "separates the classes only weakly. The outliers are old "
                "animals - mostly old dogs and cats, plus a few long-living "
                "reptiles (up to 30 years); they are real, not errors, so they are kept. Random "
                "Forest is not sensitive to them."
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
            index=NUMERIC_FEATURES.index("longitude"),
            key="scatter_x",
        )
    with sc_right:
        y_col = st.selectbox(
            "Y axis",
            NUMERIC_FEATURES,
            index=NUMERIC_FEATURES.index("latitude"),
            key="scatter_y",
        )

    chart, text = st.columns([3, 2])
    with chart:
        plot_df = df[[x_col, y_col, TARGET]].dropna()
        if x_col == y_col:
            # A variable against itself is not a meaningful scatter plot
            # (and the column would appear twice in plot_df). The warning is
            # shown in the text column next to the chart.
            pass
        elif {x_col, y_col} == {"latitude", "longitude"}:
            # Many animals share the same rounded location: one point per
            # location, size = number of animals, colour = share leaving alive.
            plot_df = (
                plot_df.groupby(["longitude", "latitude"])[TARGET]
                .agg(["mean", "size"])
                .reset_index()
            )
            fig, ax = plt.subplots(figsize=(7, 5))
            points = ax.scatter(
                plot_df[x_col],
                plot_df[y_col],
                s=np.clip(plot_df["size"], 5, 400),
                c=plot_df["mean"],
                cmap="RdYlGn",
                vmin=0,
                vmax=1,
                alpha=0.8,
                edgecolors="grey",
                linewidths=0.3,
            )
            fig.colorbar(points, ax=ax, label="Share of animals leaving alive")
            ax.set_title("Where the animals came from (point size = number of animals)")
        else:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            # Small random jitter, because year and month only take whole numbers.
            jitter = np.random.default_rng(0).uniform(-0.3, 0.3, size=(len(plot_df), 2))
            jx = plot_df[x_col] + (jitter[:, 0] if x_col in ("intake_year", "intake_month") else 0)
            jy = plot_df[y_col] + (jitter[:, 1] if y_col in ("intake_year", "intake_month") else 0)
            for cls in CLASS_ORDER:  # "Alive" is drawn last, i.e. on top
                mask = plot_df[TARGET] == cls
                ax.scatter(
                    jx[mask], jy[mask], s=8, alpha=0.35,
                    color=CLASS_COLORS[cls], label=CLASS_NAMES[cls],
                )
            ax.legend(title=TARGET)
            ax.set_title(f"{y_col} vs {x_col}, coloured by outcome")
        if x_col != y_col:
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
                f"The Pearson correlation between `{x_col}` and `{y_col}` is "
                f"**r = {r:.2f}** ({describe_correlation(r)} relationship)."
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
            if {x_col, y_col} == {"latitude", "longitude"}:
                n_places = df[["latitude", "longitude"]].dropna().drop_duplicates().shape[0]
                st.markdown(
                    f"**Key observation:** this is a map of the {n_places} "
                    f"rounded locations the animals came from. Most animals come "
                    f"from the dense centre of Long Beach (big points). Green and "
                    f"red points are mixed all over the area - the location alone "
                    f"does not decide the outcome, but some areas have lower "
                    f"shares, so it can help together with other variables."
                )

    st.divider()

    # ------------------------------------------------------------------
    # Chart 4 - Share of animals leaving alive per category
    # ------------------------------------------------------------------
    st.subheader("4. Bar chart - share of animals leaving alive per category")
    bar_col = st.selectbox(
        "Categorical variable",
        CATEGORICAL_FEATURES,
        index=CATEGORICAL_FEATURES.index("intake_condition"),
        key="bar_col",
    )
    rates = (
        df.groupby(bar_col)[TARGET]
        .agg(["mean", "size"])
        .rename(columns={"mean": "Share alive", "size": "Animals"})
    )
    rates = rates[rates["Animals"] >= MIN_FREQUENCY]
    # Variables with many categories: show the 15 most common ones.
    rates = rates.nlargest(15, "Animals").sort_values("Share alive")

    chart, text = st.columns([3, 2])
    with chart:
        fig, ax = plt.subplots(figsize=(7, max(3, 0.32 * len(rates) + 1)))
        ax.barh(
            rates.index.astype(str),
            rates["Share alive"] * 100,
            color=plt.cm.RdYlGn(rates["Share alive"]),
        )
        ax.axvline(
            df[TARGET].mean() * 100, color="black", linestyle="--",
            label=f"All animals ({df[TARGET].mean() * 100:.1f}%)",
        )
        ax.set_xlim(0, 100)
        ax.set_xlabel("Animals leaving alive (%)")
        ax.set_title(f"Share leaving alive by {bar_col}")
        ax.legend(loc="lower right")
        st.pyplot(fig)
        plt.close(fig)
    with text:
        low, high = rates.index[0], rates.index[-1]
        st.markdown("**What the chart shows**")
        st.markdown(
            f"For each category of `{bar_col}` with at least {MIN_FREQUENCY} "
            f"animals (at most the 15 most common ones), the share that left the "
            f"shelter alive. The dashed line is the average of all animals."
        )
        st.markdown("**What it means for the classification**")
        spread = (rates["Share alive"].max() - rates["Share alive"].min()) * 100
        st.markdown(
            f"The lowest share is **{low}** ({rates.loc[low, 'Share alive'] * 100:.0f}%), "
            f"the highest **{high}** ({rates.loc[high, 'Share alive'] * 100:.0f}%) - "
            f"a spread of {spread:.0f} percentage points. "
            + (
                "Such a large spread means the variable is likely an important predictor."
                if spread > 30
                else "The spread is small, so the variable is likely less important."
            )
        )
        if bar_col == "intake_condition":
            st.markdown(
                "**Key observation:** the health condition at intake is the "
                "clearest signal. Animals arriving *ill severe* or *injured "
                "severe* leave alive far less often than *normal* ones. This is "
                "expected: severely ill or injured animals are the ones that "
                "die or are euthanised for medical reasons."
            )
        elif bar_col == "animal_type":
            st.markdown(
                "**Key observation:** wild animals and 'other' animals leave "
                "alive much less often than cats and dogs; more than 9 in 10 "
                "dogs leave alive. Wild animals often arrive injured, and a release back "
                "to the wild is only possible if they recover fully."
            )

# --- Tab 3: Data Pre-processing ---------------------------------------------
with tab3:
    st.info(
        "**Data leakage note.** Steps 1-2 below are *fixed rules* that do not "
        "learn anything from the data (removing columns and impossible values, "
        "fixing typos), so they are applied to the whole dataset before the "
        "split. Every step that *learns* from the data - the median and most "
        "frequent values used for imputation and the category lists of the "
        "one-hot encoder - is only *demonstrated* on the whole data here. For "
        "the model it is placed inside a scikit-learn `Pipeline` and **fitted "
        "on the training set only** in Tab 5; the same fitted pipeline is then "
        "applied to the test set and to the user's input in Tab 6."
    )

    # ------------------------------------------------------------------
    # Step 1 - Cleaning: rows, columns, typos
    # ------------------------------------------------------------------
    st.subheader("Step 1 - Data cleaning: which rows and columns can be used?")
    unknown_outcome = int(raw_df["outcome_type"].isna().sum())
    not_real = raw_df["outcome_type"].isin(NOT_REAL_OUTCOMES)
    st.markdown(
        f"""
**Rows.** {unknown_outcome} animals have no outcome yet, and
{int(not_real.sum())} rows have an outcome that is not a real end of the stay
(`duplicate` record, animal `missing`, `disposal` of an animal that arrived
dead). Their target cannot be set reliably, so they are removed:
**{len(raw_df):,} -> {len(df):,} rows**.

**Columns.** A predictor must be known **on the day the animal arrives**.
Columns recorded at the end of the stay describe the answer itself - using them
would be data leakage and the model would look perfect but be useless:
"""
    )
    dropped = pd.DataFrame(
        {
            "Column": [
                "outcome_type", "outcome_subtype", "outcome_date",
                "outcome_is_dead", "reason_for_intake", "dob", "intake_date",
            ],
            "Why it is not used as a predictor": [
                "Defines the target (adoption, euthanasia, ...)",
                "Detail of the outcome - only known at the end",
                "Known only at the end (length of stay would leak the outcome)",
                "Exactly the opposite of the target",
                f"{raw_df['reason_for_intake'].isna().mean() * 100:.0f}% missing - too little information",
                "Replaced by age_years (age on the intake day)",
                "Replaced by intake_year and intake_month",
            ],
        }
    )
    st.dataframe(dropped, hide_index=True)

    left, right = st.columns(2)
    with left:
        st.markdown("**A hidden leak in `sex`**")
        sex_check = (
            raw_df.groupby("sex")[TARGET].mean().mul(100).round(1).rename("Left alive (%)")
        )
        st.dataframe(sex_check)
        st.markdown(
            "'Spayed' and 'Neutered' animals left alive in almost all cases. The "
            "shelter sterilises animals mostly **right before adoption**, so this "
            "value is written at the end of the stay. Therefore only the sex is "
            "kept: Spayed -> Female, Neutered -> Male."
        )
    with right:
        st.markdown("**Typos in the text columns**")
        before_conditions = sorted(raw_df["intake_condition"].dropna().unique())
        typos = [c for c in before_conditions if "  " in c or c == "ill moderatete"]
        st.dataframe(
            pd.DataFrame(
                {
                    # repr() shows the quotes, so the double spaces are visible.
                    "Before": [repr(c) for c in typos],
                    "After": [
                        repr(" ".join(c.split()).replace("ill moderatete", "ill moderate"))
                        for c in typos
                    ],
                }
            ),
            hide_index=True,
        )
        st.markdown(
            "Several labels contain double spaces and one has a typo. They are "
            "fixed in all text columns, so the labels are clean and match what "
            "a user selects in the prediction form (Tab 6), where a label with a "
            "different spelling would be an unknown category."
        )

    st.divider()

    # ------------------------------------------------------------------
    # Step 2 - Missing and impossible values, imputation
    # ------------------------------------------------------------------
    st.subheader("Step 2 - Missing values, impossible values and imputation")
    raw_age = (raw_df["intake_date"] - raw_df["dob"]).dt.days / 365.25
    raw_kept = raw_df["outcome_type"].notna() & ~raw_df["outcome_type"].isin(NOT_REAL_OUTCOMES)
    negative_ages = int((raw_age[raw_kept] < 0).sum())
    raw_outside = ~(
        raw_df["latitude"].between(*LAT_RANGE) & raw_df["longitude"].between(*LON_RANGE)
    )
    outside_coords = int(raw_outside[raw_kept].sum())

    missing = df[list(ALL_FEATURES)].isna().sum().rename("Missing values").to_frame()
    missing["Share (%)"] = (missing["Missing values"] / len(df) * 100).round(2)
    missing = missing[missing["Missing values"] > 0]

    chart, text = st.columns([1, 1])
    with chart:
        st.markdown("**Missing values in the predictors (after Step 1)**")
        st.dataframe(missing)
    with text:
        st.markdown(
            f"""
**Where do they come from?**
- `age_years`: the birth date is unknown (mostly for birds and wild animals),
  plus **{negative_ages} impossible negative ages** (birth date after the
  intake date) that were set to missing.
- `latitude` / `longitude`: **{outside_coords} locations** lie outside the
  served area (e.g. in Florida or Northern California) - geocoding errors,
  set to missing. The area is a fixed box, not learned from the data.
- `intake_subtype`: a few empty cells.
- `secondary_color` empty means *single-coloured*; it was filled with `none`,
  which is a real category, not an estimate.
"""
        )

    age_missing = df["age_years"].isna()
    st.markdown(
        f"""
**Is a missing age random?** No. Animals with unknown age left alive in
**{df.loc[age_missing, TARGET].mean() * 100:.1f}%** of the cases, animals with
known age in **{df.loc[~age_missing, TARGET].mean() * 100:.1f}%**. So the fact
that the age is missing carries information.

**Decision (imputation):**
- Numeric variables: fill with the **median** of the training set - the
  median is robust to the strongly skewed age distribution (Tab 2), the mean
  would be pulled up by the few very old animals. With `add_indicator=True` an
  extra 0/1 column is added for every numeric variable with missing values
  (`missingindicator_age_years`, and the same for `latitude` / `longitude`),
  so the information "this value was unknown" is kept.
- Categorical variables: fill with the **most frequent category** of the
  training set (only {int(df['intake_subtype'].isna().sum())} empty cells in
  `intake_subtype`). The imputer is also part of the pipeline for the other
  categorical variables, so an empty value in new data cannot crash the model.
"""
    )

    # Demonstration only: fit the imputer on the whole data to show the effect.
    demo_imputer = SimpleImputer(strategy="median", add_indicator=True)
    imputed = pd.DataFrame(
        demo_imputer.fit_transform(df[NUMERIC_FEATURES]),
        columns=demo_imputer.get_feature_names_out(),
    )
    before, after = st.columns(2)
    with before:
        st.markdown("**Before imputation** - `age_years`")
        st.dataframe(df["age_years"].describe().round(2).to_frame("before"))
    with after:
        st.markdown("**After median imputation** - `age_years`")
        st.dataframe(imputed["age_years"].describe().round(2).to_frame("after"))
    st.caption(
        f"The count rises to {len(df):,} (no missing values left); the median "
        f"stays the same and the spread shrinks slightly, because all filled "
        f"values sit at the median. Indicator column added: "
        f"{', '.join(c for c in imputed.columns if c.startswith('missingindicator'))}."
    )

    st.divider()

    # ------------------------------------------------------------------
    # Step 3 - Correlation analysis with a heatmap
    # ------------------------------------------------------------------
    st.subheader("Step 3 - Correlation analysis of the numeric variables")
    corr = df[NUMERIC_FEATURES].corr()

    chart, text = st.columns([3, 2])
    with chart:
        fig, ax = plt.subplots(figsize=(6.5, 5))
        # Hide the upper triangle: it is a mirror of the lower one.
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(
            corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            vmin=-1, vmax=1, linewidths=0.5,
            cbar_kws={"label": "Pearson correlation (r)"}, ax=ax,
        )
        ax.set_title("Correlation heatmap of the numeric predictors")
        st.pyplot(fig)
        plt.close(fig)

    with text:
        pairs = (
            corr.where(np.triu(np.ones_like(corr, dtype=bool), k=1))
            .stack()
            .rename("r")
            .reset_index()
            .rename(columns={"level_0": "Variable 1", "level_1": "Variable 2"})
        )
        pairs = pairs.reindex(pairs["r"].abs().sort_values(ascending=False).index)
        st.markdown("**The strongest pairs**")
        st.dataframe(pairs.head(4).round(2), hide_index=True)
        top_pair = pairs.iloc[0]
        st.markdown(
            f"""
**Interpretation:** the strongest correlation is only |r| =
{abs(top_pair['r']):.2f} (`{top_pair['Variable 1']}` and
`{top_pair['Variable 2']}`). All pairs are close to 0: **no two numeric
variables are redundant**, each one adds its own information.

**Decision:** all numeric variables are kept. PCA is not needed (there are no
groups of highly correlated variables to compress).
"""
        )

    st.divider()

    # ------------------------------------------------------------------
    # Step 4 - Encoding of the categorical variables
    # ------------------------------------------------------------------
    st.subheader("Step 4 - One-hot encoding with grouping of rare categories")
    n_categories = df[CATEGORICAL_FEATURES].nunique().rename("Categories")
    st.markdown(
        f"""
scikit-learn models only accept numbers, so the {len(CATEGORICAL_FEATURES)}
text variables are **one-hot encoded**: every category becomes its own 0/1
column. Some variables have **many rare categories** (e.g.
{n_categories['primary_color']} colours, many of them seen only a few times).
A column for a colour that appears 3 times cannot teach the model anything
and only adds noise, so categories seen fewer than **{MIN_FREQUENCY} times**
are grouped into one `infrequent_sklearn` column (`min_frequency={MIN_FREQUENCY}`).
"""
    )

    # Demonstration only: fit the encoder on the whole data to show the result.
    demo_preprocessor = build_preprocessor()
    encoded = demo_preprocessor.fit_transform(df[list(ALL_FEATURES)])
    # get_feature_names_out() returns names like "categorical__animal_type_cat";
    # the prefix before "__" is removed to make the table easier to read.
    encoded_names = [n.split("__", 1)[1] for n in demo_preprocessor.get_feature_names_out()]
    encoded_df = pd.DataFrame(encoded, columns=encoded_names)
    onehot_cols = demo_preprocessor.named_transformers_["categorical"].named_steps[
        "onehot"
    ].get_feature_names_out(CATEGORICAL_FEATURES)
    columns_per_variable = pd.Series(
        [sum(n.startswith(c + "_") for n in onehot_cols) for c in CATEGORICAL_FEATURES],
        index=CATEGORICAL_FEATURES,
        name="Columns",
    )

    before, after = st.columns([2, 3])
    with before:
        st.markdown("**Before -> after:** categories per variable and 0/1 columns after encoding")
        st.dataframe(pd.concat([n_categories, columns_per_variable], axis=1), width="content")
    with after:
        type_cols = [c for c in encoded_names if c.startswith("animal_type_")]
        st.markdown("**After** - the `animal_type` columns of the first 5 rows")
        st.dataframe(
            pd.concat(
                [df["animal_type"].head(5).rename("animal_type (before)"),
                 encoded_df[type_cols].head(5).astype(int)],
                axis=1,
            ),
            hide_index=True,
        )
        st.markdown(
            f"""
The predictor table grows from **{len(ALL_FEATURES)} columns** to
**{len(encoded_names)} columns**. Without grouping it would have
{int(n_categories.sum()) + len(NUMERIC_FEATURES) + sum(c.startswith('missingindicator') for c in encoded_names)} columns. The encoder uses
`handle_unknown="infrequent_if_exist"`: a category that never appeared in the
training data (e.g. a new colour typed by the user in Tab 6) is treated as
*infrequent* instead of crashing the app.
"""
        )

    st.divider()

    # ------------------------------------------------------------------
    # Step 5 - Scale check
    # ------------------------------------------------------------------
    st.subheader("Step 5 - Scale check: is normalization needed?")
    ranges = df[NUMERIC_FEATURES].agg(["min", "max", "mean", "std"]).T
    ranges["range"] = ranges["max"] - ranges["min"]

    chart, text = st.columns([3, 2])
    with chart:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        # One horizontal bar per variable: the width is its range (max - min).
        ranges_sorted = ranges.sort_values("range")
        ax.barh(ranges_sorted.index, ranges_sorted["range"], color="#457b9d")
        for i, value in enumerate(ranges_sorted["range"]):
            ax.text(value, i, f" {value:.2f}", va="center")
        ax.set_xlim(0, ranges_sorted["range"].max() * 1.2)
        ax.set_title("Range (max - min) of each numeric variable")
        ax.set_xlabel("Range")
        st.pyplot(fig)
        plt.close(fig)
    with text:
        st.dataframe(ranges[["min", "max", "range"]].round(2), width="content")

    st.markdown(
        """
**What we see:** the scales are very different - `age_years` spans 30
years with a long tail of outliers (old animals), `intake_month` 11 units and
`intake_year` 7, while `latitude` and `longitude` vary by less than 1 degree.
The values also sit on different levels (`intake_year` around 2020,
`longitude` around -118).

**Decision: no normalization / standardization.** We use a **Random Forest**
(see Tab 5). Its decision trees split one variable at a time with a threshold
(e.g. "`age_years` < 0.2?"), so the result does not change if a variable is
multiplied or shifted - the scale does not matter. A distance-based model such
as **kNN would need scaling**: there, a difference of 10 years of age would
count hundreds of times more than a difference of 0.05 degrees in location,
so `age_years` would dominate every distance and the location would hardly
matter. For the same reason the **outliers in age are
kept**: they are real old animals, and tree splits are not pulled by extreme
values the way a mean or a distance is.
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
                "Rows without a real outcome", "Outcome columns", "sex",
                "Typos / spaces", "Missing & impossible values", "Correlation",
                "Categorical encoding", "Scaling", "Outliers (age)",
            ],
            "Finding": [
                f"{len(raw_df) - len(df)} rows",
                "Describe the target (leakage)",
                "Spayed/Neutered written at the end of the stay",
                "Double spaces and a typo in the labels",
                f"Age {df['age_years'].isna().mean() * 100:.0f}% missing (not at random), wrong coordinates",
                "No redundant numeric pairs",
                f"{len(CATEGORICAL_FEATURES)} variables, up to {n_categories.max()} categories",
                "Very different ranges",
                "Real old animals",
            ],
            "Where / decision": [
                "Removed before the split (fixed rule)",
                "Not used as predictors",
                "Reduced to Male / Female / Unknown",
                "Fixed before the split (fixed rule)",
                "Pipeline: median / most frequent + missing indicator, fitted on train",
                "All variables kept, no PCA",
                f"Pipeline: OneHotEncoder(min_frequency={MIN_FREQUENCY}), fitted on train",
                "Not needed for Random Forest",
                "Kept",
            ],
        }
    )
    st.dataframe(summary, hide_index=True)

# --- Tab 4: Feature Importance & Selection ----------------------------------
with tab4:
    st.markdown(
        f"""
Which predictive variables matter most for the outcome? Three techniques are
used, each chosen for the data type it fits:

| Technique | Applied to | Why |
|---|---|---|
| **Random Forest feature importance** | all {len(ALL_FEATURES)} variables | It comes from the model we actually use (Tab 5) and handles numeric and categorical variables together. |
| **Chi-squared test** | the {len(CATEGORICAL_FEATURES)} categorical variables | Tests whether a category (e.g. the intake condition) and the target are related. |
| **Correlation coefficient** | the {len(NUMERIC_FEATURES)} numeric variables | Measures the linear relation of each numeric variable with the target (True = 1, False = 0). |

All three are computed on the **training set only** ({len(X_train):,} animals),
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
    # One-hot encoding splits e.g. animal_type into several columns; their
    # importances (and the missing-value indicators) are summed to get one
    # value per original variable.
    rf_importance = (
        raw_importance.groupby([original_variable(n) for n in encoded_names])
        .sum()
        .sort_values(ascending=False)
        .rename("Importance")
    )
    rf_table = rf_importance.to_frame()
    rf_table["Rank"] = range(1, len(rf_table) + 1)

    chart, text = st.columns([3, 2])
    with chart:
        fig, ax = plt.subplots(figsize=(7, 5))
        colors = ["#2a9d8f" if v in NUMERIC_FEATURES else "#e9c46a" for v in rf_importance.index]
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
        # Contingency table: how many animals of each class in every category.
        table = pd.crosstab(X_train[col], y_train)
        chi2_stat, p_value, dof, _ = chi2_contingency(table)
        # Cramer's V = sqrt(chi2 / (n * (min(rows, columns) - 1))) is the
        # strength of the relation on a 0-1 scale (with 2 classes: sqrt(chi2 / n)).
        cramers_v = np.sqrt(chi2_stat / (table.values.sum() * (min(table.shape) - 1)))
        chi_rows.append(
            {"Variable": col, "Chi-squared": chi2_stat, "df": dof,
             "p-value": p_value, "Cramer's V": cramers_v}
        )
    chi_table = (
        pd.DataFrame(chi_rows).sort_values("Cramer's V", ascending=False).reset_index(drop=True)
    )
    chi_table["Related to the target? (p < 0.05)"] = np.where(
        chi_table["p-value"] < 0.05, "Yes", "No"
    )

    chart, text = st.columns([3, 2])
    with chart:
        fig, ax = plt.subplots(figsize=(7, 4))
        bar_colors = np.where(chi_table["p-value"] < 0.05, "#e9c46a", "#cccccc")
        ax.barh(chi_table["Variable"], chi_table["Cramer's V"], color=bar_colors)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title("Strength of the relation with the target (chi-squared test)")
        ax.set_xlabel("Cramer's V  (0 = no relation, 1 = perfect relation)")
        st.pyplot(fig)
        plt.close(fig)
    with text:
        show = chi_table.copy()
        show["Chi-squared"] = show["Chi-squared"].round(1)
        show["Cramer's V"] = show["Cramer's V"].round(3)
        show["p-value"] = show["p-value"].map(lambda v: f"{v:.1e}")
        st.dataframe(show, hide_index=True)
        st.caption(
            "With more than 20,000 animals almost every relation is 'significant' "
            "(p-values so small that they are rounded to 0), so the p-value cannot "
            "rank the variables. Cramer's V measures how *strong* the relation is "
            "and is used for the ranking. All bars are yellow = p < 0.05."
        )

    st.divider()

    # ------------------------------------------------------------------
    # Technique 3 - Correlation of the numeric variables with the target
    # ------------------------------------------------------------------
    st.subheader("3. Correlation coefficient with the target (numeric variables)")
    target_corr = X_train[NUMERIC_FEATURES].corrwith(y_train.astype(int)).rename("r").to_frame()
    target_corr["|r|"] = target_corr["r"].abs()
    target_corr = target_corr.sort_values("|r|", ascending=False)

    chart, text = st.columns([3, 2])
    with chart:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.barh(
            target_corr.index,
            target_corr["r"],
            color=np.where(target_corr["r"] > 0, CLASS_COLORS[True], CLASS_COLORS[False]),
        )
        ax.axvline(0, color="black", linewidth=0.8)
        ax.invert_yaxis()
        ax.set_title("Correlation of each numeric variable with the target")
        ax.set_xlabel("Pearson r  (green = more often alive, red = less often)")
        st.pyplot(fig)
        plt.close(fig)
    with text:
        st.dataframe(target_corr.round(3))
        st.caption("Missing values are left out of each correlation.")

    st.divider()

    # ------------------------------------------------------------------
    # Interpretation and comparison
    # ------------------------------------------------------------------
    st.subheader("Interpretation - do the rankings make sense?")
    top_var = rf_importance.index[0]
    chi_top = chi_table["Variable"].iloc[0]
    v = chi_table.set_index("Variable")["Cramer's V"]
    rank = rf_table["Rank"].to_dict()
    max_abs_r = target_corr["|r|"].max()
    age_bands = df.groupby(
        pd.cut(df["age_years"], [-0.01, 0.1, 1, 3, 8, 40],
               labels=["< 5 weeks", "5 weeks - 1 year", "1-3 years", "3-8 years", "> 8 years"])
    )[TARGET].mean() * 100
    st.markdown(
        f"""
**Most important - all techniques agree:** **`{top_var}`** is first in the
Random Forest ranking (importance {rf_importance.iloc[0]:.2f}) and
`{chi_top}` has by far the strongest relation in the chi-squared test
(Cramer's V = {v.iloc[0]:.2f}). This matches the bar chart in Tab 2: animals
that arrive *ill severe* or *injured severe* leave alive far less often. It
makes sense - the health state on arrival is the main reason for medical
euthanasia.

**Next in the chi-squared test:** `sex` (V = {v['sex']:.2f}), `animal_type`
(V = {v['animal_type']:.2f}) and `intake_type` (V = {v['intake_type']:.2f}).
`sex` matters because the category *Unknown* marks animals whose sex was not
checked - mostly birds, wildlife and very young kittens. These three variables
describe nearly the same group (wild animals brought in as *wildlife* with
unknown sex), so in the forest they **share** their importance and each one
ranks lower (ranks {rank['sex']}, {rank['animal_type']} and {rank['intake_type']}).

**Age:** `age_years` is rank {rank['age_years']} in the forest, but its
linear correlation with the target is almost 0 (r =
{target_corr.loc['age_years', 'r']:.3f}). The reason is that the effect is
**not a straight line**: {age_bands.iloc[0]:.0f}% of the animals younger than
5 weeks leave alive, {age_bands.iloc[2]:.0f}% of the 1-3 year olds and
{age_bands.iloc[4]:.0f}% of the animals older than 8 years. A tree can model
such a curve, a correlation coefficient cannot.

**Where the techniques disagree:** `primary_color`, `longitude`,
`intake_month` and `latitude` are ranks {rank['primary_color']} to
{max(rank['longitude'], rank['intake_month'], rank['latitude'])} in the
forest, although their correlation with the target is below
{max_abs_r:.2f} and the colour has only a weak relation (V =
{v['primary_color']:.2f}). Impurity-based RF importance is known to favour
variables with **many possible split points** (continuous values, many
categories): the trees can always find *some* split that fits the training
data, even if it is noise. The feature selection below confirms this - adding
these variables to `{top_var}` does not help much on new data. This is why
more than one technique is compared.
"""
    )

    st.divider()

    # ------------------------------------------------------------------
    # Optional: feature selection with the top-k variables
    # ------------------------------------------------------------------
    st.subheader("Feature selection: is a smaller model just as good?")
    k = st.slider(
        "Number of top variables (k) from the RF ranking",
        min_value=1, max_value=len(ALL_FEATURES), value=5, key="top_k",
    )
    top_k = rf_importance.index[:k].tolist()
    # The top-k model is trained exactly like the full one (training set only).
    top_k_model = train_model(tuple(top_k))
    top_k_accuracy = accuracy_score(y_test, top_k_model.predict(X_test[top_k]))

    c1, c2, c3 = st.columns(3)
    c1.metric(f"Accuracy with top {k} variables", f"{top_k_accuracy * 100:.2f}%")
    c2.metric(f"Accuracy with all {len(ALL_FEATURES)} variables", f"{accuracy * 100:.2f}%")
    c3.metric("Difference", f"{(top_k_accuracy - accuracy) * 100:+.2f} pp")
    st.caption(f"Top {k}: " + ", ".join(f"`{v}`" for v in top_k))
    one_var_accuracy = accuracy_score(
        y_test, train_model((top_var,)).predict(X_test[[top_var]])
    )
    st.markdown(
        f"""
**Decision: the final model uses all {len(ALL_FEATURES)} variables.** Move the
slider: `{top_var}` alone already beats the baseline
({one_var_accuracy * 100:.1f}% vs {baseline_accuracy * 100:.1f}%), but the
next variables of the RF ranking (colour, location, month) add little or even
make the model slightly worse - the bias described above. The full model is
clearly the most accurate: the information about the outcome is **spread over
many variables** (kind of animal, sex, how it came in, ...) that only work
together. **PCA is not used**: the numeric variables are not correlated with
each other (Tab 3), and principal components would make the model much harder
to explain.
"""
    )

# --- Tab 5: Classification Model --------------------------------------------
with tab5:
    # ------------------------------------------------------------------
    # Step 1 - Train/test split
    # ------------------------------------------------------------------
    st.subheader("Step 1 - Train/test split")
    split_table = pd.DataFrame(
        {
            "Animals": [len(X_train), len(X_test)],
            "Share of all data": [
                f"{len(X_train) / len(df) * 100:.0f}%",
                f"{len(X_test) / len(df) * 100:.0f}%",
            ],
            "Not alive (False)": [int((~y_train).sum()), int((~y_test).sum())],
            "Share alive": [f"{y_train.mean() * 100:.1f}%", f"{y_test.mean() * 100:.1f}%"],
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
`stratify=y`, so both sets keep the same share of animals leaving alive. The
model learns only from the training set; the test set is used once, at the
end, to measure how well the model works on animals it has never seen.
"""
        )

    st.divider()

    # ------------------------------------------------------------------
    # Step 2 - The model and why it was chosen
    # ------------------------------------------------------------------
    st.subheader("Step 2 - Model: Random Forest in a leakage-free Pipeline")
    code_area, text = st.columns([1, 1])
    with code_area:
        st.code(
            f"""Pipeline([
  ("preprocessing", ColumnTransformer([
      ("categorical", Pipeline([
          ("impute", SimpleImputer(strategy="most_frequent")),
          ("onehot", OneHotEncoder(
              handle_unknown="infrequent_if_exist",
              min_frequency={MIN_FREQUENCY})),
      ]), {len(CATEGORICAL_FEATURES)} categorical columns),
      ("numeric", SimpleImputer(strategy="median",
                                add_indicator=True),
       {len(NUMERIC_FEATURES)} numeric columns),
  ])),
  ("classifier", RandomForestClassifier(
      n_estimators={N_TREES}, random_state={RANDOM_STATE})),
])

model.fit(X_train, y_train)   # learns from the training set only
model.predict(X_test)         # same steps, applied unchanged""",
            language="python",
            wrap_lines=True,
        )
    with text:
        st.markdown(
            f"""
**Why a Pipeline?** The imputers learn medians and most frequent values, the
encoder learns the category list. Inside the Pipeline they are fitted together
with the model on the **training set only**, and exactly the same fitted steps
are applied to the test set and to the user's input in Tab 6. Nothing from the
test set is used while training, so there is **no data leakage**. No scaler is
needed (Tab 3: Random Forest is not sensitive to scale).

**Why Random Forest and not kNN?**
- Most predictors are categorical; after one-hot encoding there are many 0/1
  columns next to numeric columns with very different scales (Tab 3). Trees
  split one variable at a time, so they need no scaling and handle this mix
  well. kNN measures distances, which are hard to define for such a mix and
  would be dominated by wide-range variables such as `age_years`.
- The effects are not linear (e.g. very young *and* very old animals are at
  higher risk; a severe condition matters a lot for wildlife) - trees capture
  such interactions automatically.
- An ensemble of {N_TREES} trees, each trained on a random sample of rows and
  variables, is much less prone to overfitting than a single tree.
- It provides the feature importances used in Tab 4.

The default hyperparameters of scikit-learn are used ({N_TREES} trees,
fully grown); only `random_state` is fixed, so the result is the same on every
run. Nothing was **tuned on the test set**, because that would make the test
accuracy look better than it really is.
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
    m3.metric("Baseline (always 'alive')", f"{baseline_accuracy * 100:.2f}%")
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
            target_names=["Not alive (False)", "Alive (True)"],
            output_dict=True,
        )
    ).T

    chart, text = st.columns([2, 3])
    with chart:
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Not alive", "Alive"], yticklabels=["Not alive", "Alive"],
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

    # ravel() of a 2x2 matrix with labels [False, True]:
    # [[F->F, F->T], [T->F, T->T]]; here "at risk" = not alive = False.
    caught, missed, false_alarm, _ = cm.ravel()
    recall_risk = caught / (caught + missed)
    precision_risk = caught / (caught + false_alarm)
    st.markdown(
        f"""
**Interpretation (honest results):**
- The model classifies **{accuracy * 100:.2f}%** of the test animals
  correctly (error rate {error_rate * 100:.2f}%). This is
  **{(accuracy - baseline_accuracy) * 100:.1f} percentage points above the
  baseline** of always predicting "alive". The cross-validation accuracy on
  the training set ({cv_scores.mean() * 100:.2f}% ± {cv_scores.std() * 100:.2f})
  is very similar, so the test result is not a lucky split.
- Because of the class imbalance, accuracy alone hides the most important
  question for a shelter: *does the model find the animals at risk?* Of the
  {caught + missed} animals in the test set that did not leave alive, the model
  finds **{caught} ({recall_risk * 100:.0f}% recall)** and misses {missed}. When
  it warns "not alive", it is right in **{precision_risk * 100:.0f}%** of the
  cases (precision).
- For the use case this is helpful: most warnings are correct, so staff
  attention goes to the right animals. But about {missed / (caught + missed) * 100:.0f}%
  of the animals at risk look like typical survivors on the intake day - what
  happens later during the stay is not in the data. The predicted probability
  (Tab 6) shows how certain each prediction is.
"""
    )


# --- Tab 6: Make a Prediction -----------------------------------------------
# @st.fragment: clicking a button or "Predict" in this tab reruns only this
# function, not the whole app with all its charts, so the tab reacts quickly.
@st.fragment
def prediction_tab():
    st.markdown(
        "Enter what is known about an animal on the day it arrives and click "
        "**Predict**. The input goes through **the same fitted pipeline** as the "
        "training and test data (imputers and one-hot encoder learned on the "
        "training set, then the Random Forest), so it is processed exactly like "
        "the data the model learned from."
    )

    def widget_key(column: str) -> str:
        return f"input_{column}"

    def options(column: str) -> list:
        """Categories offered in the form: those seen in the training set."""
        return sorted(X_train[column].dropna().unique().tolist())

    def fill_inputs(row: pd.Series) -> None:
        """Write one animal into the input widgets (via st.session_state)."""
        for column in CATEGORICAL_FEATURES:
            st.session_state[widget_key(column)] = row[column]
        st.session_state[widget_key("intake_year")] = int(row["intake_year"])
        st.session_state[widget_key("intake_month")] = int(row["intake_month"])
        # An unknown age / location is shown with a checkbox.
        st.session_state["age_unknown"] = pd.isna(row["age_years"])
        st.session_state[widget_key("age_years")] = (
            float(X_train["age_years"].median()) if pd.isna(row["age_years"])
            else round(float(row["age_years"]), 2)
        )
        st.session_state["location_unknown"] = pd.isna(row["latitude"])
        for column in ("latitude", "longitude"):
            value = X_train[column].median() if pd.isna(row[column]) else row[column]
            st.session_state[widget_key(column)] = round(float(value), 2)

    def fill_typical() -> None:
        # Median of each numeric variable and most frequent category, both
        # computed on the training set.
        typical = pd.Series(
            {c: X_train[c].median() for c in NUMERIC_FEATURES}
            | {c: X_train[c].mode()[0] for c in CATEGORICAL_FEATURES}
        )
        fill_inputs(typical)
        st.session_state["loaded_example"] = None

    def fill_example(alive: bool) -> None:
        """Load a random real animal of the test set (alive or not)."""
        pool = X_test[y_test == alive]
        fill_inputs(pool.sample(1).iloc[0])
        # Remember the real outcome, to compare it with the prediction.
        st.session_state["loaded_example"] = alive

    # Fill the form with typical values the first time the tab is shown.
    if widget_key("animal_type") not in st.session_state:
        fill_typical()

    st.markdown("**Quick start** - load values into the form:")
    b1, b2, b3 = st.columns(3)
    b1.button("Typical animal (training medians)", on_click=fill_typical, width="stretch")
    b2.button(
        "Random real animal that left alive",
        on_click=fill_example, args=(True,), width="stretch",
    )
    b3.button(
        "Random real animal that did not",
        on_click=fill_example, args=(False,), width="stretch",
    )
    st.caption("The random animals come from the test set, which the model has never seen.")

    with st.form("prediction_form"):
        col_animal, col_intake, col_place = st.columns(3)

        with col_animal:
            st.markdown("**The animal**")
            for column in ["animal_type", "sex", "primary_color", "secondary_color"]:
                st.selectbox(
                    column, options(column), key=widget_key(column),
                    help=VARIABLE_INFO[column],
                )
            st.number_input(
                "age_years", min_value=0.0, max_value=40.0, step=0.25,
                key=widget_key("age_years"), help=VARIABLE_INFO["age_years"],
            )
            st.checkbox(
                "Age unknown", key="age_unknown",
                help="The fitted imputer fills in the training median and sets the missing-age indicator.",
            )

        with col_intake:
            st.markdown("**The intake**")
            for column in ["intake_condition", "intake_type", "intake_subtype"]:
                st.selectbox(
                    column, options(column), key=widget_key(column),
                    help=VARIABLE_INFO[column],
                )
            st.number_input(
                "intake_year", min_value=2017, max_value=2030, step=1,
                key=widget_key("intake_year"), help=VARIABLE_INFO["intake_year"],
            )
            st.selectbox(
                "intake_month", list(range(1, 13)), key=widget_key("intake_month"),
                help=VARIABLE_INFO["intake_month"],
            )

        with col_place:
            st.markdown("**Where it came from**")
            st.selectbox(
                "jurisdiction", options("jurisdiction"), key=widget_key("jurisdiction"),
                help=VARIABLE_INFO["jurisdiction"],
            )
            st.number_input(
                "latitude", min_value=LAT_RANGE[0], max_value=LAT_RANGE[1], step=0.01,
                format="%.2f", key=widget_key("latitude"), help=VARIABLE_INFO["latitude"],
            )
            st.number_input(
                "longitude", min_value=LON_RANGE[0], max_value=LON_RANGE[1], step=0.01,
                format="%.2f", key=widget_key("longitude"), help=VARIABLE_INFO["longitude"],
            )
            st.checkbox(
                "Location unknown", key="location_unknown",
                help="The fitted imputer fills in the training medians and sets the missing-location indicators.",
            )

        submitted = st.form_submit_button("Predict", type="primary", width="stretch")

    if submitted:
        values = {column: st.session_state[widget_key(column)] for column in ALL_FEATURES}
        # A missing value is passed as NaN - the fitted imputer fills it in.
        if st.session_state["age_unknown"]:
            values["age_years"] = np.nan
        if st.session_state["location_unknown"]:
            values["latitude"] = values["longitude"] = np.nan
        # One-row DataFrame with the same columns (and order) as X_train.
        user_input = pd.DataFrame([values])[list(ALL_FEATURES)]

        prediction = bool(model.predict(user_input)[0])
        # predict_proba returns one column per class, in the order of model.classes_.
        probabilities = dict(zip(model.classes_, model.predict_proba(user_input)[0]))
        p_alive = probabilities[True]

        result, reliability = st.columns([3, 2])
        with result:
            st.subheader("Prediction")
            if prediction:
                st.success(
                    "### ✅ Leaves the shelter alive\nThe model predicts a live "
                    "outcome (adoption, return to owner, transfer, rescue, ...)."
                )
            else:
                st.error(
                    "### ⚠️ At risk - not alive\nThe model predicts that this animal "
                    "**does not leave the shelter alive**. It may need extra care "
                    "or a rescue partner."
                )

            fig, ax = plt.subplots(figsize=(6, 1.6))
            ax.barh(
                ["Not alive", "Alive"],
                [probabilities[False], p_alive],
                color=[CLASS_COLORS[False], CLASS_COLORS[True]],
            )
            for i, v in enumerate([probabilities[False], p_alive]):
                ax.text(min(v + 0.01, 0.9), i, f"{v * 100:.1f}%", va="center")
            ax.axvline(0.5, color="black", linestyle="--", linewidth=1)
            ax.set_xlim(0, 1)
            ax.set_xlabel(f"Predicted probability (average over the {N_TREES} trees)")
            ax.set_title("Class probabilities")
            st.pyplot(fig)
            plt.close(fig)

        with reliability:
            st.subheader("How reliable is it?")
            st.metric("Model accuracy (test set)", f"{accuracy * 100:.2f}%")
            st.metric("Error rate (test set)", f"{error_rate * 100:.2f}%")
            st.caption(
                f"About {error_rate * 100:.0f} in 100 test animals were classified "
                f"wrongly. Probabilities close to 50% are less certain than "
                f"probabilities close to 0% or 100%. The model does not find every "
                f"animal at risk (see recall in Tab 5), so an 'alive' prediction "
                f"with a probability of only 50-70% still deserves attention."
            )
            real = st.session_state.get("loaded_example")
            if real is not None:
                st.info(
                    f"The loaded test animal really "
                    f"**{'left the shelter alive' if real else 'did not leave alive'}** "
                    f"(valid if you did not change the values). The model was "
                    f"**{'right' if real == prediction else 'wrong'}** here."
                )

        with st.expander("Show what the model received (same pre-processing as the training data)"):
            st.markdown("**Your input** (one row, same columns as the training data):")
            st.dataframe(user_input, hide_index=True)
            preprocessing = model.named_steps["preprocessing"]
            encoded_row = pd.Series(
                preprocessing.transform(user_input)[0],
                index=preprocessing.get_feature_names_out(),
            )
            st.markdown(
                f"**After the fitted imputers and encoder:** {len(encoded_row)} "
                f"columns. The non-zero one-hot / indicator columns:"
            )
            active = [
                name.split("__", 1)[1]
                for name, value in encoded_row.items()
                if (name.startswith("categorical__") or "missingindicator" in name)
                and value == 1
            ]
            st.write(", ".join(f"`{c}`" for c in active))
            filled = {
                c: round(float(encoded_row[f"numeric__{c}"]), 2)
                for c in NUMERIC_FEATURES
                if pd.isna(user_input[c].iloc[0])
            }
            if filled:
                st.markdown(f"**Filled in by the imputer (training medians):** {filled}")


with tab6:
    prediction_tab()
