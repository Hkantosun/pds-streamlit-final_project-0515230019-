# Will this animal leave the shelter alive? - Long Beach Animal Shelter

Term project for **Programming for Data Science**: an interactive Streamlit app that walks through a full classification workflow (data overview, visualization, pre-processing, feature importance, model training and prediction).

- **Student:** Hakan Tosun
- **Student number:** 0515230019
- **App link:** https://pds-hakan-tosun-0515230019.streamlit.app/

## Problem

Animal shelters take in thousands of animals every year. Most leave alive (adoption, return to owner, transfer, rescue, release), but about 1 in 5 animals in this data dies or is euthanised. Using only what is known **on the day an animal arrives**, the app predicts whether it will leave the shelter alive, so that shelter staff can spot animals at risk early (medical care, foster homes, rescue partners).

## Dataset

- **Name:** Animal Shelter Intakes and Outcomes (Long Beach Animal Shelter), 2017-2024
- **Owner:** City of Long Beach Animal Care Services, California, USA
- **Original source:** City of Long Beach open-data portal - https://data.longbeach.gov/explore/dataset/animal-shelter-intakes-and-outcomes/information/
- **Copy used:** TidyTuesday, 2025-03-04 (curated by Lydia Gibson) - https://github.com/rfordatascience/tidytuesday/tree/main/data/2025/2025-03-04
- **Each row:** one shelter stay of one animal (intake and outcome record).
- **Target:** `was_outcome_alive` - True if the animal left the shelter alive.
- **Predictors:** 13 variables known at intake - 5 numeric (`age_years`, `intake_year`, `intake_month`, `latitude`, `longitude`) and 8 categorical (`animal_type`, `sex`, `intake_condition`, `intake_type`, `intake_subtype`, `primary_color`, `secondary_color`, `jurisdiction`).
- **File:** `data/longbeach.csv` (29,787 rows x 18 columns). It is created by `data/make_dataset.py`, which downloads the TidyTuesday copy and, for privacy, removes the street address, the exact geo point, the animal name and ID, and rounds the coordinates to 2 decimals (~1 km).

## Run the app locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

To re-create the data file from the public source:

```bash
python data/make_dataset.py
```

## References

- City of Long Beach Animal Care Services. *Animal Shelter Intakes and Outcomes*. City of Long Beach Open Data. https://data.longbeach.gov/
- TidyTuesday project (R for Data Science Online Learning Community), dataset of 2025-03-04: Long Beach Animal Shelter. https://github.com/rfordatascience/tidytuesday
- Streamlit documentation - https://docs.streamlit.io
- scikit-learn documentation (Pipeline, ColumnTransformer, SimpleImputer, OneHotEncoder, RandomForestClassifier) - https://scikit-learn.org
- SciPy documentation (`scipy.stats.chi2_contingency`) - https://docs.scipy.org
- Cramér, H. (1946). *Mathematical Methods of Statistics*. Princeton University Press (Cramér's V, used in Tab 4).

## AI Use Statement

I used an AI assistant, **Claude (Anthropic), through Claude Code**, during this project.

**What the AI was used for**
- Planning: splitting the project requirements into steps (one tab at a time) and choosing the dataset and the model.
- Code: the AI wrote the first version of `app.py`, `data/make_dataset.py` and `requirements.txt`, and explained the code to me line by line in Turkish.
- Text: drafting the explanations shown in the app and this README.
- Checking: running automated tests of the app (Streamlit `AppTest`) and comparing the written claims in the app against the real numbers in the data.

**What I did**
- I chose the project direction at each step (dataset, language, order of the tabs) and decided to change the dataset from Online Shoppers to the Long Beach Animal Shelter data.
- I went through the code and the explanations to understand how each part works (pre-processing, the leakage-free Pipeline, feature importance, the model and the prediction form).
- I deployed the app on Streamlit Community Cloud and checked it in the browser.

**How the output was checked**
- Every number and statement in the app (class shares, missing-value rates, feature importance, accuracy) is computed from the data when the app runs, or was checked against the data. Several wrong statements in early drafts were found this way and corrected.
- The model is trained only on the training set inside a scikit-learn `Pipeline`, so the test accuracy is not affected by data leakage.

I am responsible for the final content of this project and can explain how every part of the code works.
