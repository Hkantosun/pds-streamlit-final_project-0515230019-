"""
Create data/longbeach.csv from the public TidyTuesday copy of the
Long Beach Animal Shelter data (City of Long Beach Animal Care Services).

Run once from the repository root:  python data/make_dataset.py

Only privacy-related changes are made here, so that the file stored in this
public repository cannot point to real people:
- the street address of the intake ("crossing") and the exact geo point are removed,
- latitude and longitude are rounded to 2 decimals (about 1 km),
- the animal's name and the shelter's animal ID are removed (not needed).
All other cleaning steps are done and explained inside the app (Tab 3).
"""

import pandas as pd

SOURCE_URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/"
    "data/2025/2025-03-04/longbeach.csv"
)
OUTPUT_PATH = "data/longbeach.csv"

raw = pd.read_csv(SOURCE_URL)
data = raw.drop(columns=["crossing", "geopoint", "animal_name", "animal_id"])
data["latitude"] = data["latitude"].round(2)
data["longitude"] = data["longitude"].round(2)
data.to_csv(OUTPUT_PATH, index=False)
print(f"Saved {data.shape[0]} rows x {data.shape[1]} columns to {OUTPUT_PATH}")
