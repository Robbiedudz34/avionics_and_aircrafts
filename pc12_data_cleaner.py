import pandas as pd
import numpy as np
import os

DIR = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(f"{DIR}/pc12.csv")

bool_cols = [
    "has_synthetic_vision", "has_autothrottle", "has_adsb_in",
    "has_adsb_out", "has_taws", "has_tcas", "has_weather_radar",
    "has_stormscope", "has_iridium", "has_vhf_datalink"
]

df[bool_cols] = (
    df[bool_cols]
        .replace(r'^\s*$', np.nan, regex=True)  # convert '' or ' ' → NaN
        .fillna(0)
        .astype(int)
)

def interior_class(cfg):
    if "BMW" in cfg:
        return "BMW"
    if "Executive" in cfg:
        return "Executive"
    return "Standard"

df["interior_class"] = df["seat_configuration"].apply(interior_class)

# convert types
df["serial_number"] = df["serial_number"].astype("Int64")
df["interior_year"] = df["interior_year"].astype("Int64")
df["exterior_paint_year"] = df["exterior_paint_year"].astype("Int64")

df["registration"] = (
    df["registration"]
        .replace(r"^\s*$", pd.NA, regex=True)
        .str.upper()
)

df["airframe_cycles"] = df["airframe_cycles"].round(0)
df["engine_program"] = (
    df["engine_program"]
        .replace(r"^\s*$", pd.NA, regex=True)
        .str.strip()
        .str.upper()
)
df["engine_program"] = df["engine_program"].fillna("NONE")

df["avionics_suite"] = (
    df["avionics_suite"]
        .replace(r"^\s*$", pd.NA, regex=True)
        .str.strip()
)

def avionics_class(x):
    if pd.isna(x):
        return "UNKNOWN"
    x = x.upper()
    if "EPIC" in x:
        return "EPIC"
    if "APEX" in x:
        return "APEX"
    if "GARMIN" in x:
        return "GARMIN"
    return "OTHER"

df["avionics_class"] = df["avionics_suite"].apply(avionics_class)

df["interior_year"] = df["interior_year"].astype("Int64")
df["interior_age"] = df["year"] - df["interior_year"]

df[df["seat_count"].isna()][["listing_id", "seat_configuration"]]

df["paint_age"] = df["year"] - df["exterior_paint_year"]

avionics_cols = [
    "has_synthetic_vision",
    "has_autothrottle",
    "has_adsb_in",
    "has_adsb_out",
    "has_taws",
    "has_tcas",
    "has_weather_radar",
    "has_stormscope",
    "has_iridium",
    "has_vhf_datalink"
]

df["avionics_feature_score"] = df[avionics_cols].sum(axis=1)

df["price_per_airframe_hour"] = df["asking_price_usd"] / df["airframe_hours"]
df["price_per_engine_hour_remaining"] = (
    df["asking_price_usd"] / df["engine_time_remaining"].replace(0, np.nan)
)

df["model_group"] = np.where(
    df["model"].str.contains("NGX"),
    "NGX",
    "NG / Legacy"
)

print(f"\n=== DATA ===\n")
print(df.head(21))

print(f"\n=== DATA INFO ===\n")
print(df.info())

print(f"\n=== DESCRIBE NUMERICAL DATA ===\n")
print(df.describe().round(1))

df.to_csv(f"{DIR}/cleaned_pc12.csv", index=False)
print("Cleaned .csv saved to directory")