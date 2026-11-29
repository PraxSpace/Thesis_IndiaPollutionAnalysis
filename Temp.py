import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy import stats

def parse_mixed_excel_date(val):
    val_str = str(val).strip()
    if val_str.isdigit():
        return pd.to_datetime(int(val_str), unit="D", origin="1899-12-30")
    return pd.to_datetime(val_str, format="mixed", dayfirst=True, errors="coerce")

# ==========================================
# 1. LOAD & MERGE DATASETS
# ==========================================
aqi_df = pd.read_csv("./archive/Delhi_AQIBulletins.csv")
weather_df = pd.read_csv("./archive/DelhiDailyTemperatureData_1951To2024.csv")

# Clean AQI data: standardize headers and isolate Delhi
aqi_df.columns = aqi_df.columns.str.strip().str.lower()
if "city" in aqi_df.columns:
    aqi_df = aqi_df[aqi_df["city"].str.strip().str.lower() == "delhi"].copy()

aqi_df["Date"] = pd.to_datetime(aqi_df["date"], format="mixed", errors="coerce")

# Automatically pick the numeric AQI column ("index value" in Delhi_AQIBulletins.csv)
aqi_col = next((c for c in ["index value", "indexvalue", "aqi"] if c in aqi_df.columns), None)
if aqi_col is None:
    raise KeyError(f"Could not find numeric AQI column. Available columns: {aqi_df.columns.tolist()}")

aqi_df["AQI"] = pd.to_numeric(aqi_df[aqi_col], errors="coerce")

# Clean Weather data: fix Excel serial dates & coerce numeric columns
weather_df["Date"] = weather_df["Date"].apply(parse_mixed_excel_date)
for col in ["Temp Max", "Temp Min", "Rain"]:
    weather_df[col] = pd.to_numeric(weather_df[col], errors="coerce")

weather_df["MeanTemp"] = (weather_df["Temp Max"] + weather_df["Temp Min"]) / 2.0

# Merge on Date and drop invalid rows
df = pd.merge(
    aqi_df[["Date", "index value"]],
    weather_df[["Date", "MeanTemp", "Rain"]],
    on="Date",
    how="inner"
)
df = df.sort_values("Date").dropna(subset=["Date", "index value", "MeanTemp", "Rain"]).reset_index(drop=True)

# Feature engineering: daily temperature change & rainfall categories
df["Temp_Change"] = df["MeanTemp"].diff()
df["AQI_Change"] = df["index value"].diff()
df["Rain_Category"] = pd.cut(
    df["Rain"],
    bins=[-0.1, 0.0, 5.0, 20.0, np.inf],
    labels=["Dry (0 mm)", "Light (0.1–5 mm)", "Moderate (5–20 mm)", "Heavy (>20 mm)"]
)

print(f"Successfully merged {len(df)} valid daily records.")

# ==========================================
# 2. STATISTICAL CORRELATION SUMMARY
# ==========================================
def report_correlation(x, y, label):
    valid = pd.DataFrame({
        "x": pd.to_numeric(x, errors="coerce"),
        "y": pd.to_numeric(y, errors="coerce")
    }).dropna()
    r_p, p_p = stats.pearsonr(valid["x"], valid["y"])
    r_s, p_s = stats.spearmanr(valid["x"], valid["y"])
    print(f"\n--- {label} (n = {len(valid)}) ---")
    print(f"Pearson r  = {r_p:.4f} (p = {p_p:.4e})")
    print(f"Spearman ρ = {r_s:.4f} (p = {p_s:.4e})")
    return r_p, p_p, r_s, p_s

r_temp, p_temp, rs_temp, _ = report_correlation(df["MeanTemp"], df["index value"], "Mean Temperature vs. AQI")
# r_dtemp, p_dtemp, rs_dtemp, _ = report_correlation(df["Temp_Change"], df["index value"], "Daily Temp Change (ΔT) vs. AQI")
r_dtemp, p_dtemp, rs_dtemp, _ = report_correlation(df["Temp_Change"], df["index value"], "Daily Temp Change (ΔT) vs. Daily AQI Change (ΔAQI)")
r_rain, p_rain, rs_rain, _ = report_correlation(df["Rain"], df["index value"], "Daily Rainfall vs. AQI")
r_rain, p_rain, rs_rain, _ = report_correlation(df["Rain"], df["AQI_Change"], "Daily Rainfall vs. Daily AQI Change (ΔAQI)")

# Mann-Whitney U test: Dry Days (Rain == 0) vs. Rainy Days (Rain > 0)
dry_aqi = df.loc[df["Rain"] == 0, "index value"]
rainy_aqi = df.loc[df["Rain"] > 0, "index value"]
u_stat, p_mw = stats.mannwhitneyu(dry_aqi, rainy_aqi, alternative="greater")
print(f"\n--- Dry vs. Rainy Days AQI Comparison ---")
print(f"Dry Days   (n={len(dry_aqi)}): Mean AQI = {dry_aqi.mean():.2f}, Median = {dry_aqi.median():.2f}")
print(f"Rainy Days (n={len(rainy_aqi)}): Mean AQI = {rainy_aqi.mean():.2f}, Median = {rainy_aqi.median():.2f}")
print(f"Mann-Whitney U test (Dry > Rainy): p = {p_mw:.4e}")

# ==========================================
# 3. GENERATE 4 SEPARATE CORRELATION GRAPHS
# ==========================================
os.makedirs("./outputs", exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")

# Graph 1: Daily Mean Temperature vs. AQI
plt.figure(figsize=(8, 6))
sns.regplot(
    data=df, x="MeanTemp", y="index value",
    scatter_kws={"alpha": 0.35, "s": 20, "color": "#2b5c8f"},
    line_kws={"color": "#d62728", "linewidth": 2}
)
plt.title(f"Daily Mean Temperature vs. AQI\n(Pearson r = {r_temp:.3f}, Spearman ρ = {rs_temp:.3f})")
plt.xlabel("Daily Mean Temperature (°C)")
plt.ylabel("Daily AQI")
plt.tight_layout()
plt.savefig("./outputs/1_MeanTemp_vs_AQI.png", dpi=300)
plt.close()

# Graph 2: Day-to-Day Temperature Change (Delta T) vs. Day-to-Day AQI Change (Delta AQI)
plt.figure(figsize=(8, 6))
sns.regplot(
    data=df.dropna(subset=["Temp_Change", "AQI_Change"]),
    x="Temp_Change",
    y="AQI_Change",
    scatter_kws={"alpha": 0.35, "s": 20, "color": "#4c72b0"},
    line_kws={"color": "#d62728", "linewidth": 2}
)
plt.axvline(0, color="gray", linestyle="--", linewidth=1)
plt.axhline(0, color="gray", linestyle="--", linewidth=1)
plt.title(f"Day-to-Day Temp Change (ΔT) vs. AQI Change (ΔAQI)\n(Pearson r = {r_dtemp:.3f}, Spearman ρ = {rs_dtemp:.3f})")
plt.xlabel("Temperature Change from Previous Day (°C)")
plt.ylabel("AQI Change from Previous Day (ΔAQI)")
plt.tight_layout()
plt.savefig("./outputs/2_TempChange_vs_AQIChange.png", dpi=300)
plt.close()

# Graph 3: Daily Rainfall (mm) vs. AQI
plt.figure(figsize=(8, 6))
sns.regplot(
    data=df, x="Rain", y="index value",
    scatter_kws={"alpha": 0.35, "s": 20, "color": "#1f77b4"},
    line_kws={"color": "#2ca02c", "linewidth": 2}
)
plt.title(f"Daily Rainfall vs. AQI\n(Pearson r = {r_rain:.3f}, Spearman ρ = {rs_rain:.3f})")
plt.xlabel("Daily Rainfall (mm)")
plt.ylabel("Daily AQI")
plt.tight_layout()
plt.savefig("./outputs/3_Rainfall_vs_AQI.png", dpi=300)
plt.close()

# Graph 4: AQI Distribution by Rainfall Intensity (Dry vs. Rainy)
plt.figure(figsize=(8, 6))
sns.boxplot(
    data=df, x="Rain_Category", y="index value", hue="Rain_Category", legend=False,
    palette="Blues", showfliers=False
)
plt.title(f"AQI Across Rainfall Intensity Categories\n(Dry vs. Rainy Mann-Whitney p = {p_mw:.2e})")
plt.xlabel("Daily Precipitation Category")
plt.ylabel("Daily AQI")
plt.tight_layout()
plt.savefig("./outputs/4_RainfallCategory_vs_AQI.png", dpi=300)
plt.close()

# Mann-Whitney U test: Did AQI drop more on Rainy Days than Dry Days?
dry_daqi = df.loc[df["Rain"] == 0, "AQI_Change"].dropna()
rainy_daqi = df.loc[df["Rain"] > 0, "AQI_Change"].dropna()
u_stat, p_mw = stats.mannwhitneyu(dry_daqi, rainy_daqi, alternative="greater")

print(f"\n--- Dry vs. Rainy Days AQI Change (ΔAQI) ---")
print(f"Dry Days   (n={len(dry_daqi)}): Mean ΔAQI = {dry_daqi.mean():.2f}, Median = {dry_daqi.median():.2f}")
print(f"Rainy Days (n={len(rainy_daqi)}): Mean ΔAQI = {rainy_daqi.mean():.2f}, Median = {rainy_daqi.median():.2f}")
print(f"Mann-Whitney U test (Dry ΔAQI > Rainy ΔAQI): p = {p_mw:.4e}")

# Graph 3b: Daily Rainfall (mm) vs. Day-to-Day AQI Change (Delta AQI)
plt.figure(figsize=(8, 6))
sns.regplot(
    data=df.dropna(subset=["AQI_Change"]),
    x="Rain",
    y="AQI_Change",
    scatter_kws={"alpha": 0.35, "s": 20, "color": "#1f77b4"},
    line_kws={"color": "#2ca02c", "linewidth": 2}
)
plt.axhline(0, color="gray", linestyle="--", linewidth=1)
plt.title(f"Daily Rainfall vs. AQI Change (ΔAQI)\n(Pearson r = {r_rain:.3f}, Spearman ρ = {rs_rain:.3f})")
plt.xlabel("Daily Rainfall (mm)")
plt.ylabel("AQI Change from Previous Day (ΔAQI)")
plt.tight_layout()
plt.savefig("./outputs/3_Rainfall_vs_AQIChange.png", dpi=300)
plt.close()

print("Saved all 4 graphs separately to './outputs/'.")