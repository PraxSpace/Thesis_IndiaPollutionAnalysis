import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.stats import chi2_contingency
plt.rcParams['svg.fonttype'] = 'none'

def parse_mixed_excel_date(val):
    val_str = str(val).strip()
    if val_str.isdigit():
        return pd.to_datetime(int(val_str), unit="D", origin="1899-12-30")
    return pd.to_datetime(val_str, format="mixed", dayfirst=True, errors="coerce")


# ==========================================
# 1. LOAD & MERGE CPCB AQI + IMD TEMPERATURE
# ==========================================
os.makedirs("./outputs", exist_ok=True)

aqi_path = "./archive/Delhi_AQIBulletins.csv"
weather_path = "./archive/DelhiDailyTemperatureData_1951To2024.csv"

aqi_df = pd.read_csv(aqi_path)
weather_df = pd.read_csv(weather_path)

aqi_df.columns = aqi_df.columns.str.strip().str.lower()
if "city" in aqi_df.columns:
    aqi_df = aqi_df[aqi_df["city"].astype(str).str.strip().str.lower() == "delhi"].copy()

aqi_df["Date"] = pd.to_datetime(aqi_df["date"], format="mixed", dayfirst=True, errors="coerce")
aqi_col = next((c for c in ["index value", "indexvalue", "aqi"] if c in aqi_df.columns), None)
if aqi_col is None:
    raise KeyError(f"AQI column not found. Available: {aqi_df.columns.tolist()}")
aqi_df["AQI"] = pd.to_numeric(aqi_df[aqi_col], errors="coerce")

weather_df.columns = weather_df.columns.str.strip()
weather_df["Date"] = weather_df["Date"].apply(parse_mixed_excel_date)
for col in ["Temp Max", "Temp Min"]:
    weather_df[col] = pd.to_numeric(weather_df[col], errors="coerce")

# Compute continuous daily mean temperature first, then day-to-day ΔT on a daily index
weather_daily = (
    weather_df.dropna(subset=["Date", "Temp Max", "Temp Min"])
    .sort_values("Date")
    .groupby("Date", as_index=False)[["Temp Max", "Temp Min"]]
    .mean()
)
weather_daily["MeanTemp"] = (weather_daily["Temp Max"] + weather_daily["Temp Min"]) / 2.0
weather_daily = weather_daily.set_index("Date").resample("D").mean(numeric_only=True)
weather_daily["DeltaT"] = weather_daily["MeanTemp"].diff()
weather_daily = weather_daily.reset_index()

df = (
    pd.merge(
        aqi_df[["Date", "AQI"]],
        weather_daily[["Date", "MeanTemp", "DeltaT"]],
        on="Date",
        how="inner",
    )
    .dropna(subset=["Date", "AQI", "DeltaT"])
    .sort_values("Date")
    .reset_index(drop=True)
)

# Optional: restrict to winter/post-monsoon (Oct-Feb)
# df = df[df["Date"].dt.month.isin([10, 11, 12, 1, 2])].copy()

# ==========================================
# 2. 4-BAND AQI (X-AXIS) × BINARY ΔT (Y-AXIS)
# ==========================================
aqi_order = ["0–100", "101–200", "201–300", "> 301"]
delta_order = ["Cooling Day\n(ΔT < 0°C)", "Warming / Steady\n(ΔT ≥ 0°C)"]

df["AQI_Band"] = pd.cut(
    df["AQI"],
    bins=[-np.inf, 100, 200, 300, np.inf],
    labels=aqi_order,
)
df["DeltaT_Binary"] = np.where(df["DeltaT"] < 0, delta_order[0], delta_order[1])

df = df.dropna(subset=["AQI_Band", "DeltaT_Binary"]).copy()

ct = pd.crosstab(df["AQI_Band"], df["DeltaT_Binary"]).reindex(
    index=aqi_order, columns=delta_order, fill_value=0
)

# ==========================================
# 3. CONTINGENCY DIAGNOSTICS
# ==========================================
chi2, p_val, dof, _ = chi2_contingency(ct)
total = int(ct.values.sum())

print("\n" + "=" * 64)
print("    4 × 2 EIKOSOGRAM: AQI BANDS (X) VS. TEMP CHANGE ΔT (Y)")
print("=" * 64)
print(ct)
print("-" * 64)
print(f"Total Observations (n) : {total:,}")
print(f"Chi-Square (χ², df={dof})  : {chi2:.2f} (p = {p_val:.4e})")
print("=" * 64 + "\n")

# ==========================================
# 4. PLOT 4 × 2 EIKOSOGRAM
# ==========================================
colors = {
    delta_order[0]: "#4c78a8",  # Steel blue — Cooling Day (ΔT < 0°C)
    delta_order[1]: "#e15759",  # Soft red   — Warming / Steady (ΔT ≥ 0°C)
}

col_sums = ct.sum(axis=1)
fig, ax = plt.subplots(figsize=(12.2, 8.5))
x_start = 0.0

for x_cat in aqi_order:
    col_total = int(col_sums[x_cat])
    if col_total == 0:
        continue
    width = col_total / total
    y_start = 0.0

    for y_cat in delta_order:
        count = int(ct.loc[x_cat, y_cat])
        height = count / col_total

        rect = patches.Rectangle(
            (x_start, y_start),
            width,
            height,
            linewidth=2.0,
            edgecolor="white",
            facecolor=colors[y_cat],
        )
        ax.add_patch(rect)

        if count > 0:
            pct_label = f"{height * 100:.1f}%"
            if height >= 0.12 and width >= 0.08:
                ax.text(
                    x_start + width / 2,
                    y_start + height / 2,
                    f"{pct_label}\n(n = {count:,})",
                    ha="center",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                    color="white",
                    linespacing=1.25,
                )
            elif height >= 0.05 and width >= 0.06:
                ax.text(
                    x_start + width / 2,
                    y_start + height / 2,
                    pct_label,
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    fontweight="bold",
                    color="white",
                )
            else:
                y_pos = min(max(y_start + height / 2, 0.03), 0.97)
                ax.text(
                    x_start + width / 2,
                    y_pos,
                    pct_label,
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    color="#1a1a1a",
                    bbox=dict(
                        boxstyle="round,pad=0.15",
                        facecolor="white",
                        edgecolor=colors[y_cat],
                        alpha=0.92,
                        linewidth=0.8,
                    ),
                )
        y_start += height

    ax.text(
        x_start + width / 2,
        -0.03,
        f"AQI {x_cat}\n{width * 100:.1f}% (n = {col_total:,})",
        ha="center",
        va="top",
        fontsize=10,
        fontweight="bold",
        linespacing=1.25,
    )
    x_start += width

p_str = "p < 0.001" if p_val < 0.001 else f"p = {p_val:.3f}"
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks(np.linspace(0, 1, 6))
ax.set_yticklabels([f"{int(v * 100)}%" for v in np.linspace(0, 1, 6)], fontsize=11)

ax.set_ylabel(
    "Conditional Probability  P(ΔT Regime | AQI Band)",
    fontsize=12,
    fontweight="bold",
    labelpad=12,
)
ax.set_xlabel(
    "AQI Severity Bands  [Width = Marginal Probability P(AQI Band)]",
    fontsize=12,
    fontweight="bold",
    labelpad=62,
)
ax.set_title(
    f"4×2 Eikosogram: AQI Severity Bands vs. Day-to-Day Temp Change (ΔT)\n"
    f"Delhi CPCB–IMD (n = {total:,})  |  χ² = {chi2:.2f} (df={dof}, {p_str})",
    fontsize=13,
    fontweight="bold",
    pad=18,
)

handles = [
    patches.Patch(facecolor=colors[y], label=y.replace("\n", " "))
    for y in reversed(delta_order)
]
ax.legend(
    handles=handles,
    title="Temp Change (ΔT)",
    title_fontsize=11,
    fontsize=10.5,
    loc="center left",
    bbox_to_anchor=(1.04, 0.5),
    frameon=True,
    edgecolor="#cccccc",
)

for spine in ax.spines.values():
    spine.set_linewidth(1.5)

fig.subplots_adjust(left=0.10, right=0.72, top=0.87, bottom=0.20)
output_path = "./outputs/Eikosogram_4x2_AQI_Bands_vs_DeltaT.svg"
plt.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.35)
plt.close()
print(f"[Success] Saved to: {output_path}")