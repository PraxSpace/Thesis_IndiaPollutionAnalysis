import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
plt.rcParams['svg.fonttype'] = 'none'
def parse_mixed_excel_date(val):
    val_str = str(val).strip()
    if val_str.isdigit():
        return pd.to_datetime(int(val_str), unit="D", origin="1899-12-30")
    return pd.to_datetime(val_str, format="mixed", dayfirst=True, errors="coerce")
os.makedirs("./outputs", exist_ok=True)
# 1. Load REAL CPCB Delhi AQI Bulletins + IMD Weather
aqi_df = pd.read_csv("./archive/Delhi_AQIBulletins.csv")
weather_df = pd.read_csv("./archive/DelhiDailyTemperatureData_1951To2024.csv")
aqi_df.columns = aqi_df.columns.str.strip().str.lower()
if "city" in aqi_df.columns:
    aqi_df = aqi_df[aqi_df["city"].str.strip().str.lower() == "delhi"].copy()
aqi_df["Date"] = pd.to_datetime(aqi_df["date"], format="mixed", errors="coerce")
aqi_col = next((c for c in ["index value", "indexvalue", "aqi"] if c in aqi_df.columns), None)
aqi_df["AQI"] = pd.to_numeric(aqi_df[aqi_col], errors="coerce")
weather_df["Date"] = weather_df["Date"].apply(parse_mixed_excel_date)
for col in ["Temp Max", "Temp Min", "Rain"]:
    weather_df[col] = pd.to_numeric(weather_df[col], errors="coerce")
weather_df["MeanTemp"] = (weather_df["Temp Max"] + weather_df["Temp Min"]) / 2.0
weather_df["Temp_Range"] = weather_df["Temp Max"] - weather_df["Temp Min"]
weather_df["Log_Rain"] = np.log1p(weather_df["Rain"].clip(lower=0))
# 2. Inner Merge on Date
df_reg = pd.merge(
    aqi_df[["Date", "AQI"]],
    weather_df[["Date", "MeanTemp", "Temp_Range", "Rain", "Log_Rain"]],
    on="Date",
    how="inner"
).dropna().sort_values("Date").reset_index(drop=True)
# 3. Fit OLS with Newey-West HAC Standard Errors (accounts for daily autocorrelation)
ols_model = smf.ols("AQI ~ MeanTemp + Temp_Range + Log_Rain", data=df_reg).fit(
    cov_type="HAC", cov_kwds={"maxlags": 7}
)
print(ols_model.summary())
# 4. Plot Regression: Ambient AQI vs. Mean Temperature
plt.figure(figsize=(9, 5))
sns.regplot(
    x="MeanTemp", y="AQI", data=df_reg,
    scatter_kws={"alpha": 0.25, "s": 20, "color": "#2c3e50"},
    line_kws={"color": "#e74c3c", "lw": 2.5}
)
plt.ylim(0, 520)
plt.title(
    f"Delhi Atmospheric Stagnation Regression: AQI vs. Mean Temperature\n"
    f"(R² = {ols_model.rsquared:.3f}, MeanTemp β = {ols_model.params['MeanTemp']:.2f}, "
    f"p = {ols_model.pvalues['MeanTemp']:.2e})",
    fontweight="bold"
)
plt.xlabel("Daily Mean Temperature (°C)")
plt.ylabel("Daily AQI (CPCB)")
plt.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig("./outputs/OLSAnalysis.delhi_aqi_vs_temperature_regression.svg", dpi=300, format='svg', bbox_inches='tight')
plt.show()