import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")


# =============================================================================
# 1. DATA LOADERS (REAL SCIENTIFIC DATASETS ONLY)
# =============================================================================
def parse_mixed_excel_date(val):
    val_str = str(val).strip()
    if val_str.isdigit():
        return pd.to_datetime(int(val_str), unit="D", origin="1899-12-30")
    return pd.to_datetime(val_str, format="mixed", dayfirst=True, errors="coerce")


def load_aqi_data():
    """Prefers CPCB Delhi_AQIBulletins.csv; falls back to india_city_aqi_2015_2023.csv."""
    bulletin_path = "./archive/Delhi_AQIBulletins.csv"
    fallback_path = "./archive/india_city_aqi_2015_2023.csv"

    if os.path.exists(bulletin_path):
        print(f"[ETL] Loading primary CPCB dataset: {bulletin_path}")
        df = pd.read_csv(bulletin_path)
        df.columns = df.columns.str.strip().str.lower()
        if "city" in df.columns:
            df = df[df["city"].str.strip().str.lower() == "delhi"].copy()
        df["date"] = pd.to_datetime(df["date"], format="mixed", errors="coerce")
        aqi_col = next((c for c in ["index value", "indexvalue", "aqi"] if c in df.columns), None)
        if aqi_col is None:
            raise KeyError(f"AQI column not found in {bulletin_path}. Columns: {df.columns.tolist()}")
        df["aqi"] = pd.to_numeric(df[aqi_col], errors="coerce")
    elif os.path.exists(fallback_path):
        print(f"[Warning] {bulletin_path} not found. Falling back to {fallback_path}.")
        df = pd.read_csv(fallback_path)
        df.columns = df.columns.str.strip().str.lower()
        df = df[df["city"].str.strip().str.lower() == "delhi"].copy()
        df["date"] = pd.to_datetime(df["date"], format="mixed", errors="coerce")
        df["aqi"] = pd.to_numeric(df["aqi"], errors="coerce")
    else:
        raise FileNotFoundError("Neither Delhi_AQIBulletins.csv nor india_city_aqi_2015_2023.csv found in ./archive/.")

    df = df.dropna(subset=["date", "aqi"]).sort_values("date").set_index("date")
    df_daily = df[["aqi"]].resample("D").mean()
    df_daily["aqi"] = df_daily["aqi"].ffill().bfill()
    df_daily.index.name = "date"
    return df_daily


def load_imd_weather():
    """Loads IMD Delhi daily temperature and rainfall telemetry."""
    path = "./archive/DelhiDailyTemperatureData_1951To2024.csv"
    if not os.path.exists(path):
        print(f"[Notice] IMD weather file not found at {path}. Skipping weather merge.")
        return None

    print(f"[ETL] Loading IMD Weather dataset: {path}")
    w = pd.read_csv(path)
    w["date"] = w["Date"].apply(parse_mixed_excel_date)
    for col in ["Temp Max", "Temp Min", "Rain"]:
        w[col] = pd.to_numeric(w[col], errors="coerce")

    w["mean_temp"] = (w["Temp Max"] + w["Temp Min"]) / 2.0
    w["temp_range"] = w["Temp Max"] - w["Temp Min"]
    w = w.dropna(subset=["date"]).sort_values("date").set_index("date")
    w_daily = w[["mean_temp", "temp_range", "Rain"]].rename(columns={"Rain": "rain_mm"}).resample("D").mean()
    w_daily["mean_temp"] = w_daily["mean_temp"].ffill().bfill()
    w_daily["temp_range"] = w_daily["temp_range"].ffill().bfill()
    w_daily["rain_mm"] = w_daily["rain_mm"].fillna(0.0)
    w_daily["temp_change"] = w_daily["mean_temp"].diff().fillna(0.0)
    return w_daily


def load_nasa_gistemp():
    """Loads NASA GISS GISTEMP v4 monthly surface temperature anomalies (°C)."""
    path = "./archive/GLB.Ts+dSST.csv"
    if not os.path.exists(path):
        print(f"[Notice] NASA GISTEMP file not found at {path}. Skipping macro-climate merge.")
        return None

    print(f"[ETL] Loading NASA GISTEMP v4 dataset: {path}")
    g = pd.read_csv(path, skiprows=0, na_values=["***", "****"])
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    g_melt = g.melt(id_vars=["Year"], value_vars=months, var_name="Month", value_name="nasa_temp_anomaly")
    g_melt["date"] = pd.to_datetime(
        g_melt["Year"].astype(str) + "-" + g_melt["Month"] + "-01",
        format="%Y-%b-%d",
        errors="coerce"
    )
    g_melt["nasa_temp_anomaly"] = pd.to_numeric(g_melt["nasa_temp_anomaly"], errors="coerce")
    g_melt = g_melt.dropna(subset=["date", "nasa_temp_anomaly"]).sort_values("date").set_index("date")
    return g_melt[["nasa_temp_anomaly"]].resample("D").ffill()


def load_morth_vehicular_emissions():
    """
    Loads MoRTH historical vehicle population (1951-2022) and computes annual
    vehicular CO2, PM2.5, and NOx mass loads (Metric Tons) using WRI India
    emission factors and empirical VKT. Returns daily interpolated DataFrame + 5-yr CAGR.
    """
    path = "./archive/vehicle_population_combined_final.csv"
    if not os.path.exists(path):
        print(f"[Notice] MoRTH vehicle file not found at {path}. Skipping vehicular emissions merge.")
        return None, 0.058

    print(f"[ETL] Loading MoRTH Vehicular Fleet & Computing WRI Emissions: {path}")
    v = pd.read_csv(path)
    v.columns = v.columns.str.strip()

    if "Year" not in v.columns:
        print("[Notice] 'Year' column missing in MoRTH dataset. Skipping.")
        return None, 0.058

    v["Year"] = pd.to_numeric(v["Year"], errors="coerce")
    v = v[(v["Year"] >= 1951) & (v["Year"] <= 2026)].dropna(subset=["Year"]).copy()
    v["Year"] = v["Year"].astype(int)

    # WRI India Multi-Pollutant Emission Factors (g/km) & Empirical Annual VKT (km/year)
    fleet_params = {
        "Two Wheelers":     {"vkt": 6500,  "co2": 35.1,  "pm25": 0.015, "nox": 0.15},
        "Cars_Jeeps_Taxis": {"vkt": 11000, "co2": 135.0, "pm25": 0.012, "nox": 0.25},
        "Buses":            {"vkt": 45000, "co2": 650.0, "pm25": 0.280, "nox": 5.50},
        "Goods Vehicles":   {"vkt": 38000, "co2": 737.5, "pm25": 0.350, "nox": 6.80},
        "Other Vehicles":   {"vkt": 12000, "co2": 140.0, "pm25": 0.025, "nox": 0.40},
    }

    for col in list(fleet_params.keys()) + ["All Vehicles"]:
        if col in v.columns:
            v[col] = pd.to_numeric(v[col], errors="coerce").fillna(0.0)

    v["veh_co2_mt"] = 0.0
    v["veh_pm25_mt"] = 0.0
    v["veh_nox_mt"] = 0.0

    for col, p in fleet_params.items():
        if col in v.columns:
            v["veh_co2_mt"] += (v[col] * p["vkt"] * p["co2"]) / 1e6
            v["veh_pm25_mt"] += (v[col] * p["vkt"] * p["pm25"]) / 1e6
            v["veh_nox_mt"] += (v[col] * p["vkt"] * p["nox"]) / 1e6

    annual = v.groupby("Year")[["veh_co2_mt", "veh_pm25_mt", "veh_nox_mt"]].sum().sort_index()

    window = min(5, len(annual) - 1)
    if window >= 1 and annual["veh_pm25_mt"].iloc[-1 - window] > 0:
        cagr = (annual["veh_pm25_mt"].iloc[-1] / annual["veh_pm25_mt"].iloc[-1 - window]) ** (1.0 / window) - 1.0
    else:
        cagr = 0.058

    print(f"[ETL] Computed MoRTH/WRI vehicular emissions (1951–{annual.index.max()}) | Recent 5-Yr CAGR: {cagr:.2%}")

    # Extend through latest AQI year using CAGR
    max_hist_year = annual.index.max()
    for next_yr in range(max_hist_year + 1, max_hist_year + 6):
        annual.loc[next_yr] = annual.loc[next_yr - 1] * (1.0 + cagr)

    annual["date"] = pd.to_datetime(annual.index.astype(str) + "-01-01")
    annual = annual.set_index("date").resample("D").interpolate(method="time")
    return annual, cagr


def load_nasa_firms():
    """Optional loader for NASA FIRMS active fire / FRP CSV if present in ./archive/."""
    for fname in ["nasa_firms_fires.csv", "firms_punjab_haryana.csv", "stubble_burning_firms.csv"]:
        path = os.path.join("./archive", fname)
        if os.path.exists(path):
            print(f"[ETL] Loading NASA FIRMS dataset: {path}")
            f = pd.read_csv(path)
            f.columns = f.columns.str.strip().str.lower()
            date_col = next((c for c in ["acq_date", "date"] if c in f.columns), None)
            frp_col = next((c for c in ["frp", "total_frp"] if c in f.columns), None)
            if date_col and frp_col:
                f["date"] = pd.to_datetime(f[date_col], errors="coerce")
                f[frp_col] = pd.to_numeric(f[frp_col], errors="coerce")
                daily_frp = f.groupby("date")[frp_col].sum().to_frame("total_frp").resample("D").sum().fillna(0.0)
                daily_frp["frp_ewm_3d"] = daily_frp["total_frp"].ewm(span=3, adjust=False).mean()
                return daily_frp
    return None


# =============================================================================
# 2. SEASONAL & COVID-19 WEIGHTING HELPERS
# =============================================================================
def assign_peak_season(dates):
    """Maps Oct-Dec of year Y and Jan of year Y+1 into a continuous season label (e.g., '2015-16')."""
    start_year = np.where(dates.month == 1, dates.year - 1, dates.year)
    return [f"{y}-{str(y + 1)[-2:]}" for y in start_year]


def compute_covid_sample_weights(df, w_2020=0.20, w_2021=0.50):
    """
    Assigns reduced sample weights to COVID-19 disrupted seasons (2020-21, 2021-22)
    following the variance-scaling / downweighting principle (Lenza & Primiceri, 2022).
    """
    weights = np.ones(len(df), dtype=float)
    weights = np.where(df["season"] == "2020-21", w_2020, weights)
    weights = np.where(df["season"] == "2021-22", w_2021, weights)
    return weights


def fit_detrended_xgb(train_df, test_df, trend_features, xgb_features, weights):
    """Fits Stage A (Weighted Scaled Ridge Trend) + Stage B (Weighted XGBoost Residuals)."""
    trend_model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    trend_model.fit(
        train_df[trend_features],
        train_df["aqi"],
        ridge__sample_weight=weights
    )

    train_trend = trend_model.predict(train_df[trend_features])
    test_trend = trend_model.predict(test_df[trend_features])
    train_residuals = train_df["aqi"] - train_trend

    xgb_model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.04,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        importance_type="gain",
        random_state=42
    )
    xgb_model.fit(train_df[xgb_features], train_residuals, sample_weight=weights)

    test_pred = test_trend + xgb_model.predict(test_df[xgb_features])
    return trend_model, xgb_model, test_pred


# =============================================================================
# 3. MAIN EXECUTION PIPELINE
# =============================================================================
def run_covid_weighted_xgboost_5yr():
    os.makedirs("./outputs", exist_ok=True)

    # 1. Build Unified Daily Scientific Master Matrix
    master = load_aqi_data()
    exog_cols = []

    veh_df, veh_cagr = load_morth_vehicular_emissions()
    for ext_df in [load_imd_weather(), load_nasa_gistemp(), veh_df, load_nasa_firms()]:
        if ext_df is not None and not ext_df.empty:
            master = master.join(ext_df, how="left")
            for col in ext_df.columns:
                master[col] = master[col].ffill().bfill()
                exog_cols.append(col)

    # 2. Engineer Temporal & Autoregressive Features (Computed before seasonal filtering)
    master["time_idx"] = np.arange(len(master))
    master["month"] = master.index.month
    master["month_sin"] = np.sin(2 * np.pi * master["month"] / 12.0)
    master["month_cos"] = np.cos(2 * np.pi * master["month"] / 12.0)

    for lag in [1, 3, 7]:
        master[f"aqi_lag_{lag}"] = master["aqi"].shift(lag)
    master["aqi_rolling_mean_7d"] = master["aqi"].shift(1).rolling(7).mean()
    master["aqi_rolling_std_7d"] = master["aqi"].shift(1).rolling(7).std()

    master = master.dropna().copy()

    # 3. Filter Strictly for Peak Pollution Months (Oct, Nov, Dec, Jan) from 2015 onwards
    df_peak = master[
        (master.index.year >= 2015) &
        (master.index.month.isin([10, 11, 12, 1]))
    ].copy()
    df_peak.index.name = "date"
    df_peak["season"] = assign_peak_season(df_peak.index)

    # Diagnostic Printout: Verify true historical Oct–Jan AQI trend in your CSV
    print("\n[Diagnostic] Historical Peak Season (Oct–Jan) Mean AQI:")
    print(df_peak.groupby("season")["aqi"].agg(["count", "mean", "median"]).round(2))

    seasons = df_peak["season"].unique().tolist()
    test_season = seasons[-1]
    train_df = df_peak[df_peak["season"] != test_season].copy()
    test_df = df_peak[df_peak["season"] == test_season].copy()
    test_df.index.name = "date"

    # Stage A uses scaled time_idx + nasa_temp_anomaly (prevents collinear vehicular sign flip)
    trend_features = ["time_idx"] + [c for c in ["nasa_temp_anomaly"] if c in df_peak.columns]
    xgb_features = [
        "aqi_lag_1", "aqi_lag_3", "aqi_lag_7",
        "aqi_rolling_mean_7d", "aqi_rolling_std_7d",
        "month_sin", "month_cos"
    ] + exog_cols

    # 4. COVID-19 Weighting Sensitivity Check (For Thesis Methodology Defense)
    print("\n" + "=" * 72)
    print(" COVID-19 WEIGHTING SENSITIVITY CHECK (Holdout Season: " + test_season + ")")
    print("=" * 72)
    print(f"{'Scheme':<30} | {'MAE':>8} | {'RMSE':>8} | {'R²':>7} | {'Time Slope':>10}")
    print("-" * 72)

    schemes = [
        ("1. Unweighted (1.0 / 1.0)", 1.00, 1.00),
        ("2. Downweighted (0.2 / 0.5)", 0.20, 0.50),
        ("3. Excluded (0.0 / 0.5)", 0.00, 0.50),
    ]

    for name, w20, w21 in schemes:
        w = compute_covid_sample_weights(train_df, w_2020=w20, w_2021=w21)
        tm, _, preds = fit_detrended_xgb(train_df, test_df, trend_features, xgb_features, w)
        s_mae = mean_absolute_error(test_df["aqi"], preds)
        s_rmse = np.sqrt(mean_squared_error(test_df["aqi"], preds))
        s_r2 = r2_score(test_df["aqi"], preds)
        time_coef = tm.named_steps["ridge"].coef_[0]
        print(f"{name:<30} | {s_mae:8.2f} | {s_rmse:8.2f} | {s_r2:7.3f} | {time_coef:+10.4f}")
    print("=" * 72 + "\n")

    # 5. Primary Model: COVID-Downweighted (2020-21 = 0.20, 2021-22 = 0.50)
    train_weights = compute_covid_sample_weights(train_df, w_2020=0.20, w_2021=0.50)
    trend_model, xgb_model, test_preds = fit_detrended_xgb(
        train_df, test_df, trend_features, xgb_features, train_weights
    )
    test_df["xgb_pred"] = test_preds

    mae = mean_absolute_error(test_df["aqi"], test_df["xgb_pred"])
    rmse = np.sqrt(mean_squared_error(test_df["aqi"], test_df["xgb_pred"]))
    r2 = r2_score(test_df["aqi"], test_df["xgb_pred"])

    # 6. Dual 5-Year Forward Projections (Next 5 Peak Oct–Jan Seasons)
    last_date = df_peak.index.max()
    start_proj_year = last_date.year if last_date.month == 1 else last_date.year + 1

    future_dates = pd.date_range(
        start=f"{start_proj_year}-10-01",
        end=f"{start_proj_year + 5}-01-31",
        freq="D"
    )
    future_dates = future_dates[future_dates.month.isin([10, 11, 12, 1])]
    future_df = pd.DataFrame(index=future_dates)
    future_df.index.name = "date"
    future_df["season"] = assign_peak_season(future_df.index)
    future_df["month"] = future_df.index.month
    future_df["month_sin"] = np.sin(2 * np.pi * future_df["month"] / 12.0)
    future_df["month_cos"] = np.cos(2 * np.pi * future_df["month"] / 12.0)
    future_df["time_idx"] = master["time_idx"].max() + (future_df.index - master.index.max()).days

    years_ahead = (future_df.index - df_peak.index.max()).days / 365.25
    veh_cols = [c for c in ["veh_pm25_mt", "veh_nox_mt", "veh_co2_mt"] if c in df_peak.columns]
    for col in veh_cols:
        future_df[col] = df_peak[col].iloc[-1] * ((1.0 + veh_cagr) ** years_ahead)

    if "nasa_temp_anomaly" in df_peak.columns:
        slope, intercept = np.polyfit(df_peak["time_idx"], df_peak["nasa_temp_anomaly"], 1)
        future_df["nasa_temp_anomaly"] = slope * future_df["time_idx"] + intercept

    monthly_clim = df_peak.groupby("month")[xgb_features].mean()
    for col in xgb_features:
        if col not in future_df.columns:
            future_df[col] = future_df["month"].map(monthly_clim[col])

    # Refit full COVID-weighted model on 100% of historical data
    full_weights = compute_covid_sample_weights(df_peak, w_2020=0.20, w_2021=0.50)
    full_trend, full_xgb, _ = fit_detrended_xgb(
        df_peak, test_df, trend_features, xgb_features, full_weights
    )

    # Scenario 1: COVID-Weighted Empirical XGBoost Projection (Current Policy Trajectory)
    future_df["xgb_empirical_proj"] = (
        full_trend.predict(future_df[trend_features]) + full_xgb.predict(future_df[xgb_features])
    )

    # Scenario 2: Unmitigated Transport BAU Sensitivity Curve
    # Literature baseline: transport contributes ~28% of Delhi winter PM2.5/AQI
    TRANSPORT_WINTER_SHARE = 0.28
    base_seasonal_aqi = future_df["month"].map(df_peak.groupby("month")["aqi"].mean())
    fleet_growth_factor = (1.0 + veh_cagr) ** years_ahead
    future_df["bau_transport_proj"] = base_seasonal_aqi * (
        (1.0 - TRANSPORT_WINTER_SHARE) + TRANSPORT_WINTER_SHARE * fleet_growth_factor
    )

    # 7. Aggregate to Monthly Oct–Jan for Clean Stitched Thesis Chart
    hist_monthly = df_peak.groupby(["season", df_peak.index.to_period("M")]).agg(
        actual=("aqi", "mean")
    ).reset_index()

    test_monthly = test_df.groupby(["season", test_df.index.to_period("M")]).agg(
        actual=("aqi", "mean"),
        xgb_pred=("xgb_pred", "mean")
    ).reset_index()

    proj_monthly = future_df.groupby(["season", future_df.index.to_period("M")]).agg(
        xgb_empirical_proj=("xgb_empirical_proj", "mean"),
        bau_transport_proj=("bau_transport_proj", "mean")
    ).reset_index()

    all_months = pd.concat([
        hist_monthly[["season", "date"]],
        proj_monthly[["season", "date"]]
    ], ignore_index=True).drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    all_months["x_idx"] = np.arange(len(all_months))

    hist_monthly = hist_monthly.merge(all_months[["date", "x_idx"]], on="date", how="left")
    test_monthly = test_monthly.merge(all_months[["date", "x_idx"]], on="date", how="left")
    proj_monthly = proj_monthly.merge(all_months[["date", "x_idx"]], on="date", how="left")

    # --- PLOT 1: Dual-Scenario 5-Year Monthly Oct–Jan Projection ---
    plt.figure(figsize=(16, 6.5))

    train_monthly = hist_monthly[hist_monthly["season"] != test_season]
    first_lbl = True
    for s, grp in train_monthly.groupby("season", sort=False):
        lbl = "Historical Peak Seasons (Oct–Jan Monthly Mean)" if first_lbl else None
        color = "#95a5a6" if s in ["2020-21", "2021-22"] else "royalblue"
        plt.plot(grp["x_idx"], grp["actual"], color=color, marker="o", linewidth=2, markersize=4, label=lbl)
        first_lbl = False

    # Shade COVID-19 downweighted seasons visually
    covid_x = hist_monthly[hist_monthly["season"].isin(["2020-21", "2021-22"])]["x_idx"]
    if not covid_x.empty:
        plt.axvspan(covid_x.min() - 0.3, covid_x.max() + 0.3, color="#bdc3c7", alpha=0.25,
                    label="COVID-19 Downweighted Window (w=0.20, 0.50)")

    plt.plot(test_monthly["x_idx"], test_monthly["actual"], color="black", marker="o", linewidth=2,
             markersize=6, label=f"Actual Holdout ({test_season})")
    plt.plot(test_monthly["x_idx"], test_monthly["xgb_pred"], color="crimson", linestyle="--", marker="s",
             linewidth=2.5, label=f"COVID-Weighted XGBoost Validation (R²={r2:.2f})")

    first_emp, first_bau = True, True
    for s, grp in proj_monthly.groupby("season", sort=False):
        lbl_emp = "5-Yr Empirical XGBoost Projection (Current Policy)" if first_emp else None
        lbl_bau = f"5-Yr Unmitigated Transport BAU (MoRTH CAGR: {veh_cagr:.1%}/yr)" if first_bau else None
        plt.plot(grp["x_idx"], grp["xgb_empirical_proj"], color="teal", linestyle="--",
                 marker="d", linewidth=2, label=lbl_emp)
        plt.plot(grp["x_idx"], grp["bau_transport_proj"], color="darkorange", linestyle="-.",
                 marker="^", linewidth=2.5, label=lbl_bau)
        first_emp, first_bau = False, False

    season_starts = all_months.drop_duplicates(subset=["season"], keep="first")
    plt.xticks(season_starts["x_idx"], season_starts["season"], fontweight="bold", rotation=30)
    for idx in season_starts["x_idx"].iloc[1:]:
        plt.axvline(x=idx, color="#7f8c8d", linestyle="--", alpha=0.4, zorder=0)

    plt.title("COVID-Weighted Detrended XGBoost: 5-Year Peak Pollution Projections (Oct–Jan) in Delhi",
              fontsize=13, fontweight="bold", pad=15)
    plt.xlabel("Concentrated Peak Seasons (Feb–Sep Completely Omitted)")
    plt.ylabel("Monthly Mean AQI")
    plt.legend(loc="upper left", fontsize=9)
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("./outputs/XGBoost_5Yr_COVID_Weighted_Dual_Projection.png", dpi=300)
    plt.close()

    # --- PLOT 2: Explainable AI (XAI) Feature Importance Gain ---
    importances = xgb_model.feature_importances_
    order = np.argsort(importances)[::-1]

    plt.figure(figsize=(10, 6))
    plt.barh([xgb_features[i] for i in order][::-1], importances[order][::-1], color="#1f77b4")
    plt.title("COVID-Weighted XGBoost Explainable AI (XAI): Peak Season (Oct–Jan) Feature Gain",
              fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Normalized Feature Importance (Gain)")
    plt.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig("./outputs/XGBoost_5Yr_COVID_Weighted_Feature_Importance.png", dpi=300)
    plt.close()

    print(f"[Success] Holdout MAE: {mae:.2f} | RMSE: {rmse:.2f} | R²: {r2:.3f}")
    print("[Success] Charts saved to './outputs/XGBoost_5Yr_COVID_Weighted_Dual_Projection.png' and Feature Importance.")


if __name__ == "__main__":
    run_covid_weighted_xgboost_5yr()