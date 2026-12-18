import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import linregress, zscore
import pymannkendall as mk
plt.style.use("seaborn-v0_8")
sns.set_palette("tab10")
plt.rcParams['svg.fonttype'] = 'none'

def readRainfallData(fileName):
    data = pd.read_csv(fileName)
    data.columns = data.columns.str.strip()
    data = data.replace("NA", np.nan)
    print(data.head())
    cols_to_numeric = [c for c in data.columns if c not in ["SUBDIVISION"]]
    for c in cols_to_numeric:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    missing = data.isna().sum().sort_values(ascending=False)
    print(missing[missing > 0])
    return data

def plotAnnualRainfallTrend(rainfall_DataSet):
    annual_all = rainfall_DataSet.groupby("YEAR")["ANNUAL"].mean().reset_index()
    plt.figure(figsize=(10, 5))
    sns.lineplot(data=annual_all, x="YEAR", y="ANNUAL", color="navy")
    sns.regplot(data=annual_all, x="YEAR", y="ANNUAL", scatter=False, color="red", line_kws={"linestyle": "--", "linewidth": 2}, label="Linear Regression" )
    plt.title("Mean Annual Rainfall Over Time")
    plt.xlabel("Year")
    plt.ylabel("Rainfall (mm)")
    plt.tight_layout()
    plt.savefig("./outputs/rainfall_1.annual_rainfall_trend.svg", dpi=300, format='svg', bbox_inches='tight')
    plt.show()

def plotMonthlyRainfallTrend(rainfall_DataSet, long_df):
    plt.figure(figsize=(10, 5))
    sns.barplot(data=long_df, x="Month", y="Rainfall", estimator=np.mean, errorbar=None)
    plt.title("Average Monthly Rainfall Pattern")
    plt.xlabel("Month")
    plt.ylabel("Rainfall (mm)")
    plt.tight_layout()
    plt.savefig("./outputs/rainfall_2.monthly_rainfall_pattern.svg", dpi=300, format='svg', bbox_inches='tight')
    plt.show()

def plotwettestSubDivisions(rainfall_DataSet):
    top_wettest = rainfall_DataSet.groupby("SUBDIVISION")["ANNUAL"].mean().sort_values(ascending=False).head(100)
    plt.figure(figsize=(10, 6))
    top_wettest.sort_values().plot(kind="barh", color="teal")
    plt.title("Top Wettest Subdivisions by Mean Annual Rainfall")
    plt.xlabel("Rainfall (mm)")
    plt.ylabel("Subdivision")
    plt.tight_layout()
    plt.savefig("./outputs/rainfall_3.top10_wettest_subdivisions.svg", dpi=300, format='svg', bbox_inches='tight')
    plt.show()

def plotDriestSubdivisions(rainfall_DataSet):
    top_driest = rainfall_DataSet.groupby("SUBDIVISION")["ANNUAL"].mean().sort_values(ascending=True).head(100)
    plt.figure(figsize=(10, 6))
    top_driest.plot(kind="barh", color="sienna")
    plt.title("Top Driest Subdivisions by Mean Annual Rainfall")
    plt.xlabel("Rainfall (mm)")
    plt.ylabel("Subdivision")
    plt.tight_layout()
    plt.savefig("./outputs/rainfall_4.top10_driest_subdivisions.svg", dpi=300, format='svg', bbox_inches='tight')
    plt.show()

def plotHeatmapYearlyRainfallOverSubdivision(rainfall_DataSet):
    pivot = rainfall_DataSet.pivot_table(index="SUBDIVISION", columns="YEAR", values="ANNUAL", aggfunc="mean")
    plt.figure(figsize=(16, 10))
    sns.heatmap(pivot, cmap="YlGnBu")
    plt.title("Annual Rainfall Heatmap by Subdivision and Year")
    plt.xlabel("Year")
    plt.ylabel("Subdivision")
    plt.tight_layout()
    plt.savefig("./outputs/rainfall_5.rainfall_heatmap.svg", dpi=300, format='svg', bbox_inches='tight')
    plt.show()

def main():
    rainfall_DataSet = readRainfallData("./archive/Sub_Division_IMD_2017.csv")
    month_cols = ["JAN","FEB","MAR","APR","MAY","JUN","JUL","AUG","SEP","OCT","NOV","DEC"]
    season_cols = ["JF","MAM","JJAS","OND"]
    keep_cols = ["SUBDIVISION", "YEAR"] + month_cols + ["ANNUAL"] + season_cols
    long_df = rainfall_DataSet.melt(id_vars=["SUBDIVISION", "YEAR"],value_vars=month_cols,var_name="Month",value_name="Rainfall")
    rainfall_DataSet = rainfall_DataSet[keep_cols]
    month_order = {m:i for i, m in enumerate(month_cols, 1)}
    long_df["MonthNum"] = long_df["Month"].map(month_order)
    summary_by_sub = rainfall_DataSet.groupby("SUBDIVISION")["ANNUAL"].agg(["mean", "median", "std", "min", "max"]).reset_index()
    summary_by_year = rainfall_DataSet.groupby("YEAR")["ANNUAL"].agg(["mean", "median", "std"]).reset_index()
    summary_by_month = long_df.groupby("Month")["Rainfall"].agg(["mean", "median", "std"]).reindex(month_cols)
    summary_by_sub.to_csv("./outputs/rainfall_6.summary_by_subdivision.csv", index=False)
    summary_by_year.to_csv("./outputs/rainfall_7.summary_by_year.csv", index=False)
    summary_by_month.to_csv("./outputs/rainfall_8.summary_by_month.csv")
    # 1. Annual rainfall trend for all subdivisions
    plotAnnualRainfallTrend(rainfall_DataSet)
    # 2. Monthly rainfall pattern
    plotMonthlyRainfallTrend(rainfall_DataSet, long_df)
    # 3. Top wettest subdivisions
    plotwettestSubDivisions(rainfall_DataSet)
    # 4. Top driest subdivisions
    plotDriestSubdivisions(rainfall_DataSet)
    # 5. Heatmap of yearly rainfall by subdivision
    plotHeatmapYearlyRainfallOverSubdivision(rainfall_DataSet)  
    # 6. Linear trend analysis by subdivision
    trend_results = []
    for sub, g in rainfall_DataSet.groupby("SUBDIVISION"):
        g = g.dropna(subset=["YEAR", "ANNUAL"]).sort_values("YEAR")
        if len(g) >= 10:
            slope, intercept, r_value, p_value, std_err = linregress(g["YEAR"], g["ANNUAL"])
            trend_results.append({
                "SUBDIVISION": sub,
                "slope": slope,
                "p_value": p_value,
                "r2": r_value**2,
                "n": len(g)
            })
    trend_df = pd.DataFrame(trend_results).sort_values("p_value")
    trend_df.to_csv("./outputs/rainfall_9.trend_by_subdivision.csv", index=False)
    # 13. Mann-Kendall trend test per subdivision
    mk_results = []
    for sub, g in rainfall_DataSet.groupby("SUBDIVISION"):
        g = g.dropna(subset=["ANNUAL"]).sort_values("YEAR")
        if len(g) >= 10:
            res = mk.original_test(g["ANNUAL"].values)
            mk_results.append({
                "SUBDIVISION": sub,
                "trend": res.trend,
                "p": res.p, 
                "Tau": res.Tau,
                "slope": res.slope
            })
    mk_df = pd.DataFrame(mk_results)
    print(mk_df)
    mk_df.to_csv("./outputs/rainfall_10.mk_trend_results.csv", index=False)
    # 14. Variability analysis
    variability = rainfall_DataSet.groupby("SUBDIVISION")["ANNUAL"].agg(["mean", "std"]).reset_index()
    variability["cv"] = variability["std"] / variability["mean"]
    variability = variability.sort_values("cv", ascending=False)
    variability.to_csv("./outputs/rainfall_11.variability_by_subdivision.csv", index=False)
    # 15. Wet and dry year classification
    annual_global = rainfall_DataSet.groupby("YEAR")["ANNUAL"].mean().reset_index()
    annual_global["zscore"] = zscore(annual_global["ANNUAL"].fillna(annual_global["ANNUAL"].mean()))
    wet_years = annual_global[annual_global["zscore"] >= 1]
    dry_years = annual_global[annual_global["zscore"] <= -1]
    wet_years.to_csv("./outputs/rainfall_12.wet_years.csv", index=False)
    dry_years.to_csv("./outputs/rainfall_13.dry_years.csv", index=False)
    # 16. Seasonality share
    season_df = rainfall_DataSet.groupby("SUBDIVISION")[season_cols].mean().reset_index()
    season_df["season_total"] = season_df[season_cols].sum(axis=1)
    for c in season_cols:
        season_df[c + "_share"] = season_df[c] / season_df["season_total"]
    season_df.to_csv("./outputs/rainfall_14.seasonality_by_subdivision.csv", index=False)
    # 17. Final cleaned export
    rainfall_DataSet.to_csv("./outputs/rainfall_15.cleaned_imd_rainfall.csv", index=False)
    long_df.to_csv("./outputs/rainfall_16.long_format_monthly_rainfall.csv", index=False)
    print("Done")
main()