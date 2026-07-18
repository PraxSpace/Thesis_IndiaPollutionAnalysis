import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import seaborn as sns
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.linear_model import LinearRegression

print("Check1")

def readAQIData(fileName):
    data = pd.read_csv(fileName)
    data['date'] = pd.to_datetime(data['date'])
    # Filter for the core target region outlined in your thesis proposal
    # (Expanding Delhi-NCR trends alongside UP hubs if present in the data)
    target_cities = ['Delhi', 'Agra', 'Kanpur', 'Lucknow']
    data = data[data['city'].isin(target_cities)].copy()
    print(f"Dataset successfully parsed. Total regional rows for analysis: {len(data)}")
    # Handle missing values using a forward-fill strategy per city to prevent data leakage
    data = data.sort_values(['city', 'date'])
    data['aqi'] = data.groupby('city')['aqi'].ffill().bfill()
    print(f"Dataset successfully parsed. Total regional rows for analysis: {len(data)}")
    return data

def printGraphAQI(aqi_DataSet):
    aqi_DataSet['date'] = pd.to_datetime(aqi_DataSet['date'])
    aqi_DataSet['year'] = aqi_DataSet['date'].dt.year
    plt.figure(figsize=(12,6))
    sns.lineplot(data=aqi_DataSet, x='year', y='aqi', hue='city', estimator='mean')
    plt.title("Yearly Average AQI Trend by City")
    plt.ylabel("Average AQI")
    plt.xlabel("Year")
    plt.legend(bbox_to_anchor=(1.05,1))
    plt.tight_layout() 
    plt.show()

def printGraphAQIHeatMap(aqi_DataSet):
    aqi_DataSet['month'] = aqi_DataSet['date'].dt.month
    pivot_table = aqi_DataSet.pivot_table(values='aqi', index='month', columns='year', aggfunc='mean')
    plt.figure(figsize=(10,6))
    sns.heatmap(pivot_table, cmap='RdYlGn_r', annot=True, fmt=".0f")
    plt.title("Monthly AQI Heatmap (Seasonal Variation)")
    plt.ylabel("Month")
    plt.xlabel("Year")
    plt.show()

def main():
    aqi_DataSet = readAQIData("./archive/india_city_aqi_2015_2023.csv")


    # --- ANALYSIS 1: Seasonal Decomposition (The Winter Peak Analysis) ---
    print("Decomposing time-series trends for Delhi...")
    print(aqi_DataSet.head())
    delhi_df = aqi_DataSet[aqi_DataSet['city'] == 'Delhi']
    delhi_df['aqi'] = delhi_df['aqi'].ffill()
    # Decompose assuming a 365-day annual cycle
    decomposition = seasonal_decompose(delhi_df['aqi'], model='additive', period=365)
    plt.figure(figsize=(14, 10))
    plt.subplot(411)
    plt.plot(decomposition.observed, label='Observed AQI', color='purple')
    plt.title('Delhi AQI Time-Series Decomposition (Thesis Baseline)')
    plt.legend(loc='upper left')

    plt.subplot(412)
    plt.plot(decomposition.trend, label='Long-Term Trend', color='blue')
    plt.legend(loc='upper left')

    plt.subplot(413)
    plt.plot(decomposition.seasonal, label='Seasonal Variations (Winter Peaks)', color='orange')
    plt.legend(loc='upper left')

    plt.subplot(414)
    plt.scatter(decomposition.resid.index, decomposition.resid, label='Residuals (Anomalies/Events)', color='red', s=2)
    plt.legend(loc='upper left')
    plt.tight_layout()
    plt.show()

    # --- ANALYSIS 2: Rolling Projections & Environmental Trajectory ---    
    # Prepare time metrics for linear projection mapping
    # Ensure the date column is in datetime format
    delhi_df['date'] = pd.to_datetime(delhi_df['date'])

    # Extract and assign the year
    delhi_df['year'] = delhi_df['date'].dt.year
    # Convert the date column to Julian dates directly
    delhi_df['timestamp'] = pd.to_datetime(delhi_df['date']).apply(lambda x: x.to_julian_date())
    X = delhi_df['timestamp'].values.reshape(-1, 1)
    y = delhi_df['aqi'].values
    
    # Fit trendline
    model = LinearRegression()
    model.fit(X, y)
    
    # Project into the 2024–2026 window (Target thesis timeframe)
    future_dates = pd.date_range(start=delhi_df.index.max(), end='2026-12-31', freq='D')
    future_timestamps = future_dates.map(pd.Timestamp.to_julian_date).values.reshape(-1, 1)
    future_preds = model.predict(future_timestamps)
    
    # Plotting the historical timeline alongside the projected risk boundary
    plt.figure(figsize=(12, 6))
    plt.plot(delhi_df.index, delhi_df['aqi'], label='Historical Daily AQI (2015-2023)', color='gray', alpha=0.6)
    plt.plot(delhi_df.index, model.predict(X), label='Historical Baseline Trend', color='blue', lw=2)
    plt.plot(future_dates, future_preds, label='Statistical Projection (2024-2026 Target)', color='red', linestyle='--', lw=2.5)
    
    # Highlighting environmental hazard thresholds
    plt.axhline(y=150, color='darkred', linestyle=':', label='Hazardous Threshold (AQI 150+)')
    plt.title('Delhi-NCR AQI Trajectory & 2026 Environmental Risk Projection')
    plt.xlabel('Year')
    plt.ylabel('AQI Value')
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.show()

    # --- ANALYSIS 3: Quantitative Environmental Degradation Metric ---
    # Calculate the percentage of days classified as Severe/Hazardous over the years
    print(delhi_df.index)
    # delhi_df['year'] = delhi_df.index.year
    hazardous_days = delhi_df[delhi_df['aqi'] > 150].groupby('year').size()
    total_days = delhi_df.groupby('year').size()
    pct_hazardous = (hazardous_days / total_days * 100).fillna(0)

    print("\n--- Environmental Impact Metrics (Thesis Ch. 3 Baseline) ---")
    print("Percentage of 'Hazardous' Days (AQI > 150) by Year:")
    print(pct_hazardous.round(2))

    printGraphAQI(aqi_DataSet)

    printGraphAQIHeatMap(aqi_DataSet)
  
    print("Done")


main()