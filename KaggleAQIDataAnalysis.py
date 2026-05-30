import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import seaborn as sns
import matplotlib.pyplot as plt

print("Check1")

def readAQIData(fileName):
    data = pd.read_csv(fileName)
    print(data.head())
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

    printGraphAQI(aqi_DataSet)

    printGraphAQIHeatMap(aqi_DataSet)

    print("Done")


main()