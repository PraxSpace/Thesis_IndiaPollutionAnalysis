import pandas as pd
import requests

def get_openaq_pm25(city_name, date_from, date_to, api_key):
    """Fetches daily PM2.5 data for a specific city from OpenAQ API."""
    url = "https://api.openaq.org/v2/measurements"
    
    params = {
        "city": city_name,
        "parameter": "pm25",
        "date_from": date_from,
        "date_to": date_to,
        "limit": 10000, 
        "order_by": "datetime",
        "sort": "asc"
    }
    
    headers = {"X-API-Key": api_key}
    response = requests.get(url, params=params, headers=headers)
    
    if response.status_code != 200:
        print(f"Error for {city_name}: {response.text}")
        return pd.DataFrame()
        
    data = response.json().get('results', [])
    
    # Extract UTC dates and pollutant values
    records = [{"date": pd.to_datetime(row['date']['utc']).date(), 
                f"{city_name}_PM25": row['value']} for row in data]
        
    df = pd.DataFrame(records)
    
    # Resample multiple hourly sensor readings into a single daily average
    df = df.groupby('date').mean().reset_index()
    df['date'] = pd.to_datetime(df['date'])
    
    return df

# Set your timeframe (e.g., peak winter inversion months)
START_DATE = "2022-10-01"
END_DATE = "2023-03-31"
API_KEY = "YOUR_OPENAQ_API_KEY" # Register at explore.openaq.org

# 1. Ingest Data
print("Fetching Kraków data...")
df_krakow = get_openaq_pm25("Kraków", START_DATE, END_DATE, API_KEY)

print("Fetching Delhi data...")
df_delhi = get_openaq_pm25("Delhi", START_DATE, END_DATE, API_KEY)

# 2. Chronological Alignment & Missing Value Imputation
# Merging on the shared temporal axis
aligned_df = pd.merge(df_delhi, df_krakow, on='date', how='outer').sort_values('date')

# Fill missing days forward then backward, consistent with your existing ETL pipeline
aligned_df = aligned_df.ffill().bfill() 

print("\nSuccessfully aligned Delhi and Kraków PM2.5 trajectories:")
print(aligned_df.head())