import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
plt.rcParams['svg.fonttype'] = 'none'
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'font.size': 11, 'axes.labelsize': 12, 'axes.titlesize': 13})
def process_agricultural_fire_data(file_path):
    """
    Processes NASA FIRMS active fire satellite data.
    Filters for North-Western/Northern Indian agricultural belts if coordinates allow,
    and aggregates fires by month to measure seasonal stubble burning intensity.
    """
    print("Parsing NASA FIRMS Satellite Active Fire Dataset.")
    # Load the downloaded CSV
    df_fire = pd.read_csv(file_path)
    # Standardize column casing
    df_fire.columns = df_fire.columns.str.lower()
    # Parse dates cleanly
    df_fire['acq_date'] = pd.to_datetime(df_fire['acq_date'])
    df_fire['Year'] = df_fire['acq_date'].dt.year
    df_fire['Month'] = df_fire['acq_date'].dt.month
    # Exclude the incomplete 2026 year to prevent downward skewing
    df_fire = df_fire[df_fire['Year'] < 2026].copy()
    # Context Safeguard: Filter bounding coordinates for Northern India (Punjab, Haryana, Delhi, Western UP)
    # Approx bounding box: Lat 28.0 to 32.5, Lon 74.0 to 78.5
    northern_fires = df_fire[
        (df_fire['latitude'].between(28.0, 32.5)) & 
        (df_fire['longitude'].between(74.0, 78.5))
    ].copy()
    if northern_fires.empty:
        print("Bounding box filter yielded no rows. Using full dataset bounds.")
        northern_fires = df_fire.copy()
    # Aggregate to monthly summaries
    # Count = Number of active fire pixels detected
    # Sum of FRP = Total thermal energy emitted (proxy for mass burned)
    agri_monthly = northern_fires.groupby(['Year', 'Month']).agg(
        fire_count=('acq_date', 'count'),
        total_frp=('frp', 'sum')
    ).reset_index()
    # GRAPH 1: ANNUAL-SEASONAL INTENSITY HEATMAP
    print("Generating Graph 1: exploratory analysis chart: The Seasonal Spike Profile")
    plt.figure(figsize=(10, 5))
    seasonal_profile = agri_monthly.groupby('Month')['fire_count'].mean()
    plt.bar(seasonal_profile.index, seasonal_profile.values, color='#d35400', alpha=0.85)
    plt.xticks(range(1, 13), ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    plt.title('Academic Reference Profile: Average Annual Stubble Burning Cycle (Northern India)')
    plt.xlabel('Climatic Calendar Months')
    plt.ylabel('Average Satellite Active Fire Counts')
    plt.tight_layout()
    plt.savefig("./outputs/CropBurning_1.agricultural_burning_seasonal_profile.svg", dpi=300, format='svg', bbox_inches='tight')
    plt.show()
    plt.close()
    print("All visual assets exported to the './outputs' directory successfully.")
    return agri_monthly

# PIPELINE EXECUTION & INTEGRATION EXAMPLE
if __name__ == "__main__":
    # Create output directory
    os.makedirs("./outputs", exist_ok=True)
    fire_csv_path = "./archive/fire_archive_M-C61_775220.csv"
    try:
        # 1. Extract agricultural metrics
        df_agri = process_agricultural_fire_data(fire_csv_path)
    except FileNotFoundError:
        print(f"⚠ Could not find '{fire_csv_path}'. Please place your NASA FIRMS CSV in the directory to run the calculation loop.")