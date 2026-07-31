import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns



# Set scientific plotting standards
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'font.size': 11, 'axes.labelsize': 12, 'axes.titlesize': 13})

def process_agricultural_fire_data(file_path):
    """
    Processes NASA FIRMS active fire satellite data.
    Filters for North-Western/Northern Indian agricultural belts if coordinates allow,
    and aggregates fires by month to measure seasonal stubble burning intensity.
    """
    print("Parsing NASA FIRMS Satellite Active Fire Dataset...")
    
    # Load the downloaded CSV
    df_fire = pd.read_csv(file_path)
    
    # Standardize column casing
    df_fire.columns = df_fire.columns.str.lower()
    
    # Parse dates cleanly
    df_fire['acq_date'] = pd.to_datetime(df_fire['acq_date'])
    df_fire['Year'] = df_fire['acq_date'].dt.year
    df_fire['Month'] = df_fire['acq_date'].dt.month
    
    # Context Safeguard: Filter bounding coordinates for Northern India (Punjab, Haryana, Delhi, Western UP)
    # Approx bounding box: Lat 28.0 to 32.5, Lon 74.0 to 78.5
    northern_fires = df_fire[
        (df_fire['latitude'].between(28.0, 32.5)) & 
        (df_fire['longitude'].between(74.0, 78.5))
    ].copy()
    
    if northern_fires.empty:
        print("⚠ Bounding box filter yielded no rows. Using full dataset bounds.")
        northern_fires = df_fire.copy()
        
    # Aggregate to monthly summaries
    # Count = Number of active fire pixels detected
    # Sum of FRP = Total thermal energy emitted (proxy for mass burned)
    agri_monthly = northern_fires.groupby(['Year', 'Month']).agg(
        fire_count=('acq_date', 'count'),
        total_frp=('frp', 'sum')
    ).reset_index()
    # 2. Structure Mock Integration with your current master dataframe (e.g., df_master)
    # To merge this with your existing unified data sheet, you would run:
    # df_master = pd.merge(df_existing, agri_monthly, on=['Year', 'Month'], how='left').fillna(0)
    # -----------------------------------------------------------------
    # GRAPH 1: ANNUAL-SEASONAL INTENSITY HEATMAP
    # -----------------------------------------------------------------
    # 3. Generate a quick exploratory analysis chart: The Seasonal Spike Profile
    print("Generating Graph 1: exploratory analysis chart: The Seasonal Spike Profile")
    plt.figure(figsize=(10, 5))
    seasonal_profile = agri_monthly.groupby('Month')['fire_count'].mean()
    
    plt.bar(seasonal_profile.index, seasonal_profile.values, color='#d35400', alpha=0.85)
    plt.xticks(range(1, 13), ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    plt.title('Academic Reference Profile: Average Annual Stubble Burning Cycle (Northern India)')
    plt.xlabel('Climatic Calendar Months')
    plt.ylabel('Average Satellite Active Fire Counts')
    
    plt.tight_layout()
    plt.savefig("./outputs/CropBurning_1.agricultural_burning_seasonal_profile.png", dpi=300)
    print("✓ Diagnostic visualization saved to ./outputs/agricultural_burning_seasonal_profile.png")
    plt.show()

    # -----------------------------------------------------------------
    # GRAPH 2: ANNUAL-SEASONAL INTENSITY HEATMAP
    # -----------------------------------------------------------------
    print("Generating Graph 2: Seasonal Intensity Heatmap...")
    # Pivot the data to create a Matrix: Rows = Years, Columns = Months
    heatmap_matrix = agri_monthly.pivot(index='Year', columns='Month', values='fire_count').fillna(0)
    
    plt.figure(figsize=(12, 6))
    month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    sns.heatmap(
        heatmap_matrix, 
        cmap='YlOrRd', 
        annot=False, 
        cbar_kws={'label': 'Active Fire Pixel Detections'},
        xticklabels=month_labels
    )
    
    plt.title('Figure 4.1: Spatiotemporal Cluster Matrix of Active Biomass Burning (Northern India)', pad=15)
    plt.xlabel('Climatic Calendar Months')
    plt.ylabel('Observation Window (Years)')
    plt.tight_layout()
    plt.savefig("./outputs/CropBurning_2.stubble_burning_seasonal_heatmap.png", dpi=300)
    plt.close()

    # -----------------------------------------------------------------
    # GRAPH 3: LONG-TERM TREND PROJECTION (INCORPORATING FUTURE HORIZON)
    # -----------------------------------------------------------------
    print("Generating Graph 3: Stubble Burning Projection Trend line...")
    # Aggregate to pure annual sums to analyze long-term occurrences
    annual_data = agri_monthly.groupby('Year')['fire_count'].sum().reset_index()
    
    X = annual_data['Year'].values
    Y = annual_data['fire_count'].values
    
    # Fit a robust quadratic polynomial trend line (degree=2) to capture non-linear trajectory acceleration
    poly_coeffs = np.polyfit(X, Y, 2)
    poly_func = np.poly1d(poly_coeffs)
    
    # Project 5 years into the future
    future_years = np.arange(X.min(), X.max() + 6)
    projected_fires = poly_func(future_years)
    
    plt.figure(figsize=(10, 5.5))
    
    # Plot historical data points
    plt.scatter(X, Y, color='#2c3e50', s=60, zorder=3, label='Observed Satellite Detections (NASA)')
    
    # Plot continuous historical + projected line
    plt.plot(future_years, projected_fires, color='#e74c3c', linestyle='--', linewidth=2, label='Polynomial Trend Projection (Degree 2)')
    
    # Highlight the projection zone visually
    plt.axvline(x=X.max(), color='#7f8c8d', linestyle=':', alpha=0.8)
    plt.axvspan(X.max(), future_years.max(), color='#f1c40f', alpha=0.1, label='Predictive Projection Window')
    
    plt.title('Figure 4.2: Polynomial Trend Trajectory & Predictive Horizon for Crop Residue Burning', pad=15)
    plt.xlabel('Chronological Timeline (Years)')
    plt.ylabel('Annual Aggregate Fire Occurrences')
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("./outputs/CropBurning_3.stubble_burning_trend_projection.png", dpi=300)
    plt.close()
    
    print("✓ All visual assets exported to the './outputs' directory successfully.")
    return agri_monthly

# =====================================================================
# PIPELINE EXECUTION & INTEGRATION EXAMPLE
# =====================================================================
if __name__ == "__main__":
    # Create output directory
    os.makedirs("./outputs", exist_ok=True)
    
    # Path placeholder for your NASA FIRMS download file
    # Example filename: "fire_archive_M-C61_391456.csv"
    fire_csv_path = "./archive/fire_archive_M-C61_775220.csv"
    
    try:
        # 1. Extract agricultural metrics
        df_agri = process_agricultural_fire_data(fire_csv_path)
        

        
    except FileNotFoundError:
        print(f"⚠ Could not find '{fire_csv_path}'. Please place your NASA FIRMS CSV in the directory to run the calculation loop.")


# Once you run this merge, look closely at October and November. By plotting your fire_count or total_frp variables as a dual-axis line chart against Delhi’s winter pm25 levels, you will show a striking graphical overlap.

# You can then run a multi-variable regression:
    # $$\text{AQI} = \beta_0 + \beta_1(\text{Vehicular Emissions}) + \beta_2(\text{Fire Radiative Power}) + \beta_3(\text{Temperature}) + \epsilon$$

