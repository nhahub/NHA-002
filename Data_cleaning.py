import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ======================================================
# STATE NAME NORMALIZATION
# ======================================================
STATE_MAPPING = {
    'Alabama': 'AL', 'Alaska': 'AK', 'Arizona': 'AZ', 'Arkansas': 'AR',
    'California': 'CA', 'Colorado': 'CO', 'Connecticut': 'CT', 'Delaware': 'DE',
    'Florida': 'FL', 'Georgia': 'GA', 'Hawaii': 'HI', 'Idaho': 'ID',
    'Illinois': 'IL', 'Indiana': 'IN', 'Iowa': 'IA', 'Kansas': 'KS',
    'Kentucky': 'KY', 'Louisiana': 'LA', 'Maine': 'ME', 'Maryland': 'MD',
    'Massachusetts': 'MA', 'Michigan': 'MI', 'Minnesota': 'MN', 'Mississippi': 'MS',
    'Missouri': 'MO', 'Montana': 'MT', 'Nebraska': 'NE', 'Nevada': 'NV',
    'New Hampshire': 'NH', 'New Jersey': 'NJ', 'New Mexico': 'NM', 'New York': 'NY',
    'North Carolina': 'NC', 'North Dakota': 'ND', 'Ohio': 'OH', 'Oklahoma': 'OK',
    'Oregon': 'OR', 'Pennsylvania': 'PA', 'Rhode Island': 'RI', 'South Carolina': 'SC',
    'South Dakota': 'SD', 'Tennessee': 'TN', 'Texas': 'TX', 'Utah': 'UT',
    'Vermont': 'VT', 'Virginia': 'VA', 'Washington': 'WA', 'West Virginia': 'WV',
    'Wisconsin': 'WI', 'Wyoming': 'WY', 'District Of Columbia': 'DC'
}
REVERSE_STATE_MAPPING = {v: k for k, v in STATE_MAPPING.items()}

# ======================================================
# LOAD DATASETS
# ======================================================
print("📥 Loading datasets...")
accidents_df = pd.read_csv(
    r"C:\Users\Habiba Shawky\.cache\kagglehub\datasets\sobhanmoosavi\us-accidents\versions\13\US_Accidents_March23.csv"
)
traffic_df = pd.read_csv(
    r"C:\Users\Habiba Shawky\OneDrive\Documents\us_congestion_2016_2022_sample_2m.csv"
)

print(f"✅ Accidents: {accidents_df.shape}")
print(f"✅ Traffic: {traffic_df.shape}\n")

# ======================================================
# PARSE DATES
# ======================================================
print("🕓 Parsing dates...")
accidents_df['Start_Time'] = pd.to_datetime(accidents_df['Start_Time'], errors='coerce')
accidents_df['Year'] = accidents_df['Start_Time'].dt.year
accidents_df['Month'] = accidents_df['Start_Time'].dt.month

traffic_df['StartTime'] = pd.to_datetime(traffic_df['StartTime'], errors='coerce', utc=True)
traffic_df['Year'] = traffic_df['StartTime'].dt.year
traffic_df['Month'] = traffic_df['StartTime'].dt.month

# ======================================================
# CLEAN LOCATION FIELDS
# ======================================================
print("📍 Cleaning and standardizing location fields...")

def normalize_state(val):
    if pd.isna(val):
        return np.nan
    val = str(val).strip().title()
    if val in STATE_MAPPING:
        return STATE_MAPPING[val]
    val = val.upper()
    if val in REVERSE_STATE_MAPPING:
        return val
    return np.nan

for df in [accidents_df, traffic_df]:
    df['State'] = df['State'].apply(normalize_state)
    df['County'] = df['County'].astype(str).str.strip().str.title()
    df['City'] = df['City'].astype(str).str.strip().str.title()

# Drop rows missing critical info
for df_name, df in [('accidents', accidents_df), ('traffic', traffic_df)]:
    before = len(df)
    df.dropna(subset=['State', 'County', 'City', 'Year', 'Month'], inplace=True)
    print(f"   ✓ {df_name}: dropped {before - len(df):,} invalid rows")

# ======================================================
# CREATE MERGE KEYS (City + County + State + Year + Month)
# ======================================================
print("\n🔑 Creating merge keys (Year-Month-State-County-City)...")

for df, name in [(accidents_df, 'accidents'), (traffic_df, 'traffic')]:
    df['merge_key'] = (
        df['Year'].astype(str) + '-' +
        df['Month'].astype(str).str.zfill(2) + '_' +
        df['State'] + '_' +
        df['County'] + '_' +
        df['City']
    )
    print(f"   ✓ {name}: {df['merge_key'].nunique()} unique location-month keys")

# ======================================================
# AGGREGATE DATASETS BY LOCATION-MONTH
# ======================================================
print("\n📊 Aggregating by month-location...")

accidents_agg = accidents_df.groupby('merge_key').agg({
    'Year': 'first', 'Month': 'first', 'State': 'first', 'County': 'first', 'City': 'first',
    'ID': 'count', 'Severity': 'mean', 'Start_Lat': 'mean', 'Start_Lng': 'mean',
    'Distance(mi)': 'mean', 'Temperature(F)': 'mean', 'Humidity(%)': 'mean',
    'Pressure(in)': 'mean', 'Visibility(mi)': 'mean', 'Wind_Speed(mph)': 'mean',
    'Precipitation(in)': 'mean'
}).reset_index().rename(columns={'ID': 'Accident_Count'})

traffic_agg = traffic_df.groupby('merge_key').agg({
    'Year': 'first', 'Month': 'first', 'State': 'first', 'County': 'first', 'City': 'first',
    'ID': 'count', 'Severity': 'mean', 'Start_Lat': 'mean', 'Start_Lng': 'mean',
    'DelayFromTypicalTraffic(mins)': 'mean', 'DelayFromFreeFlowSpeed(mins)': 'mean',
    'Distance(mi)': 'mean', 'Temperature(F)': 'mean', 'Humidity(%)': 'mean',
    'Pressure(in)': 'mean', 'Visibility(mi)': 'mean', 'WindSpeed(mph)': 'mean',
    'Precipitation(in)': 'mean'
}).reset_index().rename(columns={
    'ID': 'Traffic_Event_Count',
    'Severity': 'Traffic_Severity',
    'Start_Lat': 'Traffic_Lat', 'Start_Lng': 'Traffic_Lng',
    'Distance(mi)': 'Traffic_Distance',
    'Temperature(F)': 'Traffic_Temp',
    'Humidity(%)': 'Traffic_Humidity',
    'Pressure(in)': 'Traffic_Pressure',
    'Visibility(mi)': 'Traffic_Visibility',
    'WindSpeed(mph)': 'Traffic_WindSpeed',
    'Precipitation(in)': 'Traffic_Precip'
})

# ======================================================
# MERGE BY EXACT LOCATION + TIME
# ======================================================
print("\n🔗 Merging datasets (exact match on Year, Month, State, County, City)...")

merged = pd.merge(
    accidents_agg,
    traffic_agg,
    on=['Year', 'Month', 'State', 'County', 'City'],
    how='inner',
    suffixes=('_acc', '_trf')
)

print(f"   ✓ Merged shape: {merged.shape}")

# ======================================================
# COMBINE LAT/LNG AND WEATHER SAFELY
# ======================================================
merged['Latitude'] = merged['Start_Lat'].combine_first(merged['Traffic_Lat'])
merged['Longitude'] = merged['Start_Lng'].combine_first(merged['Traffic_Lng'])

weather_pairs = [
    ('Temperature(F)', 'Traffic_Temp', 'Temperature(F)'),
    ('Humidity(%)', 'Traffic_Humidity', 'Humidity(%)'),
    ('Pressure(in)', 'Traffic_Pressure', 'Pressure(in)'),
    ('Visibility(mi)', 'Traffic_Visibility', 'Visibility(mi)'),
    ('Precipitation(in)', 'Traffic_Precip', 'Precipitation(in)'),
    ('Wind_Speed(mph)', 'Traffic_WindSpeed', 'Wind_Speed(mph)')
]

for acc_col, trf_col, final_col in weather_pairs:
    if acc_col in merged.columns and trf_col in merged.columns:
        merged[final_col] = merged[acc_col].combine_first(merged[trf_col])

# ======================================================
# CLEANUP & FINALIZE
# ======================================================
drop_cols = [c for c in merged.columns if c.endswith('_acc') or c.endswith('_trf')]
merged.drop(columns=drop_cols, inplace=True, errors='ignore')

# Drop rows missing required fields
merged.dropna(subset=['City', 'State', 'County', 'Accident_Count', 'Traffic_Event_Count'], inplace=True)

print(f"✅ Final dataset: {merged.shape[0]} rows, {merged.shape[1]} columns (no cross-state confusion)")

# ======================================================
# SAVE OUTPUT
# ======================================================
output_file = r"C:\Users\Habiba Shawky\Downloads\accidents_traffic_merged_correct.csv"
merged.to_csv(output_file, index=False)
print(f"💾 Saved cleaned dataset to: {output_file}")
