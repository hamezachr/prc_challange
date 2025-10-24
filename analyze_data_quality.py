import pandas as pd
import numpy as np
import glob

# Analyze data quality across multiple flights
flight_files = glob.glob('flights_train/*.parquet')[:10]  # Sample 10 flights
print(f'Analyzing {len(flight_files)} flights...')

for i, file in enumerate(flight_files):
    flight = pd.read_parquet(file)
    flight_id = flight['flight_id'].iloc[0]
    
    # Basic stats
    print(f'\nFlight {i+1}: {flight_id}')
    print(f'  Records: {len(flight)}')
    duration_hours = (flight["timestamp"].max() - flight["timestamp"].min()).total_seconds()/3600
    print(f'  Duration: {duration_hours:.1f} hours')
    print(f'  Aircraft: {flight["typecode"].iloc[0]}')
    
    # Data completeness
    print(f'  Altitude coverage: {(~flight["altitude"].isna()).mean()*100:.1f}%')
    print(f'  Groundspeed coverage: {(~flight["groundspeed"].isna()).mean()*100:.1f}%')
    print(f'  Mach coverage: {(~flight["mach"].isna()).mean()*100:.1f}%')
    print(f'  TAS coverage: {(~flight["TAS"].isna()).mean()*100:.1f}%')
    print(f'  CAS coverage: {(~flight["CAS"].isna()).mean()*100:.1f}%')
    print(f'  Vertical rate coverage: {(~flight["vertical_rate"].isna()).mean()*100:.1f}%')
    
    # Source distribution
    source_dist = flight['source'].value_counts()
    print(f'  Sources: {dict(source_dist)}')
    
    # Altitude range
    alt_min, alt_max = flight['altitude'].min(), flight['altitude'].max()
    print(f'  Altitude range: {alt_min:.0f} - {alt_max:.0f} ft')

# Analyze fuel consumption patterns
print('\n' + '='*50)
print('FUEL CONSUMPTION ANALYSIS')
print('='*50)

fuel_train = pd.read_parquet('fuel_train.parquet')
print(f'Total fuel intervals: {len(fuel_train)}')
print(f'Unique flights: {fuel_train["flight_id"].nunique()}')

# Fuel consumption statistics
print('\nFuel consumption statistics:')
print(fuel_train['fuel_kg'].describe())

# Interval duration analysis
fuel_train['duration_minutes'] = (pd.to_datetime(fuel_train['end']) - pd.to_datetime(fuel_train['start'])).dt.total_seconds() / 60
print('\nInterval duration statistics (minutes):')
print(fuel_train['duration_minutes'].describe())

# Fuel flow rate analysis
fuel_train['fuel_flow_kg_per_min'] = fuel_train['fuel_kg'] / fuel_train['duration_minutes']
print('\nFuel flow rate statistics (kg/min):')
print(fuel_train['fuel_flow_kg_per_min'].describe())

print('\nRealistic fuel flow ranges for commercial aircraft:')
print('- Taxi/Ground: 5-15 kg/min')
print('- Climb: 50-150 kg/min') 
print('- Cruise: 20-80 kg/min')
print('- Descent: 10-40 kg/min')