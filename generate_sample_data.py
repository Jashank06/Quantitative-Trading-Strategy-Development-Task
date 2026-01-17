"""
Quick script to generate sample NIFTY data for the project
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

print("Generating sample NIFTY data...")

# Generate date range: 1 year of 5-min data
end_date = datetime.now()
start_date = end_date - timedelta(days=365)

# Generate timestamps for 5-min intervals (market hours: 9:15 AM - 3:30 PM IST)
# Approximately 75 candles per day for ~252 trading days
timestamps = pd.date_range(start=start_date, end=end_date, freq='5min')
# Filter to market hours (simplified)
timestamps = [t for t in timestamps if 9 <= t.hour < 16][:20000]  # ~20k data points

print(f"Generating {len(timestamps)} timestamps from {timestamps[0]} to {timestamps[-1]}")

# Generate synthetic NIFTY spot data
base_price = 19500
returns = np.random.normal(0.0001, 0.015, len(timestamps))
prices = base_price * np.exp(np.cumsum(returns))

spot_data = []
for i,  ts in enumerate(timestamps):
    close = prices[i]
    open_price = close * (1 + np.random.normal(0, 0.002))
    high = max(open_price, close) * (1 + abs(np.random.normal(0, 0.005)))
    low = min(open_price, close) * (1 - abs(np.random.normal(0, 0.005)))
    volume = int(np.random.lognormal(15, 1))
    
    spot_data.append({
        'timestamp': ts,
        'open': open_price,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume
    })

spot_df = pd.DataFrame(spot_data)
print(f"✅ Spot data: {spot_df.shape}")

# Generate futures data (spot + basis)
futures_df = spot_df.copy()
futures_df['open'] = futures_df['open'] * 1.008
futures_df['high'] = futures_df['high'] * 1.008
futures_df['low'] = futures_df['low'] * 1.008
futures_df['close'] = futures_df['close'] * 1.008
futures_df['open_interest'] = np.random.randint(40000000, 60000000, len(futures_df))
futures_df['contract_month'] = futures_df['timestamp'].dt.strftime('%Y-%m')
print(f"✅ Futures data: {futures_df.shape}")

# Generate options data (simplified - ATM options only for demo)
options_data = []
for _, row in spot_df.iterrows():
    spot_price = row['close']
    atm_strike = round(spot_price / 50) * 50
    
    for option_type in ['CE', 'PE']:
        for strike_offset in [-100, -50, 0, 50, 100]:
            strike = atm_strike + strike_offset
            moneyness = (spot_price - strike) / spot_price
            
            # Simple IV simulation
            iv = 0.15 + abs(moneyness) * 0.3
            
            # Simple LTP simulation
            if option_type == 'CE':
                intrinsic = max(0, spot_price - strike)
            else:
                intrinsic = max(0, strike - spot_price)
            
            time_value = abs(strike - spot_price) * 0.1 * iv
            ltp = intrinsic + time_value
            
            options_data.append({
                'timestamp': row['timestamp'],
                'strike': strike,
                'option_type': option_type,
                'ltp': max(0.05, ltp),
                'iv': min(0.5, max(0.08, iv)),
                'volume': int(np.random.lognormal(8, 2)),
                'open_interest': int(np.random.lognormal(10, 2)),
                'spot_price': spot_price
            })

options_df = pd.DataFrame(options_data)
print(f"✅ Options data: {options_df.shape}")

# Save data
os.makedirs('data', exist_ok=True)
spot_df.to_csv('data/nifty_spot_5min.csv', index=False)
futures_df.to_csv('data/nifty_futures_5min.csv', index=False)
options_df.to_csv('data/nifty_options_5min.csv', index=False)

print("\n🎉 Data saved successfully!")
print("- data/nifty_spot_5min.csv")
print("- data/nifty_futures_5min.csv")
print("- data/nifty_options_5min.csv")
print(f"\nData summary:")
print(f"  Spot: {len(spot_df):,} rows")
print(f"  Futures: {len(futures_df):,} rows")
print(f"  Options: {len(options_df):,} rows")
