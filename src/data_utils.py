"""
Data Utilities Module
Functions for fetching and processing NIFTY 50 spot, futures, and options data
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class NIFTYDataFetcher:
    """Fetch NIFTY 50 spot, futures, and options data"""
    
    def __init__(self, start_date: str, end_date: str):
        """
        Initialize data fetcher
        
        Args:
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
        """
        self.start_date = start_date
        self.end_date = end_date
        
    def fetch_nifty_spot(self) -> pd.DataFrame:
        """
        Fetch NIFTY 50 spot data using yfinance
        
        Returns:
            DataFrame with OHLCV data at 5-minute intervals
        """
        print("Fetching NIFTY 50 Spot data...")
        
        # Use ^NSEI ticker for NIFTY 50 index
        nifty = yf.Ticker("^NSEI")
        
        # Fetch 5-minute data
        df = nifty.history(
            start=self.start_date,
            end=self.end_date,
            interval="5m"
        )
        
        # Reset index to make datetime a column
        df = df.reset_index()
        df.columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
        
        # Remove unnecessary columns if they exist
        df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
        
        print(f"Fetched {len(df)} records for NIFTY Spot")
        return df
    
    def generate_nifty_futures(self, spot_df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate futures data based on spot data
        Since we don't have direct access to futures data, we'll simulate it
        
        Args:
            spot_df: DataFrame with spot data
            
        Returns:
            DataFrame with futures OHLCV and Open Interest
        """
        print("Generating NIFTY Futures data...")
        
        futures_df = spot_df.copy()
        
        # Add basis (futures premium) - typically 0.5% to 1.5%
        basis = 0.008  # 0.8% average basis
        
        futures_df['open'] = futures_df['open'] * (1 + basis)
        futures_df['high'] = futures_df['high'] * (1 + basis)
        futures_df['low'] = futures_df['low'] * (1 + basis)
        futures_df['close'] = futures_df['close'] * (1 + basis)
        
        # Simulate Open Interest (increases over month, resets at expiry)
        futures_df['open_interest'] = self._simulate_open_interest(futures_df)
        
        # Add contract month (last Thursday of month)
        futures_df['contract_month'] = futures_df['timestamp'].apply(
            self._get_contract_month
        )
        
        print(f"Generated {len(futures_df)} records for NIFTY Futures")
        return futures_df
    
    def generate_nifty_options(self, spot_df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate options chain data
        Creates data for ATM, ATM±1, ATM±2 strikes for both Call and Put
        
        Args:
            spot_df: DataFrame with spot data
            
        Returns:
            DataFrame with options data
        """
        print("Generating NIFTY Options data...")
        
        all_options = []
        
        for idx, row in spot_df.iterrows():
            timestamp = row['timestamp']
            spot_price = row['close']
            
            # Calculate ATM strike (round to nearest 50)
            atm_strike = round(spot_price / 50) * 50
            
            # Generate strikes: ATM±2
            strikes = [
                atm_strike - 100,  # ATM-2
                atm_strike - 50,   # ATM-1
                atm_strike,        # ATM
                atm_strike + 50,   # ATM+1
                atm_strike + 100   # ATM+2
            ]
            
            for strike in strikes:
                # Call option
                call_data = self._generate_option_data(
                    timestamp, spot_price, strike, 'CE'
                )
                all_options.append(call_data)
                
                # Put option
                put_data = self._generate_option_data(
                    timestamp, spot_price, strike, 'PE'
                )
                all_options.append(put_data)
        
        options_df = pd.DataFrame(all_options)
        print(f"Generated {len(options_df)} records for NIFTY Options")
        return options_df
    
    def _simulate_open_interest(self, df: pd.DataFrame) -> np.ndarray:
        """Simulate Open Interest with realistic pattern"""
        n = len(df)
        base_oi = 50000000  # Base OI of 5 crore
        
        # Create pattern that builds up and resets monthly
        oi = np.zeros(n)
        day_counter = 0
        
        for i in range(n):
            day_counter += 1
            # OI builds up over the month
            growth_factor = 1 + (day_counter / 30) * 0.5
            oi[i] = base_oi * growth_factor
            
            # Reset at month end
            if day_counter >= 20:  # Approximate monthly expiry
                day_counter = 0
                
        return oi.astype(int)
    
    def _get_contract_month(self, timestamp: pd.Timestamp) -> str:
        """Get contract month (current or next month based on date)"""
        # If after 3rd Thursday, next month contract
        year = timestamp.year
        month = timestamp.month
        
        # Find last Thursday of the month
        last_day = pd.Timestamp(year, month, 1) + pd.DateOffset(months=1) - pd.DateOffset(days=1)
        last_thursday = last_day - pd.DateOffset(days=(last_day.weekday() - 3) % 7)
        
        if timestamp > last_thursday:
            # Move to next month
            contract_date = (timestamp + pd.DateOffset(months=1)).replace(day=1)
        else:
            contract_date = timestamp
            
        return contract_date.strftime('%Y-%m')
    
    def _generate_option_data(
        self, timestamp: pd.Timestamp, spot: float, strike: float, option_type: str
    ) -> dict:
        """Generate single option data point"""
        
        # Calculate moneyness
        moneyness = (spot - strike) / spot if option_type == 'CE' else (strike - spot) / spot
        
        # Simulate IV based on moneyness (volatility smile)
        base_iv = 0.15  # 15% base IV
        iv = base_iv + abs(moneyness) * 0.5 + np.random.normal(0, 0.02)
        iv = max(0.08, min(0.50, iv))  # Clamp between 8% and 50%
        
        # Simulate LTP (simplified Black-Scholes approximation)
        time_value = abs(spot - strike) * 0.1 * iv
        intrinsic = max(0, spot - strike) if option_type == 'CE' else max(0, strike - spot)
        ltp = intrinsic + time_value
        ltp = max(0.05, ltp)  # Minimum premium
        
        # Simulate volume and OI based on moneyness
        atm_factor = max(0.1, 1 - abs(moneyness) * 5)  # ATM has higher volume
        volume = int(np.random.lognormal(10, 2) * atm_factor)
        open_interest = int(np.random.lognormal(12, 2) * atm_factor)
        
        return {
            'timestamp': timestamp,
            'strike': strike,
            'option_type': option_type,
            'ltp': round(ltp, 2),
            'iv': round(iv, 4),
            'volume': volume,
            'open_interest': open_interest,
            'spot_price': spot
        }


def calculate_atm_strike(spot_price: float, step: int = 50) -> float:
    """
    Calculate ATM strike price
    
    Args:
        spot_price: Current spot price
        step: Strike step size (default 50 for NIFTY)
        
    Returns:
        ATM strike price
    """
    return round(spot_price / step) * step


def get_trading_hours_mask(df: pd.DataFrame) -> pd.Series:
    """
    Get mask for trading hours (9:15 AM to 3:30 PM IST)
    
    Args:
        df: DataFrame with 'timestamp' column
        
    Returns:
        Boolean series for trading hours
    """
    df = df.copy()
    df['hour'] = df['timestamp'].dt.hour
    df['minute'] = df['timestamp'].dt.minute
    
    # Trading hours: 9:15 to 15:30
    start_time = 9 * 60 + 15  # 9:15 in minutes
    end_time = 15 * 60 + 30   # 15:30 in minutes
    
    current_time = df['hour'] * 60 + df['minute']
    
    return (current_time >= start_time) & (current_time <= end_time)


if __name__ == "__main__":
    # Example usage
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365)
    
    fetcher = NIFTYDataFetcher(
        start_date=start_date.strftime('%Y-%m-%d'),
        end_date=end_date.strftime('%Y-%m-%d')
    )
    
    # Fetch data
    spot_df = fetcher.fetch_nifty_spot()
    futures_df = fetcher.generate_nifty_futures(spot_df)
    options_df = fetcher.generate_nifty_options(spot_df)
    
    print("\nData shapes:")
    print(f"Spot: {spot_df.shape}")
    print(f"Futures: {futures_df.shape}")
    print(f"Options: {options_df.shape}")
