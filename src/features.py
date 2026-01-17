"""
Feature Engineering Module
Calculate technical indicators and derived features
"""

import pandas as pd
import numpy as np
from typing import Dict, List


class FeatureEngineer:
    """Generate technical indicators and derived features"""
    
    def __init__(self):
        pass
    
    def calculate_ema(self, df: pd.DataFrame, column: str, period: int) -> pd.Series:
        """
        Calculate Exponential Moving Average
        
        Args:
            df: DataFrame with price data
            column: Column name to calculate EMA on
            period: EMA period
            
        Returns:
            EMA series
        """
        return df[column].ewm(span=period, adjust=False).mean()
    
    def add_ema_features(self, df: pd.DataFrame, price_col: str = 'spot_close') -> pd.DataFrame:
        """
        Add EMA indicators (5 and 15 period)
        
        Args:
            df: DataFrame with price data
            price_col: Column name for price
            
        Returns:
            DataFrame with EMA features added
        """
        df = df.copy()
        
        df['ema_5'] = self.calculate_ema(df, price_col, 5)
        df['ema_15'] = self.calculate_ema(df, price_col, 15)
        
        # EMA crossover signal
        df['ema_diff'] = df['ema_5'] - df['ema_15']
        df['ema_signal'] = 0
        df.loc[df['ema_diff'] > 0, 'ema_signal'] = 1  # Bullish
        df.loc[df['ema_diff'] < 0, 'ema_signal'] = -1  # Bearish
        
        # Detect crossovers
        df['ema_crossover'] = df['ema_signal'].diff()
        
        return df
    
    def calculate_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate returns for spot and futures
        
        Args:
            df: DataFrame with price data
            
        Returns:
            DataFrame with returns added
        """
        df = df.copy()
        
        # Spot returns
        if 'spot_close' in df.columns:
            df['spot_returns'] = df['spot_close'].pct_change()
            df['spot_log_returns'] = np.log(df['spot_close'] / df['spot_close'].shift(1))
        
        # Futures returns
        if 'fut_close' in df.columns:
            df['fut_returns'] = df['fut_close'].pct_change()
            df['fut_log_returns'] = np.log(df['fut_close'] / df['fut_close'].shift(1))
        
        return df
    
    def calculate_futures_basis(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate futures basis
        
        Args:
            df: DataFrame with spot and futures prices
            
        Returns:
            DataFrame with futures basis added
        """
        df = df.copy()
        
        if 'fut_close' in df.columns and 'spot_close' in df.columns:
            df['futures_basis'] = (df['fut_close'] - df['spot_close']) / df['spot_close']
            df['futures_basis_points'] = df['fut_close'] - df['spot_close']
        
        return df
    
    def calculate_iv_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate IV-based features
        
        Args:
            df: DataFrame with options data
            
        Returns:
            DataFrame with IV features
        """
        df = df.copy()
        
        # Find ATM call and put IV columns
        atm_call_iv_cols = [col for col in df.columns if 'ATM_CE_iv' in col]
        atm_put_iv_cols = [col for col in df.columns if 'ATM_PE_iv' in col]
        
        if atm_call_iv_cols and atm_put_iv_cols:
            # Use first matching column
            call_iv_col = atm_call_iv_cols[0]
            put_iv_col = atm_put_iv_cols[0]
            
            df['atm_call_iv'] = df[call_iv_col]
            df['atm_put_iv'] = df[put_iv_col]
            
            # Average IV
            df['avg_iv'] = (df['atm_call_iv'] + df['atm_put_iv']) / 2
            
            # IV Spread
            df['iv_spread'] = df['atm_call_iv'] - df['atm_put_iv']
            
        return df
    
    def calculate_pcr(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Put-Call Ratio (PCR) - both OI and Volume based
        
        Args:
            df: DataFrame with options data
            
        Returns:
            DataFrame with PCR features
        """
        df = df.copy()
        
        # Find all call and put OI columns
        call_oi_cols = [col for col in df.columns if '_CE_open_interest' in col]
        put_oi_cols = [col for col in df.columns if '_PE_open_interest' in col]
        
        if call_oi_cols and put_oi_cols:
            df['total_call_oi'] = df[call_oi_cols].sum(axis=1)
            df['total_put_oi'] = df[put_oi_cols].sum(axis=1)
            df['pcr_oi'] = df['total_put_oi'] / (df['total_call_oi'] + 1)  # Add 1 to avoid division by zero
        
        # Volume-based PCR
        call_vol_cols = [col for col in df.columns if '_CE_volume' in col]
        put_vol_cols = [col for col in df.columns if '_PE_volume' in col]
        
        if call_vol_cols and put_vol_cols:
            df['total_call_volume'] = df[call_vol_cols].sum(axis=1)
            df['total_put_volume'] = df[put_vol_cols].sum(axis=1)
            df['pcr_volume'] = df['total_put_volume'] / (df['total_call_volume'] + 1)
        
        return df
    
    def calculate_delta_neutral_ratio(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Delta Neutral Ratio
        
        Args:
            df: DataFrame with Greeks data
            
        Returns:
            DataFrame with Delta Neutral Ratio
        """
        df = df.copy()
        
        # Find ATM delta columns
        call_delta_cols = [col for col in df.columns if 'ATM_CE_delta' in col]
        put_delta_cols = [col for col in df.columns if 'ATM_PE_delta' in col]
        
        if call_delta_cols and put_delta_cols:
            df['atm_call_delta'] = df[call_delta_cols[0]]
            df['atm_put_delta'] = df[put_delta_cols[0]]
            
            df['delta_neutral_ratio'] = (
                abs(df['atm_call_delta']) / (abs(df['atm_put_delta']) + 0.0001)
            )
        
        return df
    
    def calculate_gamma_exposure(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Gamma Exposure
        GEX = Spot Price × Gamma × Open Interest
        
        Args:
            df: DataFrame with Greeks and OI data
            
        Returns:
            DataFrame with Gamma Exposure
        """
        df = df.copy()
        
        # Find gamma and OI columns
        gamma_cols = [col for col in df.columns if '_gamma' in col]
        oi_cols = [col for col in df.columns if '_open_interest' in col]
        
        if gamma_cols and oi_cols and 'spot_close' in df.columns:
            # Calculate for each strike
            total_gex = 0
            
            for gamma_col in gamma_cols:
                # Find corresponding OI column
                strike_label = gamma_col.split('_gamma')[0]
                matching_oi = [col for col in oi_cols if strike_label in col]
                
                if matching_oi:
                    oi_col = matching_oi[0]
                    gex = df['spot_close'] * df[gamma_col] * df[oi_col]
                    total_gex += gex
            
            df['gamma_exposure'] = total_gex
        
        return df
    
    def calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """
        Calculate Average True Range
        
        Args:
            df: DataFrame with OHLC data
            period: ATR period
            
        Returns:
            DataFrame with ATR
        """
        df = df.copy()
        
        if all(col in df.columns for col in ['spot_high', 'spot_low', 'spot_close']):
            high_low = df['spot_high'] - df['spot_low']
            high_close = abs(df['spot_high'] - df['spot_close'].shift(1))
            low_close = abs(df['spot_low'] - df['spot_close'].shift(1))
            
            true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            df['atr'] = true_range.rolling(window=period).mean()
        
        return df
    
    def add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add time-based features
        
        Args:
            df: DataFrame with timestamp
            
        Returns:
            DataFrame with time features
        """
        df = df.copy()
        
        if 'timestamp' in df.columns:
            df['hour'] = df['timestamp'].dt.hour
            df['minute'] = df['timestamp'].dt.minute
            df['day_of_week'] = df['timestamp'].dt.dayofweek
            df['day_of_month'] = df['timestamp'].dt.day
            
            # Market session (0: opening, 1: mid-day, 2: closing)
            df['market_session'] = 1
            df.loc[df['hour'] < 11, 'market_session'] = 0  # Opening session
            df.loc[df['hour'] >= 15, 'market_session'] = 2  # Closing session
        
        return df
    
    def add_lag_features(self, df: pd.DataFrame, columns: List[str], lags: List[int]) -> pd.DataFrame:
        """
        Add lagged features
        
        Args:
            df: DataFrame
            columns: Columns to create lags for
            lags: List of lag periods
            
        Returns:
            DataFrame with lag features
        """
        df = df.copy()
        
        for col in columns:
            if col in df.columns:
                for lag in lags:
                    df[f'{col}_lag{lag}'] = df[col].shift(lag)
        
        return df
    
    def add_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add all features to the dataset
        
        Args:
            df: Merged dataframe with spot, futures, and options
            
        Returns:
            DataFrame with all features
        """
        print("Adding all features...")
        
        df = df.copy()
        
        # Technical indicators
        df = self.add_ema_features(df)
        df = self.calculate_atr(df)
        
        # Returns
        df = self.calculate_returns(df)
        
        # Futures basis
        df = self.calculate_futures_basis(df)
        
        # IV features
        df = self.calculate_iv_features(df)
        
        # PCR
        df = self.calculate_pcr(df)
        
        # Greeks-based features (if Greeks are already calculated)
        df = self.calculate_delta_neutral_ratio(df)
        df = self.calculate_gamma_exposure(df)
        
        # Time features
        df = self.add_time_features(df)
        
        # Lag features for key indicators
        lag_columns = ['spot_returns', 'avg_iv', 'pcr_oi', 'ema_diff']
        lag_columns = [col for col in lag_columns if col in df.columns]
        df = self.add_lag_features(df, lag_columns, [1, 2, 3, 5])
        
        # Drop rows with NaN (from calculations)
        initial_rows = len(df)
        df = df.dropna()
        print(f"Features added. Rows: {initial_rows} → {len(df)}")
        
        return df


if __name__ == "__main__":
    # Example usage
    fe = FeatureEngineer()
    print("Feature engineering module loaded successfully")
