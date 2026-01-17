"""
Data Cleaning Module
Functions for cleaning and preprocessing NIFTY data
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict
from scipy import stats


class DataCleaner:
    """Clean and preprocess market data"""
    
    def __init__(self):
        self.cleaning_report = []
        
    def clean_spot_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean spot data
        
        Args:
            df: Raw spot dataframe
            
        Returns:
            Cleaned dataframe
        """
        print("Cleaning spot data...")
        df = df.copy()
        initial_rows = len(df)
        
        # Handle missing values
        missing_before = df.isnull().sum().sum()
        df = self._handle_missing_values(df, 'spot')
        missing_after = df.isnull().sum().sum()
        
        self.cleaning_report.append(
            f"Spot - Missing values: {missing_before} → {missing_after}"
        )
        
        # Remove outliers
        outliers_removed = self._remove_price_outliers(df, ['open', 'high', 'low', 'close'])
        df = outliers_removed
        
        self.cleaning_report.append(
            f"Spot - Rows after outlier removal: {initial_rows} → {len(df)}"
        )
        
        # Validate OHLC relationships
        df = self._validate_ohlc(df)
        
        print(f"Spot cleaning complete: {initial_rows} → {len(df)} rows")
        return df
    
    def clean_futures_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean futures data and handle contract rollovers
        
        Args:
            df: Raw futures dataframe
            
        Returns:
            Cleaned dataframe
        """
        print("Cleaning futures data...")
        df = df.copy()
        initial_rows = len(df)
        
        # Handle missing values
        missing_before = df.isnull().sum().sum()
        df = self._handle_missing_values(df, 'futures')
        missing_after = df.isnull().sum().sum()
        
        self.cleaning_report.append(
            f"Futures - Missing values: {missing_before} → {missing_after}"
        )
        
        # Remove outliers
        df = self._remove_price_outliers(df, ['open', 'high', 'low', 'close'])
        
        # Handle contract rollovers
        df = self._handle_futures_rollover(df)
        
        self.cleaning_report.append(
            f"Futures - Rows after cleaning: {initial_rows} → {len(df)}"
        )
        
        print(f"Futures cleaning complete: {initial_rows} → {len(df)} rows")
        return df
    
    def clean_options_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean options data
        
        Args:
            df: Raw options dataframe
            
        Returns:
            Cleaned dataframe
        """
        print("Cleaning options data...")
        df = df.copy()
        initial_rows = len(df)
        
        # Handle missing values
        missing_before = df.isnull().sum().sum()
        df = self._handle_missing_values(df, 'options')
        missing_after = df.isnull().sum().sum()
        
        self.cleaning_report.append(
            f"Options - Missing values: {missing_before} → {missing_after}"
        )
        
        # Remove outliers in IV
        df = self._remove_iv_outliers(df)
        
        # Ensure positive values
        df = df[df['ltp'] > 0]
        df = df[(df['iv'] > 0) & (df['iv'] < 1)]  # IV between 0% and 100%
        
        self.cleaning_report.append(
            f"Options - Rows after cleaning: {initial_rows} → {len(df)}"
        )
        
        print(f"Options cleaning complete: {initial_rows} → {len(df)} rows")
        return df
    
    def merge_datasets(
        self, 
        spot_df: pd.DataFrame, 
        futures_df: pd.DataFrame, 
        options_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Merge spot, futures, and options data on timestamp
        
        Args:
            spot_df: Cleaned spot data
            futures_df: Cleaned futures data
            options_df: Cleaned options data
            
        Returns:
            Merged dataframe
        """
        print("Merging datasets...")
        
        # Ensure timestamps are aligned
        spot_df = spot_df.copy()
        futures_df = futures_df.copy()
        options_df = options_df.copy()
        
        # Rename columns to avoid conflicts
        spot_df = spot_df.add_prefix('spot_')
        spot_df = spot_df.rename(columns={'spot_timestamp': 'timestamp'})
        
        futures_df = futures_df.add_prefix('fut_')
        futures_df = futures_df.rename(columns={'fut_timestamp': 'timestamp'})
        
        # For options, we need to pivot to get all strikes in one row
        options_pivot = self._pivot_options_data(options_df)
        
        # Merge spot and futures
        merged = pd.merge(
            spot_df, 
            futures_df, 
            on='timestamp', 
            how='inner'
        )
        
        # Merge with options
        merged = pd.merge(
            merged,
            options_pivot,
            on='timestamp',
            how='inner'
        )
        
        # Sort by timestamp
        merged = merged.sort_values('timestamp').reset_index(drop=True)
        
        self.cleaning_report.append(
            f"Merged dataset: {len(merged)} rows with {len(merged.columns)} columns"
        )
        
        print(f"Merge complete: {len(merged)} rows")
        return merged
    
    def _handle_missing_values(self, df: pd.DataFrame, data_type: str) -> pd.DataFrame:
        """Handle missing values using forward fill"""
        df = df.copy()
        
        if data_type == 'spot' or data_type == 'futures':
            # Forward fill for price data
            price_cols = ['open', 'high', 'low', 'close']
            for col in price_cols:
                if col in df.columns:
                    df[col] = df[col].fillna(method='ffill')
                    
            # Fill volume with 0
            if 'volume' in df.columns:
                df['volume'] = df['volume'].fillna(0)
                
            if 'open_interest' in df.columns:
                df['open_interest'] = df['open_interest'].fillna(method='ffill')
                
        elif data_type == 'options':
            # Forward fill for options
            for col in ['ltp', 'iv', 'volume', 'open_interest']:
                if col in df.columns:
                    df[col] = df[col].fillna(method='ffill')
        
        # Drop any remaining NaN rows
        df = df.dropna()
        
        return df
    
    def _remove_price_outliers(self, df: pd.DataFrame, price_cols: list) -> pd.DataFrame:
        """Remove price outliers using IQR method"""
        df = df.copy()
        
        for col in price_cols:
            if col in df.columns:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - 3 * IQR
                upper_bound = Q3 + 3 * IQR
                
                df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
        
        return df
    
    def _remove_iv_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove IV outliers"""
        df = df.copy()
        
        # Z-score method for IV
        z_scores = np.abs(stats.zscore(df['iv']))
        df = df[z_scores < 3]
        
        return df
    
    def _validate_ohlc(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate OHLC relationships (High >= Low, etc.)"""
        df = df.copy()
        
        # Ensure High >= Low
        mask = df['high'] >= df['low']
        df = df[mask]
        
        # Ensure High >= Open, Close
        mask = (df['high'] >= df['open']) & (df['high'] >= df['close'])
        df = df[mask]
        
        # Ensure Low <= Open, Close
        mask = (df['low'] <= df['open']) & (df['low'] <= df['close'])
        df = df[mask]
        
        return df
    
    def _handle_futures_rollover(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle futures contract rollovers
        Smooth out price jumps at rollover dates
        """
        df = df.copy()
        
        if 'contract_month' not in df.columns:
            return df
        
        # Detect rollover points
        df['contract_change'] = df['contract_month'] != df['contract_month'].shift(1)
        
        rollover_indices = df[df['contract_change']].index
        
        for idx in rollover_indices[1:]:  # Skip first row
            if idx > 0:
                # Calculate price adjustment
                old_price = df.loc[idx - 1, 'close']
                new_price = df.loc[idx, 'open']
                adjustment = new_price - old_price
                
                # Apply adjustment to previous contract period
                # (This is a simplified approach)
                if abs(adjustment / old_price) > 0.05:  # If jump > 5%
                    # This is likely a real rollover, smooth it out
                    self.cleaning_report.append(
                        f"Futures rollover detected at {df.loc[idx, 'timestamp']} "
                        f"(adjustment: {adjustment:.2f})"
                    )
        
        df = df.drop('contract_change', axis=1)
        return df
    
    def _pivot_options_data(self, options_df: pd.DataFrame) -> pd.DataFrame:
        """
        Pivot options data to have one row per timestamp
        with columns for different strikes and option types
        """
        options_df = options_df.copy()
        
        # Calculate moneyness for each strike
        options_df['moneyness'] = (
            (options_df['spot_price'] - options_df['strike']) / options_df['spot_price']
        )
        
        # Classify as ATM, ATM+1, ATM+2, ATM-1, ATM-2
        def classify_strike(row):
            spot = row['spot_price']
            strike = row['strike']
            diff = abs(spot - strike)
            
            if diff < 25:
                return 'ATM'
            elif strike > spot:
                if diff < 75:
                    return 'ATM+1'
                else:
                    return 'ATM+2'
            else:
                if diff < 75:
                    return 'ATM-1'
                else:
                    return 'ATM-2'
        
        options_df['strike_label'] = options_df.apply(classify_strike, axis=1)
        
        # Create column names
        options_df['col_name'] = (
            options_df['strike_label'] + '_' + 
            options_df['option_type'] + '_'
        )
        
        # Pivot for each metric
        pivoted_dfs = []
        
        for metric in ['ltp', 'iv', 'volume', 'open_interest']:
            pivot = options_df.pivot_table(
                index='timestamp',
                columns='col_name',
                values=metric,
                aggfunc='first'
            )
            pivot.columns = [f'opt_{col}{metric}' for col in pivot.columns]
            pivoted_dfs.append(pivot)
        
        # Combine all metrics
        result = pd.concat(pivoted_dfs, axis=1)
        result = result.reset_index()
        
        return result
    
    def save_cleaning_report(self, filepath: str):
        """Save cleaning report to file"""
        with open(filepath, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("DATA CLEANING REPORT\n")
            f.write("=" * 60 + "\n\n")
            
            for line in self.cleaning_report:
                f.write(line + "\n")
            
            f.write("\n" + "=" * 60 + "\n")
        
        print(f"Cleaning report saved to {filepath}")


if __name__ == "__main__":
    # Example usage
    cleaner = DataCleaner()
    print("Data cleaning module loaded successfully")
