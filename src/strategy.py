"""
Trading Strategy Module
5/15 EMA Crossover Strategy with Regime Filtering
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass
from datetime import datetime


@dataclass
class Trade:
    """Representation of a single trade"""
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    direction: str  # 'LONG' or 'SHORT'
    regime: int
    pnl: float
    pnl_percent: float
    duration: int  # in candles
    
    def to_dict(self) -> dict:
        """Convert trade to dictionary"""
        return {
            'entry_time': self.entry_time,
            'exit_time': self.exit_time,
            'entry_price': self.entry_price,
            'exit_price': self.exit_price,
            'direction': self.direction,
            'regime': self.regime,
            'pnl': self.pnl,
            'pnl_percent': self.pnl_percent,
            'duration': self.duration
        }


class EMAStrategy:
    """5/15 EMA Crossover Strategy with Regime Filter"""
    
    def __init__(self, use_regime_filter: bool = True):
        """
        Initialize strategy
        
        Args:
            use_regime_filter: Whether to use regime filtering
        """
        self.use_regime_filter = use_regime_filter
        self.trades = []
        
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate trading signals based on EMA crossovers and regime
        
        Args:
            df: DataFrame with EMA and regime features
            
        Returns:
            DataFrame with signals added
        """
        df = df.copy()
        
        # Initialize signal column
        df['signal'] = 0
        df['position'] = 0
        
        # Detect EMA crossovers
        df['ema_5_prev'] = df['ema_5'].shift(1)
        df['ema_15_prev'] = df['ema_15'].shift(1)
        
        # Bullish crossover: EMA5 crosses above EMA15
        bullish_cross = (
            (df['ema_5'] > df['ema_15']) & 
            (df['ema_5_prev'] <= df['ema_15_prev'])
        )
        
        # Bearish crossover: EMA5 crosses below EMA15
        bearish_cross = (
            (df['ema_5'] < df['ema_15']) & 
            (df['ema_5_prev'] >= df['ema_15_prev'])
        )
        
        if self.use_regime_filter:
            # LONG Entry: Bullish crossover AND regime = +1
            long_entry = bullish_cross & (df['regime'] == 1)
            
            # SHORT Entry: Bearish crossover AND regime = -1
            short_entry = bearish_cross & (df['regime'] == -1)
        else:
            # No regime filter
            long_entry = bullish_cross
            short_entry = bearish_cross
        
        # Set signals
        df.loc[long_entry, 'signal'] = 1  # Long entry
        df.loc[short_entry, 'signal'] = -1  # Short entry
        df.loc[bullish_cross, 'exit_short'] = 1  # Exit short
        df.loc[bearish_cross, 'exit_long'] = 1  # Exit long
        
        return df
    
    def backtest(self, df: pd.DataFrame, price_col: str = 'spot_close') -> Tuple[pd.DataFrame, List[Trade]]:
        """
        Backtest the strategy
        
        Args:
            df: DataFrame with signals
            price_col: Column name for price
            
        Returns:
            DataFrame with positions and trades list
        """
        df = self.generate_signals(df)
        df = df.copy()
        
        self.trades = []
        position = None  # Current position: None, 'LONG', or 'SHORT'
        entry_price = 0
        entry_time = None
        entry_idx = 0
        entry_regime = 0
        
        for i in range(len(df)):
            row = df.iloc[i]
            
            # Check for exit signals first
            if position == 'LONG' and row.get('exit_long', 0) == 1:
                # Exit long at next candle open
                if i + 1 < len(df):
                    exit_price = df.iloc[i + 1][price_col]
                    exit_time = df.iloc[i + 1]['timestamp']
                    
                    pnl = exit_price - entry_price
                    pnl_percent = (pnl / entry_price) * 100
                    duration = i + 1 - entry_idx
                    
                    trade = Trade(
                        entry_time=entry_time,
                        exit_time=exit_time,
                        entry_price=entry_price,
                        exit_price=exit_price,
                        direction='LONG',
                        regime=entry_regime,
                        pnl=pnl,
                        pnl_percent=pnl_percent,
                        duration=duration
                    )
                    self.trades.append(trade)
                    position = None
            
            elif position == 'SHORT' and row.get('exit_short', 0) == 1:
                # Exit short at next candle open
                if i + 1 < len(df):
                    exit_price = df.iloc[i + 1][price_col]
                    exit_time = df.iloc[i + 1]['timestamp']
                    
                    pnl = entry_price - exit_price
                    pnl_percent = (pnl / entry_price) * 100
                    duration = i + 1 - entry_idx
                    
                    trade = Trade(
                        entry_time=entry_time,
                        exit_time=exit_time,
                        entry_price=entry_price,
                        exit_price=exit_price,
                        direction='SHORT',
                        regime=entry_regime,
                        pnl=pnl,
                        pnl_percent=pnl_percent,
                        duration=duration
                    )
                    self.trades.append(trade)
                    position = None
            
            # Check for entry signals (only if no position)
            if position is None:
                if row['signal'] == 1:  # Long entry
                    # Enter at next candle open
                    if i + 1 < len(df):
                        position = 'LONG'
                        entry_price = df.iloc[i + 1][price_col]
                        entry_time = df.iloc[i + 1]['timestamp']
                        entry_idx = i + 1
                        entry_regime = row['regime']
                
                elif row['signal'] == -1:  # Short entry
                    # Enter at next candle open
                    if i + 1 < len(df):
                        position = 'SHORT'
                        entry_price = df.iloc[i + 1][price_col]
                        entry_time = df.iloc[i + 1]['timestamp']
                        entry_idx = i + 1
                        entry_regime = row['regime']
            
            # Mark position in dataframe
            if position == 'LONG':
                df.loc[df.index[i], 'position'] = 1
            elif position == 'SHORT':
                df.loc[df.index[i], 'position'] = -1
        
        print(f"Backtest complete. Total trades: {len(self.trades)}")
        return df, self.trades
    
    def get_trades_df(self) -> pd.DataFrame:
        """
        Get trades as DataFrame
        
        Returns:
            DataFrame with all trades
        """
        if not self.trades:
            return pd.DataFrame()
        
        return pd.DataFrame([trade.to_dict() for trade in self.trades])


if __name__ == "__main__":
    # Example usage
    strategy = EMAStrategy(use_regime_filter=True)
    print("Trading strategy module loaded successfully")
