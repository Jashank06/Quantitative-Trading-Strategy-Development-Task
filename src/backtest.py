"""
Backtesting and Performance Metrics Module
Calculate trading performance metrics
"""

import pandas as pd
import numpy as np
from typing import List, Dict
from src.strategy import Trade


class PerformanceMetrics:
    """Calculate trading performance metrics"""
    
    def __init__(self, trades: List[Trade], initial_capital: float = 100000):
        """
        Initialize performance calculator
        
        Args:
            trades: List of Trade objects
            initial_capital: Starting capital
        """
        self.trades = trades
        self.initial_capital = initial_capital
        self.trades_df = None
        
        if trades:
            self.trades_df = pd.DataFrame([t.to_dict() for t in trades])
    
    def calculate_all_metrics(self) -> Dict[str, float]:
        """
        Calculate all performance metrics
        
        Returns:
            Dictionary with all metrics
        """
        if not self.trades or len(self.trades) == 0:
            return self._empty_metrics()
        
        metrics = {
            'total_trades': self.total_trades(),
            'winning_trades': self.winning_trades(),
            'losing_trades': self.losing_trades(),
            'win_rate': self.win_rate(),
            'total_return': self.total_return(),
            'total_return_pct': self.total_return_percent(),
            'avg_win': self.average_win(),
            'avg_loss': self.average_loss(),
            'profit_factor': self.profit_factor(),
            'sharpe_ratio': self.sharpe_ratio(),
            'sortino_ratio': self.sortino_ratio(),
            'max_drawdown': self.max_drawdown(),
            'max_drawdown_pct': self.max_drawdown_percent(),
            'calmar_ratio': self.calmar_ratio(),
            'avg_trade_duration': self.average_trade_duration(),
            'best_trade': self.trades_df['pnl'].max(),
            'worst_trade': self.trades_df['pnl'].min(),
            'avg_trade_pnl': self.trades_df['pnl'].mean(),
        }
        
        return metrics
    
    def total_trades(self) -> int:
        """Total number of trades"""
        return len(self.trades)
    
    def winning_trades(self) -> int:
        """Number of winning trades"""
        return len([t for t in self.trades if t.pnl > 0])
    
    def losing_trades(self) -> int:
        """Number of losing trades"""
        return len([t for t in self.trades if t.pnl < 0])
    
    def win_rate(self) -> float:
        """Win rate percentage"""
        if len(self.trades) == 0:
            return 0.0
        return (self.winning_trades() / len(self.trades)) * 100
    
    def total_return(self) -> float:
        """Total PnL in absolute terms"""
        return sum([t.pnl for t in self.trades])
    
    def total_return_percent(self) -> float:
        """Total return as percentage of initial capital"""
        return (self.total_return() / self.initial_capital) * 100
    
    def average_win(self) -> float:
        """Average winning trade"""
        wins = [t.pnl for t in self.trades if t.pnl > 0]
        return np.mean(wins) if wins else 0.0
    
    def average_loss(self) -> float:
        """Average losing trade"""
        losses = [t.pnl for t in self.trades if t.pnl < 0]
        return np.mean(losses) if losses else 0.0
    
    def profit_factor(self) -> float:
        """Profit factor: Gross profit / Gross loss"""
        gross_profit = sum([t.pnl for t in self.trades if t.pnl > 0])
        gross_loss = abs(sum([t.pnl for t in self.trades if t.pnl < 0]))
        
        return gross_profit / gross_loss if gross_loss > 0 else np.inf
    
    def sharpe_ratio(self, risk_free_rate: float = 0.065) -> float:
        """
        Sharpe Ratio
        
        Args:
            risk_free_rate: Annual risk-free rate
            
        Returns:
            Annualized Sharpe ratio
        """
        if not self.trades_df is not None and len(self.trades_df) == 0:
            return 0.0
        
        returns = self.trades_df['pnl_percent'].values / 100  # Convert to decimal
        
        if len(returns) == 0 or returns.std() == 0:
            return 0.0
        
        # Annualize assuming ~252 trading days
        # Each 5-min candle contributes to returns
        mean_return = returns.mean()
        std_return = returns.std()
        
        # Sharpe ratio
        sharpe = (mean_return - risk_free_rate / 252) / std_return if std_return > 0 else 0
        
        # Annualize
        sharpe_annual = sharpe * np.sqrt(252)
        
        return sharpe_annual
    
    def sortino_ratio(self, risk_free_rate: float = 0.065) -> float:
        """
        Sortino Ratio (uses downside deviation instead of total std dev)
        
        Args:
            risk_free_rate: Annual risk-free rate
            
        Returns:
            Annualized Sortino ratio
        """
        if not self.trades_df is not None and len(self.trades_df) == 0:
            return 0.0
        
        returns = self.trades_df['pnl_percent'].values / 100
        
        if len(returns) == 0:
            return 0.0
        
        mean_return = returns.mean()
        
        # Downside deviation (only negative returns)
        downside_returns = returns[returns < 0]
        downside_std = downside_returns.std() if len(downside_returns) > 0 else 0
        
        if downside_std == 0:
            return 0.0
        
        sortino = (mean_return - risk_free_rate / 252) / downside_std
        sortino_annual = sortino * np.sqrt(252)
        
        return sortino_annual
    
    def max_drawdown(self) -> float:
        """Maximum drawdown in absolute terms"""
        if not self.trades_df is not None and len(self.trades_df) == 0:
            return 0.0
        
        # Calculate cumulative PnL
        cumulative_pnl = self.trades_df['pnl'].cumsum()
        running_max = cumulative_pnl.cummax()
        drawdown = cumulative_pnl - running_max
        
        return drawdown.min()
    
    def max_drawdown_percent(self) -> float:
        """Maximum drawdown as percentage"""
        if not self.trades_df is not None and len(self.trades_df) == 0:
            return 0.0
        
        # Calculate cumulative return
        cumulative_pnl = self.trades_df['pnl'].cumsum()
        capital = self.initial_capital + cumulative_pnl
        running_max = capital.cummax()
        drawdown_pct = ((capital - running_max) / running_max) * 100
        
        return drawdown_pct.min()
    
    def calmar_ratio(self) -> float:
        """
        Calmar Ratio: Annual return / Maximum drawdown
        """
        max_dd = abs(self.max_drawdown_percent())
        
        if max_dd == 0:
            return 0.0
        
        # Annualize return
        total_days = (self.trades_df['exit_time'].max() - 
                     self.trades_df['entry_time'].min()).days
        
        if total_days == 0:
            return 0.0
        
        annual_return = self.total_return_percent() * (365 / total_days)
        
        return annual_return / max_dd if max_dd > 0 else 0.0
    
    def average_trade_duration(self) -> float:
        """Average trade duration in candles"""
        if not self.trades_df is not None and len(self.trades_df) == 0:
            return 0.0
        
        return self.trades_df['duration'].mean()
    
    def get_equity_curve(self) -> pd.DataFrame:
        """
        Get equity curve
        
        Returns:
            DataFrame with timestamp and equity
        """
        if not self.trades_df is not None and len(self.trades_df) == 0:
            return pd.DataFrame()
        
        equity_curve = []
        capital = self.initial_capital
        
        for _, trade in self.trades_df.iterrows():
            capital += trade['pnl']
            equity_curve.append({
                'timestamp': trade['exit_time'],
                'equity': capital,
                'pnl': trade['pnl']
            })
        
        return pd.DataFrame(equity_curve)
    
    def print_summary(self):
        """Print performance summary"""
        metrics = self.calculate_all_metrics()
        
        print("\n" + "="*60)
        print("PERFORMANCE SUMMARY")
        print("="*60)
        print(f"\nTrading Metrics:")
        print(f"  Total Trades: {metrics['total_trades']}")
        print(f"  Winning Trades: {metrics['winning_trades']}")
        print(f"  Losing Trades: {metrics['losing_trades']}")
        print(f"  Win Rate: {metrics['win_rate']:.2f}%")
        print(f"  Avg Trade Duration: {metrics['avg_trade_duration']:.1f} candles")
        
        print(f"\nReturn Metrics:")
        print(f"  Total Return: ₹{metrics['total_return']:.2f}")
        print(f"  Total Return %: {metrics['total_return_pct']:.2f}%")
        print(f"  Average Win: ₹{metrics['avg_win']:.2f}")
        print(f"  Average Loss: ₹{metrics['avg_loss']:.2f}")
        print(f"  Profit Factor: {metrics['profit_factor']:.2f}")
        
        print(f"\nRisk Metrics:")
        print(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
        print(f"  Sortino Ratio: {metrics['sortino_ratio']:.2f}")
        print(f"  Max Drawdown: ₹{metrics['max_drawdown']:.2f}")
        print(f"  Max Drawdown %: {metrics['max_drawdown_pct']:.2f}%")
        print(f"  Calmar Ratio: {metrics['calmar_ratio']:.2f}")
        
        print(f"\nBest/Worst Trades:")
        print(f"  Best Trade: ₹{metrics['best_trade']:.2f}")
        print(f"  Worst Trade: ₹{metrics['worst_trade']:.2f}")
        print("="*60 + "\n")
    
    def _empty_metrics(self) -> Dict[str, float]:
        """Return empty metrics dictionary"""
        return {
            'total_trades': 0,
            'winning_trades': 0,
            'losing_trades': 0,
            'win_rate': 0.0,
            'total_return': 0.0,
            'total_return_pct': 0.0,
            'avg_win': 0.0,
            'avg_loss': 0.0,
            'profit_factor': 0.0,
            'sharpe_ratio': 0.0,
            'sortino_ratio': 0.0,
            'max_drawdown': 0.0,
            'max_drawdown_pct': 0.0,
            'calmar_ratio': 0.0,
            'avg_trade_duration': 0.0,
            'best_trade': 0.0,
            'worst_trade': 0.0,
            'avg_trade_pnl': 0.0
        }


if __name__ == "__main__":
    print("Backtest module loaded successfully")
