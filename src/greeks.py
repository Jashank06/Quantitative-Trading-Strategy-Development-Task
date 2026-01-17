"""
Options Greeks Calculation Module
Black-Scholes model implementation for calculating option Greeks
"""

import numpy as np
from scipy.stats import norm
from typing import Dict
import warnings
warnings.filterwarnings('ignore')


class BlackScholesGreeks:
    """Calculate options Greeks using Black-Scholes model"""
    
    def __init__(self, risk_free_rate: float = 0.065):
        """
        Initialize Greeks calculator
        
        Args:
            risk_free_rate: Risk-free interest rate (default: 6.5% for India)
        """
        self.r = risk_free_rate
        
    def calculate_all_greeks(
        self,
        spot: float,
        strike: float,
        time_to_expiry: float,
        volatility: float,
        option_type: str = 'CE'
    ) -> Dict[str, float]:
        """
        Calculate all Greeks for an option
        
        Args:
            spot: Current spot price
            strike: Strike price
            time_to_expiry: Time to expiry in years
            volatility: Implied volatility (annualized)
            option_type: 'CE' for Call, 'PE' for Put
            
        Returns:
            Dictionary with all Greeks
        """
        # Ensure time to expiry is not zero
        time_to_expiry = max(time_to_expiry, 1/365)  # Minimum 1 day
        
        # Calculate d1 and d2
        d1 = self._calculate_d1(spot, strike, time_to_expiry, volatility)
        d2 = self._calculate_d2(d1, volatility, time_to_expiry)
        
        # Calculate Greeks
        greeks = {
            'delta': self.delta(spot, strike, time_to_expiry, volatility, option_type),
            'gamma': self.gamma(spot, strike, time_to_expiry, volatility),
            'theta': self.theta(spot, strike, time_to_expiry, volatility, option_type),
            'vega': self.vega(spot, strike, time_to_expiry, volatility),
            'rho': self.rho(spot, strike, time_to_expiry, volatility, option_type)
        }
        
        return greeks
    
    def delta(
        self,
        spot: float,
        strike: float,
        time_to_expiry: float,
        volatility: float,
        option_type: str = 'CE'
    ) -> float:
        """
        Calculate Delta
        Delta measures the rate of change of option price with respect to spot price
        
        Returns:
            Delta value (between -1 and 1)
        """
        time_to_expiry = max(time_to_expiry, 1/365)
        d1 = self._calculate_d1(spot, strike, time_to_expiry, volatility)
        
        if option_type == 'CE':
            return norm.cdf(d1)
        else:  # PE
            return norm.cdf(d1) - 1
    
    def gamma(
        self,
        spot: float,
        strike: float,
        time_to_expiry: float,
        volatility: float
    ) -> float:
        """
        Calculate Gamma
        Gamma measures the rate of change of delta with respect to spot price
        
        Returns:
            Gamma value
        """
        time_to_expiry = max(time_to_expiry, 1/365)
        d1 = self._calculate_d1(spot, strike, time_to_expiry, volatility)
        
        gamma = norm.pdf(d1) / (spot * volatility * np.sqrt(time_to_expiry))
        return gamma
    
    def theta(
        self,
        spot: float,
        strike: float,
        time_to_expiry: float,
        volatility: float,
        option_type: str = 'CE'
    ) -> float:
        """
        Calculate Theta
        Theta measures the rate of change of option price with respect to time
        
        Returns:
            Theta value (per day)
        """
        time_to_expiry = max(time_to_expiry, 1/365)
        d1 = self._calculate_d1(spot, strike, time_to_expiry, volatility)
        d2 = self._calculate_d2(d1, volatility, time_to_expiry)
        
        first_term = -(spot * norm.pdf(d1) * volatility) / (2 * np.sqrt(time_to_expiry))
        
        if option_type == 'CE':
            second_term = -self.r * strike * np.exp(-self.r * time_to_expiry) * norm.cdf(d2)
            theta = (first_term + second_term) / 365  # Convert to per day
        else:  # PE
            second_term = self.r * strike * np.exp(-self.r * time_to_expiry) * norm.cdf(-d2)
            theta = (first_term + second_term) / 365  # Convert to per day
        
        return theta
    
    def vega(
        self,
        spot: float,
        strike: float,
        time_to_expiry: float,
        volatility: float
    ) -> float:
        """
        Calculate Vega
        Vega measures the rate of change of option price with respect to volatility
        
        Returns:
            Vega value (for 1% change in IV)
        """
        time_to_expiry = max(time_to_expiry, 1/365)
        d1 = self._calculate_d1(spot, strike, time_to_expiry, volatility)
        
        vega = spot * norm.pdf(d1) * np.sqrt(time_to_expiry) / 100  # Per 1% change
        return vega
    
    def rho(
        self,
        spot: float,
        strike: float,
        time_to_expiry: float,
        volatility: float,
        option_type: str = 'CE'
    ) -> float:
        """
        Calculate Rho
        Rho measures the rate of change of option price with respect to interest rate
        
        Returns:
            Rho value (for 1% change in interest rate)
        """
        time_to_expiry = max(time_to_expiry, 1/365)
        d1 = self._calculate_d1(spot, strike, time_to_expiry, volatility)
        d2 = self._calculate_d2(d1, volatility, time_to_expiry)
        
        if option_type == 'CE':
            rho = strike * time_to_expiry * np.exp(-self.r * time_to_expiry) * norm.cdf(d2) / 100
        else:  # PE
            rho = -strike * time_to_expiry * np.exp(-self.r * time_to_expiry) * norm.cdf(-d2) / 100
        
        return rho
    
    def _calculate_d1(
        self,
        spot: float,
        strike: float,
        time_to_expiry: float,
        volatility: float
    ) -> float:
        """Calculate d1 parameter for Black-Scholes"""
        numerator = np.log(spot / strike) + (self.r + 0.5 * volatility**2) * time_to_expiry
        denominator = volatility * np.sqrt(time_to_expiry)
        return numerator / denominator
    
    def _calculate_d2(
        self,
        d1: float,
        volatility: float,
        time_to_expiry: float
    ) -> float:
        """Calculate d2 parameter for Black-Scholes"""
        return d1 - volatility * np.sqrt(time_to_expiry)


def calculate_time_to_expiry(current_date, expiry_date) -> float:
    """
    Calculate time to expiry in years
    
    Args:
        current_date: Current date (pandas Timestamp)
        expiry_date: Expiry date (pandas Timestamp)
        
    Returns:
        Time to expiry in years
    """
    days_to_expiry = (expiry_date - current_date).days
    return max(days_to_expiry / 365.0, 1/365)  # Minimum 1 day


def get_monthly_expiry(year: int, month: int):
    """
    Get last Thursday of the month (NIFTY expiry)
    
    Args:
        year: Year
        month: Month
        
    Returns:
        Expiry date
    """
    import pandas as pd
    
    # Get last day of month
    if month == 12:
        next_month = pd.Timestamp(year + 1, 1, 1)
    else:
        next_month = pd.Timestamp(year, month + 1, 1)
    
    last_day = next_month - pd.DateOffset(days=1)
    
    # Find last Thursday
    # Thursday is weekday 3
    days_back = (last_day.weekday() - 3) % 7
    last_thursday = last_day - pd.DateOffset(days=days_back)
    
    return last_thursday


if __name__ == "__main__":
    # Example usage
    bs = BlackScholesGreeks(risk_free_rate=0.065)
    
    # Example ATM option
    spot = 19500
    strike = 19500
    time_to_expiry = 10 / 365  # 10 days
    iv = 0.15  # 15% IV
    
    print("Example Greeks calculation:")
    print(f"Spot: {spot}, Strike: {strike}")
    print(f"Time to expiry: {time_to_expiry*365:.0f} days")
    print(f"IV: {iv*100:.1f}%")
    print("\nCall Option Greeks:")
    
    greeks_call = bs.calculate_all_greeks(spot, strike, time_to_expiry, iv, 'CE')
    for greek, value in greeks_call.items():
        print(f"  {greek.capitalize()}: {value:.6f}")
    
    print("\nPut Option Greeks:")
    greeks_put = bs.calculate_all_greeks(spot, strike, time_to_expiry, iv, 'PE')
    for greek, value in greeks_put.items():
        print(f"  {greek.capitalize()}: {value:.6f}")
