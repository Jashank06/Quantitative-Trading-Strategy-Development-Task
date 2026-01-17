"""
Regime Detection Module
Hidden Markov Model implementation for market regime classification
"""

import pandas as pd
import numpy as np
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict
import warnings
warnings.filterwarnings('ignore')


class RegimeDetector:
    """Detect market regimes using Hidden Markov Model"""
    
    def __init__(self, n_regimes: int = 3, random_state: int = 42):
        """
        Initialize regime detector
        
        Args:
            n_regimes: Number of market regimes (default: 3)
            random_state: Random seed for reproducibility
        """
        self.n_regimes = n_regimes
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        
    def prepare_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, list]:
        """
        Prepare features for HMM
        Using options-based features only:
        - Average IV
        - IV Spread
        - PCR (OI-based)
        - ATM Delta
        - ATM Gamma
        - ATM Vega
        - Futures Basis
        - Spot Returns
        
        Args:
            df: DataFrame with all features
            
        Returns:
            Feature array and feature names
        """
        feature_cols = [
            'avg_iv',
            'iv_spread',
            'pcr_oi',
            'atm_call_delta',
            'futures_basis',
            'spot_returns'
        ]
        
        # Check which features are available
        available_features = [col for col in feature_cols if col in df.columns]
        
        if len(available_features) == 0:
            raise ValueError("No required features found in dataset")
        
        self.feature_names = available_features
        features = df[available_features].values
        
        # Handle any remaining NaN values
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        
        return features, available_features
    
    def train(self, df: pd.DataFrame, train_size: float = 0.7) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Train HMM on training data
        
        Args:
            df: DataFrame with features
            train_size: Fraction of data to use for training
            
        Returns:
            Train and test dataframes with regime labels
        """
        print(f"Training HMM with {self.n_regimes} states...")
        
        # Prepare features
        features, feature_names = self.prepare_features(df)
        
        # Split into train/test
        split_idx = int(len(features) * train_size)
        train_features = features[:split_idx]
        test_features = features[split_idx:]
        
        # Scale features
        train_features_scaled = self.scaler.fit_transform(train_features)
        test_features_scaled = self.scaler.transform(test_features)
        
        # Train HMM
        self.model = hmm.GaussianHMM(
            n_components=self.n_regimes,
            covariance_type="full",
            n_iter=1000,
            random_state=self.random_state
        )
        
        self.model.fit(train_features_scaled)
        
        # Predict regimes for both train and test
        train_regimes = self.model.predict(train_features_scaled)
        test_regimes = self.model.predict(test_features_scaled)
        
        # Combine regimes
        all_regimes = np.concatenate([train_regimes, test_regimes])
        
        # Map regimes to meaningful labels (+1, 0, -1)
        regime_mapping = self._map_regimes_to_labels(df, all_regimes)
        all_regimes_mapped = np.array([regime_mapping[r] for r in all_regimes])
        
        # Add regimes to dataframe
        df = df.copy()
        df['regime'] = all_regimes_mapped
        df['regime_raw'] = all_regimes
        
        # Split back into train/test
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()
        
        print(f"Training complete. Train: {len(train_df)}, Test: {len(test_df)}")
        print(f"Regime distribution: {dict(pd.Series(all_regimes_mapped).value_counts())}")
        
        return train_df, test_df
    
    def _map_regimes_to_labels(self, df: pd.DataFrame, regimes: np.ndarray) -> Dict[int, int]:
        """
        Map raw regime states to meaningful labels (+1, 0, -1)
        Based on average returns in each regime
        
        Args:
            df: DataFrame with returns
            regimes: Raw regime predictions
            
        Returns:
            Mapping dictionary
        """
        # Calculate average return for each regime
        regime_returns = {}
        
        for regime_id in range(self.n_regimes):
            mask = regimes == regime_id
            if 'spot_returns' in df.columns:
                avg_return = df.loc[mask, 'spot_returns'].mean()
            else:
                avg_return = 0
            regime_returns[regime_id] = avg_return
        
        # Sort regimes by average return
        sorted_regimes = sorted(regime_returns.items(), key=lambda x: x[1])
        
        # Map to -1, 0, +1
        if self.n_regimes == 3:
            mapping = {
                sorted_regimes[0][0]: -1,  # Downtrend (lowest returns)
                sorted_regimes[1][0]: 0,   # Sideways (middle returns)
                sorted_regimes[2][0]: 1    # Uptrend (highest returns)
            }
        else:
            # For other numbers of regimes, use a simple linear mapping
            mapping = {}
            for i, (regime_id, _) in enumerate(sorted_regimes):
                if i < self.n_regimes // 3:
                    mapping[regime_id] = -1
                elif i > 2 * self.n_regimes // 3:
                    mapping[regime_id] = 1
                else:
                    mapping[regime_id] = 0
        
        return mapping
    
    def get_transition_matrix(self) -> np.ndarray:
        """
        Get transition probability matrix
        
        Returns:
            Transition matrix
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        return self.model.transmat_
    
    def get_regime_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate statistics for each regime
        
        Args:
            df: DataFrame with regime labels and features
            
        Returns:
            DataFrame with regime statistics
        """
        if 'regime' not in df.columns:
            raise ValueError("Regimes not computed yet")
        
        stats = []
        
        for regime in [-1, 0, 1]:
            regime_data = df[df['regime'] == regime]
            
            if len(regime_data) == 0:
                continue
            
            stat = {
                'regime': regime,
                'regime_name': self._get_regime_name(regime),
                'count': len(regime_data),
                'percentage': len(regime_data) / len(df) * 100,
                'avg_return': regime_data['spot_returns'].mean() if 'spot_returns' in regime_data.columns else 0,
                'std_return': regime_data['spot_returns'].std() if 'spot_returns' in regime_data.columns else 0,
                'avg_iv': regime_data['avg_iv'].mean() if 'avg_iv' in regime_data.columns else 0,
                'avg_pcr': regime_data['pcr_oi'].mean() if 'pcr_oi' in regime_data.columns else 0
            }
            
            stats.append(stat)
        
        return pd.DataFrame(stats)
    
    def calculate_regime_durations(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate duration of each regime occurrence
        
        Args:
            df: DataFrame with regime labels
            
        Returns:
            DataFrame with regime durations
        """
        if 'regime' not in df.columns:
            raise ValueError("Regimes not computed yet")
        
        df = df.copy()
        
        # Find regime changes
        df['regime_change'] = (df['regime'] != df['regime'].shift(1)).astype(int)
        df['regime_group'] = df['regime_change'].cumsum()
        
        # Calculate duration for each regime period
        durations = []
        
        for group_id in df['regime_group'].unique():
            group_data = df[df['regime_group'] == group_id]
            
            durations.append({
                'regime': group_data['regime'].iloc[0],
                'regime_name': self._get_regime_name(group_data['regime'].iloc[0]),
                'duration': len(group_data),
                'start_time': group_data['timestamp'].iloc[0] if 'timestamp' in group_data.columns else None,
                'end_time': group_data['timestamp'].iloc[-1] if 'timestamp' in group_data.columns else None
            })
        
        return pd.DataFrame(durations)
    
    def _get_regime_name(self, regime: int) -> str:
        """Get regime name from label"""
        names = {
            1: 'Uptrend',
            0: 'Sideways',
            -1: 'Downtrend'
        }
        return names.get(regime, 'Unknown')


if __name__ == "__main__":
    # Example usage
    detector = RegimeDetector(n_regimes=3)
    print("Regime detection module loaded successfully")
