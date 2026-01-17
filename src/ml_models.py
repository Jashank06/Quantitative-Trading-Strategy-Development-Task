"""
Machine Learning Models Module
Binary classification for trade profitability prediction
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, List
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import xgboost as xgb

from tensorflow import keras
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from keras.callbacks import EarlyStopping


class TradeProfitabilityPredictor:
    """Predict whether a trade signal will be profitable"""
    
    def __init__(self, model_type: str = 'xgboost'):
        """
        Initialize predictor
        
        Args:
            model_type: 'xgboost' or 'lstm'
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
        
    def prepare_features(
        self, 
        df: pd.DataFrame,
        include_lags: bool = True
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Prepare features for ML model
        
        Args:
            df: DataFrame with all features
            include_lags: Whether to include lag features
            
        Returns:
            Feature array and feature names
        """
        feature_cols = [
            # Technical indicators
            'ema_5', 'ema_15', 'ema_diff',
            'atr',
            
            # Returns
            'spot_returns', 'fut_returns',
            
            # Futures
            'futures_basis',
            
            # IV features
            'avg_iv', 'iv_spread',
            
            # PCR
            'pcr_oi', 'pcr_volume',
            
            # Greeks-based
            'delta_neutral_ratio',
            
            # Regime
            'regime',
            
            # Time features
            'hour', 'minute', 'day_of_week', 'market_session'
        ]
        
        # Add lag features if requested
        if include_lags:
            lag_features = [col for col in df.columns if '_lag' in col]
            feature_cols.extend(lag_features)
        
        # Filter to available columns
        available_features = [col for col in feature_cols if col in df.columns]
        
        if len(available_features) == 0:
            raise ValueError("No features available for ML model")
        
        self.feature_columns = available_features
        features = df[available_features].values
        
        # Handle NaN values
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        
        return features, available_features
    
    def create_target(self, df: pd.DataFrame, trades_df: pd.DataFrame) -> np.ndarray:
        """
        Create binary target: 1 if trade will be profitable, 0 otherwise
        
        Args:
            df: Full DataFrame with signals
            trades_df: DataFrame with trade results
            
        Returns:
            Target array
        """
        target = np.zeros(len(df))
        
        # For each trade, mark the entry point as 1 if profitable, 0 if not
        for _, trade in trades_df.iterrows():
            # Find the entry time in df
            entry_mask = df['timestamp'] == trade['entry_time']
            
            if entry_mask.any():
                idx = df.index[entry_mask][0]
                if trade['pnl'] > 0:
                    target[idx] = 1
                else:
                    target[idx] = 0
        
        return target
    
    def train_xgboost(
        self, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        X_test: np.ndarray = None,
        y_test: np.ndarray = None
    ) -> Dict[str, float]:
        """
        Train XGBoost classifier
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Training metrics
        """
        print("Training XGBoost model...")
        
        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=5)
        
        best_score = 0
        best_params = None
        
        # Hyperparameter tuning (simplified)
        param_grid = [
            {'max_depth': 3, 'learning_rate': 0.1, 'n_estimators': 100},
            {'max_depth': 5, 'learning_rate': 0.05, 'n_estimators': 200},
            {'max_depth': 7, 'learning_rate': 0.01, 'n_estimators': 300},
        ]
        
        for params in param_grid:
            scores = []
            
            for train_idx, val_idx in tscv.split(X_train):
                X_tr, X_val = X_train[train_idx], X_train[val_idx]
                y_tr, y_val = y_train[train_idx], y_train[val_idx]
                
                model = xgb.XGBClassifier(**params, random_state=42)
                model.fit(X_tr, y_tr)
                
                y_pred = model.predict(X_val)
                score = f1_score(y_val, y_pred)
                scores.append(score)
            
            avg_score = np.mean(scores)
            if avg_score > best_score:
                best_score = avg_score
                best_params = params
        
        # Train final model with best params
        self.model = xgb.XGBClassifier(**best_params, random_state=42)
        self.model.fit(X_train, y_train)
        
        # Evaluate
        metrics = {}
        
        # Training metrics
        y_train_pred = self.model.predict(X_train)
        metrics['train_accuracy'] = accuracy_score(y_train, y_train_pred)
        metrics['train_f1'] = f1_score(y_train, y_train_pred)
        
        # Test metrics
        if X_test is not None and y_test is not None:
            y_test_pred = self.model.predict(X_test)
            metrics['test_accuracy'] = accuracy_score(y_test, y_test_pred)
            metrics['test_precision'] = precision_score(y_test, y_test_pred, zero_division=0)
            metrics['test_recall'] = recall_score(y_test, y_test_pred, zero_division=0)
            metrics['test_f1'] = f1_score(y_test, y_test_pred, zero_division=0)
            
            # ROC AUC
            y_test_proba = self.model.predict_proba(X_test)[:, 1]
            metrics['test_roc_auc'] = roc_auc_score(y_test, y_test_proba)
        
        print(f"XGBoost training complete. Test F1: {metrics.get('test_f1', 0):.3f}")
        return metrics
    
    def train_lstm(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray = None,
        y_test: np.ndarray = None,
        sequence_length: int = 10
    ) -> Dict[str, float]:
        """
        Train LSTM classifier
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features
            y_test: Test labels
            sequence_length: Number of timesteps to look back
            
        Returns:
            Training metrics
        """
        print("Training LSTM model...")
        
        # Reshape data for LSTM (samples, timesteps, features)
        X_train_seq = self._create_sequences(X_train, sequence_length)
        y_train_seq = y_train[sequence_length:]
        
        if X_test is not None:
            X_test_seq = self._create_sequences(X_test, sequence_length)
            y_test_seq = y_test[sequence_length:]
        
        # Build LSTM model
        n_features = X_train_seq.shape[2]
        
        self.model = Sequential([
            LSTM(64, input_shape=(sequence_length, n_features), return_sequences=True),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        
        self.model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # Early stopping
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        # Train
        history = self.model.fit(
            X_train_seq, y_train_seq,
            epochs=50,
            batch_size=32,
            validation_split=0.2,
            callbacks=[early_stop],
            verbose=0
        )
        
        # Evaluate
        metrics = {}
        
        # Training metrics
        y_train_pred = (self.model.predict(X_train_seq) > 0.5).astype(int).flatten()
        metrics['train_accuracy'] = accuracy_score(y_train_seq, y_train_pred)
        metrics['train_f1'] = f1_score(y_train_seq, y_train_pred)
        
        # Test metrics
        if X_test is not None and y_test is not None:
            y_test_pred = (self.model.predict(X_test_seq) > 0.5).astype(int).flatten()
            metrics['test_accuracy'] = accuracy_score(y_test_seq, y_test_pred)
            metrics['test_precision'] = precision_score(y_test_seq, y_test_pred, zero_division=0)
            metrics['test_recall'] = recall_score(y_test_seq, y_test_pred, zero_division=0)
            metrics['test_f1'] = f1_score(y_test_seq, y_test_pred, zero_division=0)
            
            # ROC AUC
            y_test_proba = self.model.predict(X_test_seq).flatten()
            metrics['test_roc_auc'] = roc_auc_score(y_test_seq, y_test_proba)
        
        print(f"LSTM training complete. Test F1: {metrics.get('test_f1', 0):.3f}")
        return metrics
    
    def predict(self, X: np.ndarray, confidence_threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions
        
        Args:
            X: Features
            confidence_threshold: Threshold for positive class
            
        Returns:
            Predictions and probabilities
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        if self.model_type == 'xgboost':
            probabilities = self.model.predict_proba(X)[:, 1]
        else:  # LSTM
            probabilities = self.model.predict(X).flatten()
        
        predictions = (probabilities >= confidence_threshold).astype(int)
        
        return predictions, probabilities
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance (XGBoost only)
        
        Returns:
            DataFrame with feature importance
        """
        if self.model_type != 'xgboost':
            raise ValueError("Feature importance only available for XGBoost")
        
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        importance = self.model.feature_importances_
        
        importance_df = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': importance
        })
        
        importance_df = importance_df.sort_values('importance', ascending=False)
        
        return importance_df
    
    def _create_sequences(self, data: np.ndarray, seq_length: int) -> np.ndarray:
        """Create sequences for LSTM"""
        sequences = []
        
        for i in range(seq_length, len(data)):
            sequences.append(data[i-seq_length:i])
        
        return np.array(sequences)
    
    def save_model(self, filepath: str):
        """Save model to file"""
        if self.model_type == 'xgboost':
            self.model.save_model(filepath)
        else:
            self.model.save(filepath)
        
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load model from file"""
        if self.model_type == 'xgboost':
            self.model = xgb.XGBClassifier()
            self.model.load_model(filepath)
        else:
            self.model = keras.models.load_model(filepath)
        
        print(f"Model loaded from {filepath}")


if __name__ == "__main__":
    print("ML models module loaded successfully")
