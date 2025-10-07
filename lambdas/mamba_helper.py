import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import holidays
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from mamba_ssm import Mamba


# ============================================================================
# SECTION 1: DATA PREPROCESSING
# ============================================================================

class LoadForecastingPreprocessor:
    """
    Preprocessing pipeline for household load forecasting.
    Handles half-hourly smart meter data and hourly weather data.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.uk_holidays = holidays.UK()

    def load_smart_meter_data(self, filepath, num_households=50):
        """Load and aggregate smart meter data from London dataset."""
        print(f"Loading smart meter data for {num_households} households...")
        df = pd.read_csv(filepath, low_memory=False)

        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['tstp'], format='%Y-%m-%d %H:%M:%S.%f')

        # Clean energy column
        df['energy(kWh/hh)'] = df['energy(kWh/hh)'].replace('Null', np.nan)
        df['energy(kWh/hh)'] = pd.to_numeric(df['energy(kWh/hh)'], errors='coerce')
        df = df.dropna(subset=['energy(kWh/hh)'])

        # Sample random households
        all_households = df['LCLid'].unique()
        selected_households = np.random.choice(all_households,
                                              size=min(num_households, len(all_households)),
                                              replace=False)

        df_filtered = df[df['LCLid'].isin(selected_households)].copy()

        # Aggregate energy consumption
        df_agg = df_filtered.groupby('timestamp')['energy(kWh/hh)'].sum().reset_index()
        df_agg.columns = ['timestamp', 'load_kw']

        # Convert from kWh per half-hour to kW
        df_agg['load_kw'] = df_agg['load_kw'] * 2

        # Resample to hourly
        df_agg = df_agg.set_index('timestamp')
        df_agg = df_agg.resample('H').mean().reset_index()

        print(f"Loaded data shape: {df_agg.shape}")
        print(f"Date range: {df_agg['timestamp'].min()} to {df_agg['timestamp'].max()}")

        return df_agg

    def load_weather_data(self, filepath):
        """Load weather data from the dataset."""
        print("Loading weather data...")
        df_weather = pd.read_csv(filepath, low_memory=False)

        # Convert timestamp to datetime
        if 'time' in df_weather.columns:
            df_weather['timestamp'] = pd.to_datetime(df_weather['time'])
        elif 'timestamp' in df_weather.columns:
            df_weather['timestamp'] = pd.to_datetime(df_weather['timestamp'])
        else:
            df_weather['timestamp'] = pd.to_datetime(df_weather.iloc[:, 0])

        # Select relevant weather features
        weather_cols = ['timestamp', 'temperature', 'dewPoint',
                       'windBearing', 'windSpeed', 'pressure', 'humidity']

        available_cols = [col for col in weather_cols if col in df_weather.columns]
        df_weather = df_weather[available_cols].copy()

        # Convert to numeric
        numeric_cols = [col for col in available_cols if col != 'timestamp']
        for col in numeric_cols:
            if col in df_weather.columns:
                df_weather[col] = pd.to_numeric(df_weather[col], errors='coerce')

        df_weather = df_weather.dropna(subset=numeric_cols, how='all')

        print(f"Weather data shape: {df_weather.shape}")

        return df_weather

    def create_datetime_features(self, df):
        """Create datetime features with cyclic encoding."""
        df = df.copy()

        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['day_of_year'] = df['timestamp'].dt.dayofyear
        df['date'] = df['timestamp'].dt.date

        # Map holidays to Sunday
        df['is_holiday'] = df['date'].apply(lambda x: x in self.uk_holidays)
        df.loc[df['is_holiday'], 'day_of_week'] = 6

        # One-hot encode day of week
        for i in range(7):
            df[f'dow_{i}'] = (df['day_of_week'] == i).astype(int)

        # Cyclically encode hour and day of year
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['doy_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
        df['doy_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)

        return df

    def create_lagged_features(self, df, lag_days=[7, 14, 21]):
        """Create lagged load profiles."""
        df = df.copy()

        for lag in lag_days:
            lag_hours = lag * 24
            df[f'load_lag_{lag}d'] = df['load_kw'].shift(lag_hours)

        return df

    def add_weather_history(self, df, weather_cols, history_hours=24):
        """Add weather features from the last 24 hours."""
        df = df.copy()

        for col in weather_cols:
            if col in df.columns and col != 'timestamp':
                df[f'{col}_current'] = df[col]
                df[f'{col}_24h_mean'] = df[col].rolling(window=history_hours, min_periods=1).mean()

        return df

    def prepare_dataset(self, load_data, weather_data):
        """Merge and prepare the complete dataset."""
        print("\nPreparing dataset...")

        # Merge load and weather data
        df = pd.merge(load_data, weather_data, on='timestamp', how='left')

        # Forward fill missing weather data
        weather_cols = [col for col in df.columns if col not in ['timestamp', 'load_kw']]
        df[weather_cols] = df[weather_cols].fillna(method='ffill')

        # Create features
        df = self.create_datetime_features(df)
        df = self.create_lagged_features(df)

        base_weather_cols = ['temperature', 'dewPoint', 'windBearing',
                            'windSpeed', 'pressure', 'humidity']
        available_weather = [col for col in base_weather_cols if col in df.columns]
        df = self.add_weather_history(df, available_weather)

        # Drop rows with NaN values
        initial_len = len(df)
        df = df.dropna()
        print(f"Dropped {initial_len - len(df)} rows due to lagged features")

        return df

    def create_sequences(self, df, forecast_horizon=24):
        """Create input sequences for the model."""
        datetime_features = ['dow_0', 'dow_1', 'dow_2', 'dow_3', 'dow_4', 'dow_5', 'dow_6',
                           'hour_sin', 'hour_cos', 'doy_sin', 'doy_cos']
        lagged_features = ['load_lag_7d', 'load_lag_14d', 'load_lag_21d']
        weather_features = [col for col in df.columns if any(w in col for w in
                           ['temperature', 'dewPoint', 'windBearing', 'windSpeed',
                            'pressure', 'humidity']) and col != 'timestamp']

        all_features = datetime_features + lagged_features + weather_features
        available_features = [f for f in all_features if f in df.columns]

        print(f"\nFeature summary:")
        print(f"Total features: {len(available_features)}")

        X = df[available_features].values
        y = df['load_kw'].values

        X_sequences = []
        y_sequences = []

        for i in range(len(X) - forecast_horizon):
            X_sequences.append(X[i])
            y_sequences.append(y[i+1:i+1+forecast_horizon])

        X_sequences = np.array(X_sequences)
        y_sequences = np.array(y_sequences)
        X_sequences = X_sequences.reshape(X_sequences.shape[0], 1, X_sequences.shape[1])

        print(f"\nSequence shapes:")
        print(f"X shape: {X_sequences.shape}")
        print(f"y shape: {y_sequences.shape}")

        return X_sequences, y_sequences, available_features

    def train_test_split(self, df, test_quarter='Q4', test_year=2013, train_months=12):
        """Split data into train and test sets."""
        df = df.copy()
        df['date'] = pd.to_datetime(df['timestamp']).dt.date

        quarter_months = {
            'Q1': [1, 2, 3],
            'Q2': [4, 5, 6],
            'Q3': [7, 8, 9],
            'Q4': [10, 11, 12]
        }

        test_months = quarter_months[test_quarter]
        test_start = datetime(test_year, test_months[0], 1).date()
        test_end = datetime(test_year, test_months[-1], 1).date()
        test_end = (pd.Timestamp(test_end) + pd.offsets.MonthEnd(0)).date()

        train_start = (pd.Timestamp(test_start) - pd.DateOffset(months=train_months)).date()

        print(f"\nTrain period: {train_start} to {test_start}")
        print(f"Test period: {test_start} to {test_end}")

        train_mask = (df['date'] >= train_start) & (df['date'] < test_start)
        test_mask = (df['date'] >= test_start) & (df['date'] <= test_end)

        df_train = df[train_mask].copy()
        df_test = df[test_mask].copy()

        print(f"Train samples: {len(df_train)}")
        print(f"Test samples: {len(df_test)}")

        return df_train, df_test


# ============================================================================
# SECTION 2: MAMBA MODEL ARCHITECTURE
# ============================================================================

class LoadForecastDataset(Dataset):
    """PyTorch Dataset for load forecasting"""

    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class MambaLoadForecastModel(nn.Module):
    """Mamba-based model for load forecasting."""

    def __init__(self, input_dim, d_model=128, n_layers=4, forecast_horizon=24):
        super(MambaLoadForecastModel, self).__init__()

        self.input_dim = input_dim
        self.d_model = d_model
        self.forecast_horizon = forecast_horizon

        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model)

        # Mamba layers
        self.mamba_layers = nn.ModuleList([
            Mamba(
                d_model=d_model,
                d_state=16,
                d_conv=4,
                expand=2
            )
            for _ in range(n_layers)
        ])

        # Layer normalization
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(d_model)
            for _ in range(n_layers)
        ])

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(d_model * 2, forecast_horizon)
        )

    def forward(self, x):
        x = self.input_proj(x)

        for mamba, norm in zip(self.mamba_layers, self.layer_norms):
            residual = x
            x = mamba(x) + residual
            x = norm(x)

        x = x[:, -1, :]
        output = self.output_proj(x)

        return output


class MambaTrainer:
    """Training pipeline for Mamba load forecasting model"""

    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.train_losses = []
        self.val_losses = []

    def train(self, train_loader, val_loader, epochs=50, lr=0.001, patience=10):
        """Train the model with early stopping."""
        criterion = nn.MSELoss()
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )

        best_val_loss = float('inf')
        patience_counter = 0

        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0
            train_batches = 0

            pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
            for X_batch, y_batch in pbar:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                optimizer.zero_grad()
                y_pred = self.model(X_batch)
                loss = criterion(y_pred, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()

                train_loss += loss.item()
                train_batches += 1
                pbar.set_postfix({'train_loss': train_loss / train_batches})

            avg_train_loss = train_loss / train_batches
            self.train_losses.append(avg_train_loss)

            # Validation phase
            val_loss = self.evaluate(val_loader, criterion)
            self.val_losses.append(val_loss)

            print(f'Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f}, Val Loss = {val_loss:.4f}')

            scheduler.step(val_loss)

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), 'best_mamba_model.pth')
                print(f'Best model saved with validation loss: {val_loss:.4f}')
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f'Early stopping triggered after {epoch+1} epochs')
                    break

        self.model.load_state_dict(torch.load('best_mamba_model.pth'))
        print(f'\nTraining complete! Best validation loss: {best_val_loss:.4f}')

    def evaluate(self, data_loader, criterion):
        """Evaluate model on validation/test set"""
        self.model.eval()
        total_loss = 0
        num_batches = 0

        with torch.no_grad():
            for X_batch, y_batch in data_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                y_pred = self.model(X_batch)
                loss = criterion(y_pred, y_batch)
                total_loss += loss.item()
                num_batches += 1

        return total_loss / num_batches

    def predict(self, data_loader):
        """Generate predictions"""
        self.model.eval()
        predictions = []
        actuals = []

        with torch.no_grad():
            for X_batch, y_batch in data_loader:
                X_batch = X_batch.to(self.device)
                y_pred = self.model(X_batch)
                predictions.append(y_pred.cpu().numpy())
                actuals.append(y_batch.numpy())

        return np.vstack(predictions), np.vstack(actuals)

    def plot_training_history(self):
        """Plot training and validation loss"""
        plt.figure(figsize=(10, 6))
        plt.plot(self.train_losses, label='Training Loss')
        plt.plot(self.val_losses, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('MSE Loss')
        plt.title('Training History')
        plt.legend()
        plt.grid(True)
        plt.show()

    def plot_predictions(self, predictions, actuals, num_samples=5):
        """Plot sample predictions vs actuals"""
        fig, axes = plt.subplots(num_samples, 1, figsize=(15, 3*num_samples))

        for i in range(num_samples):
            idx = np.random.randint(0, len(predictions))
            axes[i].plot(actuals[idx], label='Actual', marker='o')
            axes[i].plot(predictions[idx], label='Predicted', marker='x')
            axes[i].set_title(f'Sample {idx+1}: 24-hour Forecast')
            axes[i].set_xlabel('Hour')
            axes[i].set_ylabel('Load (kW)')
            axes[i].legend()
            axes[i].grid(True)

        plt.tight_layout()
        plt.show()


def calculate_metrics(predictions, actuals):
    """Calculate forecasting metrics"""
    mse = np.mean((predictions - actuals) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(predictions - actuals))
    mape = np.mean(np.abs((actuals - predictions) / actuals)) * 100

    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape
    }

def load_model_for_inference(filepath='mamba_model_deployment.pth', device='cpu'):
    """
    Load a lightweight deployment model (faster loading).

    Args:
        filepath: Path to the saved model
        device: Device to load the model on

    Returns:
        model: Loaded model ready for inference
        features: List of expected feature names
    """
    checkpoint = torch.load(filepath, map_location=device)

    model = MambaLoadForecastModel(
        input_dim=checkpoint['input_dim'],
        d_model=checkpoint['d_model'],
        n_layers=checkpoint['n_layers'],
        forecast_horizon=checkpoint['forecast_horizon']
    )

    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    print(f"✓ Model loaded for inference")

    return model, checkpoint['features']

def predict_with_loaded_model(model, X_new, device='cpu'):
    """
    Make predictions with a loaded model.

    Args:
        model: Loaded Mamba model
        X_new: New input data (numpy array or torch tensor)
        device: Device for inference

    Returns:
        predictions: Numpy array of predictions
    """
    model.eval()

    # Convert to tensor if needed
    if isinstance(X_new, np.ndarray):
        X_new = torch.FloatTensor(X_new)

    # Ensure correct shape (batch, seq_len, features)
    if len(X_new.shape) == 2:
        X_new = X_new.unsqueeze(1)  # Add sequence dimension

    X_new = X_new.to(device)

    with torch.no_grad():
        predictions = model(X_new)

    return predictions.cpu().numpy()
