import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
torch.manual_seed(42)
np.random.seed(42)
# Set scientific plotting standards
sns.set_theme(style="ticks")
plt.rcParams.update({'font.size': 11, 'axes.labelsize': 12, 'axes.titlesize': 13})
# 1. PYTORCH LSTM FEATURE EXTRACTOR DEFINITION
class LSTMFeatureExtractor(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(LSTMFeatureExtractor, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
    def forward(self, x):
        out, (hn, cn) = self.lstm(x)
        last_hidden = hn[-1] 
        pred = self.fc(last_hidden)
        return pred, last_hidden
class TimeSeriesDataset(Dataset):
    def __init__(self, X_seq, y):
        self.X_seq = torch.tensor(X_seq, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    def __len__(self):
        return len(self.X_seq)
    def __getitem__(self, idx):
        return self.X_seq[idx], self.y[idx]
    
# 2. SEQUENCE BUILDER FUNCTION
def create_sequences(df, target_col, seq_cols, exog_cols, seq_length=7):
    """
    Creates rolling historical 3D sequences for LSTM input
    and aligns them with 2D exogenous features for XGBoost.
    """
    X_seq, X_exog, Y = [], [], []
    scaler_seq = StandardScaler()
    scaled_seq_data = scaler_seq.fit_transform(df[seq_cols])
    for i in range(len(df) - seq_length):
        seq_window = scaled_seq_data[i : i + seq_length]
        exog_vector = df[exog_cols].iloc[i + seq_length].values
        # Target value to predict
        target_val = df[target_col].iloc[i + seq_length]
        X_seq.append(seq_window)
        X_exog.append(exog_vector)
        Y.append(target_val)
    return np.array(X_seq), np.array(X_exog), np.array(Y)

# 3. MASTER HYBRID TRAIN & EVALUATION PIPELINE
def run_lstm_xgboost_pipeline(df, target_col, seq_cols, exog_cols, seq_length=7, hidden_dim=16):
    os.makedirs("./outputs", exist_ok=True)
    print("Preparing time-series sequence matrices...")
    # 1. Create Data Arrays
    X_seq, X_exog, Y = create_sequences(df, target_col, seq_cols, exog_cols, seq_length)
    # 2. Chronological Train-Test Split (80% Train, 20% Test)
    split_idx = int(len(Y) * 0.8)
    X_seq_train, X_seq_test = X_seq[:split_idx], X_seq[split_idx:]
    X_exog_train, X_exog_test = X_exog[:split_idx], X_exog[split_idx:]
    Y_train, Y_test = Y[:split_idx], Y[split_idx:]
    # Scale Exogenous Features
    scaler_exog = StandardScaler()
    X_exog_train_scaled = scaler_exog.fit_transform(X_exog_train)
    X_exog_test_scaled = scaler_exog.transform(X_exog_test)
    # 3. Train PyTorch LSTM for Latent Representation Learning
    print("Training PyTorch LSTM temporal encoder...")
    train_dataset = TimeSeriesDataset(X_seq_train, Y_train)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)
    lstm_model = LSTMFeatureExtractor(input_size=len(seq_cols), hidden_size=hidden_dim)
    optimizer = torch.optim.Adam(lstm_model.parameters(), lr=0.01)
    criterion = nn.MSELoss()
    lstm_model.train()
    for epoch in range(30):  # 30 pre-training epochs
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            preds, _ = lstm_model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()
    # 4. Extract Hidden Representations
    print("Extracting dense temporal vectors (h_t) from LSTM...")
    lstm_model.eval()
    with torch.no_grad():
        _, train_latent = lstm_model(torch.tensor(X_seq_train, dtype=torch.float32))
        _, test_latent = lstm_model(torch.tensor(X_seq_test, dtype=torch.float32))
        
    train_latent = train_latent.numpy()
    test_latent = test_latent.numpy()
    # 5. Concatenate Latent Vectors + Exogenous Features
    # Combined Features = [LSTM_Latent_1 ... LSTM_Latent_N, Exog_1 ... Exog_M]
    X_xgb_train = np.hstack([train_latent, X_exog_train_scaled])
    X_xgb_test = np.hstack([test_latent, X_exog_test_scaled])
    # Name combined feature columns for feature importance plotting
    latent_col_names = [f"LSTM_Latent_{i+1}" for i in range(hidden_dim)]
    combined_feature_names = latent_col_names + exog_cols
    # 6. Train XGBoost Regressor
    print("Training XGBoost Regressor on concatenated feature matrix...")
    xgb_model = xgb.XGBRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=5,
        random_state=42
    )
    xgb_model.fit(X_xgb_train, Y_train)
    # 7. Evaluate Performance
    predictions = xgb_model.predict(X_xgb_test)
    rmse = np.sqrt(mean_squared_error(Y_test, predictions))
    mae = mean_absolute_error(Y_test, predictions)
    r2 = r2_score(Y_test, predictions)
    print("\n=================== MODEL EVALUATION RESULTS ===================")
    print(f"• Root Mean Squared Error (RMSE): {rmse:.3f}")
    print(f"• Mean Absolute Error (MAE): {mae:.3f}")
    print(f"• Coefficient of Determination (R²): {r2:.3f}")
    print("================================================================")
    # 8. Generate Visualizations
    # A) Actual vs Predicted Plot
    plt.figure(figsize=(11, 5))
    plt.plot(Y_test, label='Observed Ground Truth', color='#2c3e50', linewidth=2)
    plt.plot(predictions, label='Hybrid LSTM-XGBoost Forecast', color='#e74c3c', linestyle='--', linewidth=1.8)
    plt.title('Figure 6.1: Hybrid LSTM-XGBoost Predictive Output vs Observed Environmental Target')
    plt.xlabel('Timeline Evaluation Window (Days)')
    plt.ylabel(f'Target Variable ({target_col})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("./outputs/hybrid_lstm_xgboost_forecast.png", dpi=300)
    plt.close()
    # B) XGBoost Feature Importance Plot
    plt.figure(figsize=(10, 6))
    importances = xgb_model.feature_importances_
    indices = np.argsort(importances)[::-1][:12]  # Top 12 features
    plt.barh(range(len(indices)), importances[indices][::-1], color='#3498db', align='center')
    plt.yticks(range(len(indices)), [combined_feature_names[i] for i in indices][::-1])
    plt.title('Figure 6.2: Feature Gain Attribution (LSTM Latent Vectors vs Exogenous Inputs)')
    plt.xlabel('XGBoost Relative Gain / Feature Importance')
    plt.tight_layout()
    plt.savefig("./outputs/hybrid_feature_importance.png", dpi=300)
    plt.close()
    print("✓ Visualizations exported to './outputs/hybrid_lstm_xgboost_forecast.png' and './outputs/hybrid_feature_importance.png'")

# SIMULATED RUN EXAMPLE FOR PIPELINE VERIFICATION
if __name__ == "__main__":
    dates = pd.date_range(start="2020-01-01", periods=1000, freq="D")
    simulated_master_df = pd.DataFrame({
        'Date': dates,
        'pm25': 100 + 30 * np.sin(np.arange(1000)/30) + np.random.normal(0, 15, 1000),
        'meantemp': 25 + 10 * np.cos(np.arange(1000)/50) + np.random.normal(0, 2, 1000),
        'no2': 40 + 10 * np.sin(np.arange(1000)/30) + np.random.normal(0, 5, 1000),
        'fire_frp': np.random.choice([0, 0, 0, 150, 400], size=1000),
        'vehicle_count_k': 500 + np.arange(1000) * 0.1,
        'rain': np.random.choice([0, 0, 0, 0, 12.5], size=1000)
    })
    # Column allocations
    target_variable = 'pm25'
    temporal_sequence_cols = ['pm25', 'meantemp', 'no2']
    exogenous_cols = ['fire_frp', 'vehicle_count_k', 'rain']
    run_lstm_xgboost_pipeline(
        df=simulated_master_df,
        target_col=target_variable,
        seq_cols=temporal_sequence_cols,
        exog_cols=exogenous_cols,
        seq_length=7,
        hidden_dim=8
    ) 