import pandas as pd
import numpy as np

def clean_and_feature_engineer(file_path):
    df = pd.read_excel(file_path)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values(['State', 'Date'])
    
    # Target column must be 'Total'
    # 1. Missing Value Handling
    df['Total'] = df.groupby('State')['Total'].ffill().fillna(0)

    # 2. Mandatory Lags (t-1, t-7, t-30)
    df['lag_1'] = df.groupby('State')['Total'].shift(1)
    df['lag_7'] = df.groupby('State')['Total'].shift(7)
    df['lag_30'] = df.groupby('State')['Total'].shift(30)
    
    # 3. Rolling Mean & Std (7-day window)
    df['rolling_mean_7'] = df.groupby('State')['Total'].transform(lambda x: x.rolling(7).mean())
    df['rolling_std_7'] = df.groupby('State')['Total'].transform(lambda x: x.rolling(7).std())
    
    # 4. Seasonality & Holiday Flag
    df['day_of_week'] = df['Date'].dt.dayofweek
    df['month'] = df['Date'].dt.month
    df['is_holiday'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0) # Weekend as proxy
    
    df = df.dropna()
    return df