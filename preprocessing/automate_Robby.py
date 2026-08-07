import os
import logging
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("VFM_Preprocessing")

def run_preprocessing(input_path: str, output_path: str, scaler_path: str = None):
    """
    Automated preprocessing pipeline for VFM (Virtual Flow Metering) welltest dataset.
    Performs data cleaning, duplicate removal, missing value handling,
    physical feature engineering (P/T ratio and polynomial features),
    feature scaling, and persists the fitted StandardScaler.
    """
    logger.info(f"Loading raw VFM dataset from: {input_path}")
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found at: {input_path}")

    df = pd.read_csv(input_path)
    logger.info(f"Raw dataset shape: {df.shape}")

    # 1. Clean column names (strip whitespace)
    df.columns = [c.strip() for c in df.columns]

    # 2. Drop duplicates
    initial_rows = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    logger.info(f"Removed {initial_rows - len(df)} duplicate rows. Shape: {df.shape}")

    # 3. Handle missing values if any
    if df.isnull().sum().sum() > 0:
        logger.info("Handling missing values...")
        num_cols = df.select_dtypes(include=[np.number]).columns
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # 4. Feature Engineering
    # Temperature in Kelvin: T_K = Temperature (degC) + 273.15
    # Pressure/Temperature ratio: P_T_ratio
    df['P_T_ratio'] = df['Pressure (bar)'] / (df['Temperature (degC)'] + 273.15)
    df['Pressure_sq'] = df['Pressure (bar)'] ** 2
    df['Temp_sq'] = df['Temperature (degC)'] ** 2

    # Target variable: Qo (m3/day) - Oil flow rate
    # Ensure target is non-negative
    df['Qo (m3/day)'] = df['Qo (m3/day)'].clip(lower=0)

    # 5. Feature Scaling on numerical predictor features
    feature_cols = ['Pressure (bar)', 'Temperature (degC)', 'P_T_ratio', 'Pressure_sq', 'Temp_sq']
    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    logger.info(f"Applied StandardScaler to numerical features: {feature_cols}")

    # 6. Save scaler artifact
    if scaler_path is None:
        scaler_path = os.path.join(os.path.dirname(output_path), "scaler.joblib")
    
    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    joblib.dump(scaler, scaler_path)
    logger.info(f"Saved fitted StandardScaler artifact to: {scaler_path}")

    # Select final columns for processed dataset
    output_cols = feature_cols + ['Qo (m3/day)']
    df_processed = df[output_cols]

    # 7. Save processed dataset
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_processed.to_csv(output_path, index=False)
    logger.info(f"Preprocessed VFM dataset saved to: {output_path} with shape {df_processed.shape}")
    return df_processed, scaler

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_csv = os.path.join(base_dir, "dataset_raw", "welltest.csv")
    output_csv = os.path.join(base_dir, "preprocessing", "dataset_processed.csv")
    scaler_joblib = os.path.join(base_dir, "preprocessing", "scaler.joblib")
    run_preprocessing(input_csv, output_csv, scaler_joblib)
