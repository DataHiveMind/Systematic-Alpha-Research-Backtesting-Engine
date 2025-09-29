""" 
=============================================================
Title: data_loader.py
Author: Your Name
Date: 2024-06-15

Description: 
    This module contains functions to load and preprocess datasets from yfinance. 
    It includes functionality to handle missing values, normalize data, and split datasets into training and testing sets.

dependencies:
    - yfinance
    - pandas
    - numpy
    - sklearn
=============================================================
"""
# Third-party imports
import yfinance as yf
import pandas as pd 
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import Tuple

def load_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Load historical stock data from yfinance.

    Parameters:
    ticker (str): Stock ticker symbol.
    start_date (str): Start date for the data in 'YYYY-MM-DD' format.
    end_date (str): End date for the data in 'YYYY-MM-DD' format.

    Returns:
    pd.DataFrame: DataFrame containing historical stock data.
    """
    data = yf.download(ticker, start=start_date, end=end_date)
    if data is not None and not data.empty:
        return data
    else:
        return pd.DataFrame()

def preprocess_data(data: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess the stock data by handling missing values and normalizing.

    Parameters:
    data (pd.DataFrame): Raw stock data.

    Returns:
    pd.DataFrame: Preprocessed stock data.
    """

    # Handle duplicate rows
    data = data[~data.index.duplicated(keep='first')]

    # Handle missing values by dropping rows with NaNs
    data.dropna(inplace=True)

    # Handle missing values by backward filling
    data.bfill(inplace=True)

    # Handle missing values by forward filling
    data.ffill(inplace=True)
    
    return data

def split_data(data: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split the dataset into training and testing sets.

    Parameters:
    data (pd.DataFrame): The input dataset.
    test_size (float): The proportion of the dataset to include in the test split.
    random_state (int): Random seed for reproducibility.

    Returns:
    Tuple[pd.DataFrame, pd.DataFrame]: A tuple containing the training and testing datasets.
    """
    if data is not None and not data.empty:
        train, test = train_test_split(data, test_size=test_size, random_state=random_state)
        return train, test
    else:
        return pd.DataFrame(), pd.DataFrame()

def save_raw_data(data: pd.DataFrame, filename: str) -> None:
    """
    Save the DataFrame to a CSV file to the data/raw folder.

    Parameters:
    data (pd.DataFrame): The DataFrame to save.
    filename (str): The name of the file to save the data to.
    """
    data.to_csv(f"data/raw/raw_{filename}_data.csv", index=True)

def save_processed_data(data: pd.DataFrame, filename: str) -> None:
    """
    Save the processed DataFrame to a CSV file to the data/processed folder.

    Parameters:
    data (pd.DataFrame): The DataFrame to save.
    filename (str): The name of the file to save the data to.
    """
    data.to_csv(f"data/processed/processed_{filename}_data.csv", index=True)

def main():
    # Example usage
    ticker = "AAPL"
    start_date = "2020-01-01"
    end_date = "2023-01-01"

    # Load data
    data = load_data(ticker, start_date, end_date)
    if data.empty:
        print("No data found for the given ticker and date range.")
        return
    print("Data loaded successfully.")

    # Save raw data
    save_raw_data(data, ticker)

    # Preprocess data
    preprocessed_data = preprocess_data(data)
    # Save processed data
    save_processed_data(preprocessed_data, ticker)

    # Split data
    train_data, test_data = split_data(preprocessed_data)

    print("Training Data:")
    print(train_data.head())
    print("\nTesting Data:")
    print(test_data.head())

if __name__ == "__main__":
    main()