"""
========================================================================
Title: src/ml_pair_trading.py
Author: Your Name
Date: 2024-06-15
Description: 
    This module implements a machine learning-based pair trading strategy.
    It includes functions to identify cointegrated pairs, train a machine learning model to predict spreads,
    and generate trading signals based on model predictions.
dependencies:
    - pandas
    - numpy
    - statsmodels
    - sklearn
    - matplotlib
========================================================================
"""
# Third-party imports
import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from typing import Tuple, List

def find_cointegrated_pairs(data: pd.DataFrame, significance_level: float = 0.05) -> List[Tuple[str, str]]:
    """
    Identify cointegrated pairs of stocks using the Engle-Granger two-step method.

    Parameters:
    data (pd.DataFrame): DataFrame containing stock price data with each column representing a stock.
    significance_level (float): Significance level for the cointegration test.

    Returns:
    List[Tuple[str, str]]: List of tuples containing cointegrated stock pairs.
    """
    n = data.shape[1]
    pvalue_matrix = np.ones((n, n))
    keys = data.columns
    pairs = []

    for i in range(n):
        for j in range(i+1, n):
            stock1 = data[keys[i]]
            stock2 = data[keys[j]]
            result = sm.tsa.stattools.coint(stock1, stock2)
            pvalue = result[1]
            pvalue_matrix[i, j] = pvalue
            if pvalue < significance_level:
                pairs.append((keys[i], keys[j]))
    
    return pairs

def train_spread_model(stock1: pd.Series, stock2: pd.Series) -> Tuple[RandomForestRegressor, float]:
    """
    Train a Random Forest model to predict the spread between two stocks.

    Parameters:
    stock1 (pd.Series): Price series of the first stock.
    stock2 (pd.Series): Price series of the second stock.

    Returns:
    Tuple[RandomForestRegressor, float]: Trained model and the mean squared error on the test set.
    """
    spread = stock1 - stock2
    X = pd.DataFrame({
        'stock1': stock1,
        'stock2': stock2,
        'lag1_stock1': stock1.shift(1),
        'lag1_stock2': stock2.shift(1)
    }).dropna()
    y = spread.loc[X.index]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)

    return model, mse

def generate_pair_trading_signals(model: RandomForestRegressor, stock1: pd.Series, stock2: pd.Series, threshold: float = 1.0) -> pd.DataFrame:
    """
    Generate trading signals based on the predicted spread from the trained model.

    Parameters:
    model (RandomForestRegressor): Trained Random Forest model.
    stock1 (pd.Series): Price series of the first stock.
    stock2 (pd.Series): Price series of the second stock.
    threshold (float): Threshold for generating buy/sell signals.

    Returns:
    pd.DataFrame: DataFrame containing the spread and trading signals.
    """
    spread = stock1 - stock2
    X = pd.DataFrame({
        'stock1': stock1,
        'stock2': stock2,
        'lag1_stock1': stock1.shift(1),
        'lag1_stock2': stock2.shift(1)
    }).dropna()
    
    X = X.loc[spread.index]
    predicted_spread = model.predict(X)

    signals = pd.DataFrame(index=spread.index)
    signals['Spread'] = spread
    signals['Predicted_Spread'] = predicted_spread
    signals['Signal'] = 0.0
    signals['Signal'][predicted_spread > threshold] = -1.0  # Sell signal
    signals['Signal'][predicted_spread < -threshold] = 1.0  # Buy signal
    signals['Positions'] = signals['Signal'].diff()

    return signals

def plot_pair_trading_signals(signals: pd.DataFrame, stock1_name: str, stock2_name: str) -> None:
    """
    Plot the spread and trading signals.

    Parameters:
    signals (pd.DataFrame): DataFrame containing the spread and trading signals.
    stock1_name (str): Name of the first stock.
    stock2_name (str): Name of the second stock.
    """
    plt.figure(figsize=(14, 7))
    plt.plot(signals['Spread'], label='Spread', color='blue', alpha=0.5)
    plt.plot(signals['Predicted_Spread'], label='Predicted Spread', color='orange', alpha=0.75)

    # Plot buy signals
    plt.plot(signals.loc[signals.Positions == 1.0].index, 
             signals.Spread[signals.Positions == 1.0], 
             '^', markersize=10, color='g', label='Buy Signal')

    # Plot sell signals
    plt.plot(signals.loc[signals.Positions == -1.0].index, 
             signals.Spread[signals.Positions == -1.0], 
             'v', markersize=10, color='r', label='Sell Signal')

    plt.title(f'Pair Trading Signals for {stock1_name} and {stock2_name}')
    plt.xlabel('Date')
    plt.ylabel('Spread')
    plt.legend()
    plt.show()

def main():
    # Example usage
    # Load your stock data here
    data = pd.read_csv('/workspaces/Systematic-Alpha-Research-Backtesting-Engine/data/processed/processed_AAPL_data.csv', index_col='Date', parse_dates=True)

    # Find cointegrated pairs
    pairs = find_cointegrated_pairs(data)
    print(f"Cointegrated pairs: {pairs}")

    if pairs:
        stock1_name, stock2_name = pairs[0]
        stock1 = data[stock1_name]
        stock2 = data[stock2_name]

        # Train the spread model
        model, mse = train_spread_model(stock1, stock2)
        print(f"Trained model MSE: {mse}")

        # Generate trading signals
        signals = generate_pair_trading_signals(model, stock1, stock2)

        # Plot the signals
        plot_pair_trading_signals(signals, stock1_name, stock2_name)
    else:
        print("No cointegrated pairs found.")

if __name__ == "__main__":
    main()

