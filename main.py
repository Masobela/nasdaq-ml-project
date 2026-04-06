# Import necessary libraries
import yfinance as yf  # For downloading financial market data
import pandas as pd     # For data manipulation and analysis
import seaborn as sns     # For advanced data visualization
# Machine learning tools from scikit-learn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score 

import matplotlib.pyplot as plt  # For data visualization

# ---------------------------------------------------------
# STEP 1: DATA COLLECTION
# ---------------------------------------------------------
# Download historical data for the NASDAQ index (^IXIC)
# Time range: 2020 to 2024
data = yf.download('^IXIC', start='2020-01-01', end='2024-01-01')

# Display first few rows to verify structure
print(data.head())


# ---------------------------------------------------------
# STEP 2: FEATURE ENGINEERING
# ---------------------------------------------------------
# Create technical indicators commonly used in financial modeling

# Plot closing price
plt.figure(figsize=(10, 5))
data['Close'].plot(label='NASDAQ Closing Price')

# 5-day moving average (short-term trend)
data['MA5A'] = data['Close'].rolling(window=5).mean()

# 20-day moving average (medium-term trend)
data['MA20A'] = data['Close'].rolling(window=20).mean()

# Daily returns (percentage change in price)
data['Return'] = data['Close'].pct_change()

# Absolute price change between consecutive days
data['Price_Change'] = data['Close'].diff()

# Volatility (rolling standard deviation of returns)
data['Volatility'] = data['Return'].rolling(window=5).std()

# Target variable:
# 1 if the next day's closing price is higher than today's, else 0
data['Target'] = (data['Close'].shift(-1) > data['Close']).astype(int)

# Remove rows with NaN values caused by rolling calculations and shifting
data = data.dropna()

corr_matrix = data[['Close', 'MA5A', 'MA20A', 'Return', 'Price_Change', 'Volatility']].corr()
features = ['Close', 'MA5A', 'MA20A', 'Return', 'Price_Change', 'Volatility']
# Preview engineered dataset
print(data[['Close', 'MA5A', 'MA20A', 'Return', 'Price_Change', 'Volatility']].head(10))



# ---------------------------------------------------------
# STEP 3: VISUALIZATION
# ---------------------------------------------------------
# Plot closing price along with moving averages to observe trends
plt.figure(figsize=(10, 5))
plt.plot(data['Close'], label='NASDAQ Closing Price')
plt.plot(data['MA5A'], label='5-Day Moving Average')
plt.plot(data['MA20A'], label='20-Day Moving Average')

plt.title('NASDAQ Closing Price (2020-2024)')
plt.xlabel('Date')
plt.ylabel('Price (USD)')
plt.legend()
plt.show()


# ---------------------------------------------------------
# STEP 4: PREPARE DATA FOR MACHINE LEARNING
# ---------------------------------------------------------
# Select features (input variables) used to predict the target
features = data[['Close', 'MA5A', 'MA20A', 'Return', 'Price_Change', 'Volatility']]

# Target variable (whether price goes up or down next day)
target = data['Target']

# Split dataset into training and testing sets
# shuffle=False is important for time series data to preserve order
X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, shuffle=False
)


# ---------------------------------------------------------
# STEP 5: MODEL TRAINING
# ---------------------------------------------------------
# Random Forest is chosen because:
# - It handles non-linear relationships well
# - It is robust to overfitting compared to single decision trees

model = RandomForestClassifier(
    n_estimators=200,  # Number of trees in the forest
    max_depth=10,      # Limits tree depth to prevent overfitting
    random_state=42    # Ensures reproducibility
)

# Train the model on historical data
model.fit(X_train, y_train)


# ---------------------------------------------------------
# STEP 6: MODEL EVALUATION
# ---------------------------------------------------------
# Predict on unseen test data
predictions = model.predict(X_test)

# Evaluate accuracy of predictions
accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)


# ---------------------------------------------------------
# SUMMARY (Recruiter-Friendly Explanation)
# ---------------------------------------------------------
# This project demonstrates:
# - Data acquisition from financial APIs (yfinance)
# - Feature engineering using technical indicators
# - Data visualization for trend analysis
# - Time-series aware train/test splitting
# - Machine learning classification using Random Forest
# - Model evaluation using accuracy metrics
#
# Goal: Predict whether the NASDAQ index will go up or down the next day
# using historical price patterns and derived features.