import yfinance as yf
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score 

#Fetch NASDAQ data for Apple Inc. (AAPL)
data = yf.download('^IXIC', start='2020-01-01', end='2024-01-01')

print(data.head())

import matplotlib.pyplot as plt
#Plot the closing price of NASDAQ
plt.figure(figsize=(10, 5))
data['Close'].plot(label='NASDAQ Closing Price')
data['MA5A'] = data['Close'].rolling(window=5).mean()
data['MA20A'] = data['Close'].rolling(window=20).mean()
data['Target'] = (data['Close'].shift(-1) > data['Close']).astype(int)
data = data.dropna()
print(data[['Close', 'Target']].head(10))



plt.figure(figsize=(10, 5))
plt.plot(data['Close'], label='NASDAQ Closing Price')
plt.plot(data['MA5A'], label='5-Day Moving Average')
plt.plot(data['MA20A'], label='20-Day Moving Average')
plt.title('NASDAQ Closing Price (2020-2024)')
plt.xlabel('Date')
plt.ylabel('Price (USD)')
plt.legend()
plt.show()

features = data[['Close', 'MA5A', 'MA20A']]
target = data['Target']
X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, shuffle=False)
model = RandomForestClassifier()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print("Accuracy:", accuracy)