import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pickle

# Load data
data = pd.read_csv("sales_data.csv")

data['Date'] = pd.to_datetime(data['Date'])
data = data.sort_values('Date')

# Feature Engineering
data['Day'] = data['Date'].dt.day
data['Month'] = data['Date'].dt.month
data['Lag_1'] = data['Sales'].shift(1)
data['Rolling_3'] = data['Sales'].rolling(3).mean()

data = data.dropna()

X = data[['Day','Month','Lag_1','Rolling_3']]
y = data['Sales']

train_size = int(len(data)*0.8)

X_train = X[:train_size]
X_test = X[train_size:]
y_train = y[:train_size]
y_test = y[train_size:]

model = RandomForestRegressor(n_estimators=100)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, predictions))
print("RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))

pickle.dump(model, open("sales_model.pkl","wb"))