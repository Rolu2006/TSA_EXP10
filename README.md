# Exp.no: 10   IMPLEMENTATION OF SARIMA MODEL
### Date: 12-12-2026


### AIM:
To implement SARIMA model using python.
### ALGORITHM:
1. Explore the dataset
2. Check for stationarity of time series
3. Determine SARIMA models parameters p, q
4. Fit the SARIMA model
5. Make time series predictions and Auto-fit the SARIMA model
6. Evaluate model predictions
### PROGRAM:
```

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error

# Load dataset
df = pd.read_csv('airline.csv')

# Clean passenger values
df['Airline passengers carried'] = (
    df['Airline passengers carried']
    .astype(str).str.replace(',', '').astype(float)
)

# Group passengers by year
df = df.groupby('Year')['Airline passengers carried'].sum().reset_index()
df = df.sort_values('Year')

# Plot original data
plt.plot(df['Year'], df['Airline passengers carried'])
plt.xlabel('Year')
plt.ylabel('Passengers')
plt.title('Yearly Airline Passengers')
plt.show()

# Prepare data
data = df['Airline passengers carried'].reset_index(drop=True)

# Split into training and testing
train_size = int(len(data) * 0.8)
train = data[:train_size]
test = data[train_size:]

# Build SARIMA model (annual data, no monthly seasonality)
model = SARIMAX(train, order=(1, 1, 1),
                seasonal_order=(0, 0, 0, 0))

result = model.fit(disp=False)

# Predictions
predictions = result.predict(
    start=len(train),
    end=len(train) + len(test) - 1
)

# Calculate RMSE
rmse = np.sqrt(mean_squared_error(test, predictions))
print('RMSE:', rmse)

# Plot actual vs predicted
plt.plot(df['Year'].iloc[train_size:], test, label='Actual')
plt.plot(df['Year'].iloc[train_size:], predictions,
         color='red', label='Predicted')

plt.xlabel('Year')
plt.ylabel('Passengers')
plt.title('SARIMA Airline Passenger Forecasting')
plt.legend()
plt.show()
```
### OUTPUT:
<img width="776" height="492" alt="image" src="https://github.com/user-attachments/assets/9844d8ee-bf27-45cf-856f-0dca02096d14" />

<img width="685" height="447" alt="image" src="https://github.com/user-attachments/assets/49156302-8be6-47e3-8a9e-d6fc33b683e0" />


### RESULT:
Thus the program run successfully based on the SARIMA model.
