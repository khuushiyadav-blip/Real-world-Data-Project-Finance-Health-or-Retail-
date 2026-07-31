import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Create Retail Dataset

data = {
    "Customer_Age":[22,25,30,35,40,45,50,28,32,38],
    "Quantity":[1,2,3,4,5,6,2,3,4,5],
    "Rating":[3,4,4,5,5,5,4,3,4,5],
    "Sales":[200,350,500,700,900,1200,400,550,750,1000]
}

df = pd.DataFrame(data)

print(df.head())

# Statistical Summary
print(df.describe())

# Correlation Heatmap
plt.figure(figsize=(8,5))
sns.heatmap(df.corr(),
            annot=True,
            cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# Sales Distribution
plt.figure(figsize=(7,4))
sns.histplot(df['Sales'], kde=True)
plt.title("Sales Distribution")
plt.show()

# Scatter Plot
plt.figure(figsize=(7,4))
sns.scatterplot(x='Quantity',
                y='Sales',
                data=df)
plt.title("Quantity vs Sales")
plt.show()

# Machine Learning Model

X = df[['Customer_Age',
        'Quantity',
        'Rating']]

y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

# Evaluation

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)

# Actual vs Predicted

plt.figure(figsize=(7,4))
plt.scatter(y_test, predictions)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.show()

print("Retail Sales Prediction Completed")
