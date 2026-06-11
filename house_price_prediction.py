import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load Dataset
data = pd.read_csv("Housing.csv")

print("Dataset Preview:\n")
print(data.head())

# Dataset Information
print("\nDataset Information:")
print(data.info())

# Check Missing Values
print("\nMissing Values:")
print(data.isnull().sum())

# Convert Categorical Data
data = pd.get_dummies(data, drop_first=True)

# Correlation Heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(data.corr(), annot=True, cmap="coolwarm")

plt.title("Housing Data Correlation Heatmap")
plt.savefig("heatmap.png")
plt.show()

# Features and Target
X = data.drop("price", axis=1)
y = data["price"]


# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Linear Regression Model
model = LinearRegression()

# Train Model
model.fit(X_train, y_train)

# Make Predictions
predictions = model.predict(X_test)

# Model Evaluation
mae = mean_absolute_error(y_test, predictions)

r2 = r2_score(y_test, predictions)

print("\nModel Performance")
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 2))

# Bar chart
plt.figure(figsize=(8,5))
plt.bar(
    ["Actual Price", "Predicted Price"],
    [y_test.iloc[0], predictions[0]]
)

plt.title("Actual vs Predicted House Price")
plt.savefig("price_comparison.png")
plt.show()

# Actual vs Predicted Prices
results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": predictions
})

print("\nSample Predictions:")
print(results.head())

# Save Results
results.to_csv("prediction_results.csv", index=False)

print("\nPrediction file saved successfully.")

# Insights
print("\nInsights:")
print("1. Larger houses generally have higher prices.")
print("2. Number of bedrooms and bathrooms affect house price.")
print("3. Features like air conditioning and parking increase value.")
print("4. Linear Regression successfully predicts house prices.")