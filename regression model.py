# Regression Model for Prediction
# House Price Prediction using Linear Regression

import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Create output folder automatically
output_dir = "output"
os.makedirs(output_dir, exist_ok=True)

print(f"Output files will be saved in: {os.path.abspath(output_dir)}")

# 1. Load the dataset
housing = fetch_california_housing(as_frame=True)
df = housing.frame

print("First five rows of the dataset:")
print(df.head())

print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

# 2. Separate input features and target
# MedHouseVal is measured in units of $100,000
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

# 3. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Create and train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Predict values for test data
y_pred = model.predict(X_test)

# 6. Evaluate the model
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print(f"Mean Absolute Error (MAE): {mae:.3f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.3f}")
print(f"R-squared Score: {r2:.3f}")

# 7. Save actual and predicted values to CSV
predictions_df = pd.DataFrame({
    "Actual_House_Value": y_test.values,
    "Predicted_House_Value": y_pred,
    "Prediction_Error": y_test.values - y_pred
})

predictions_df.to_csv(
    os.path.join(output_dir, "predictions.csv"),
    index=False
)
print("\nSaved predictions.csv")

# 8. Save model metrics to a text file
with open(os.path.join(output_dir, "model_metrics.txt"), "w") as file:
    file.write("Linear Regression - House Price Prediction\n")
    file.write("-----------------------------------------\n")
    file.write(f"Mean Absolute Error (MAE): {mae:.3f}\n")
    file.write(f"Root Mean Squared Error (RMSE): {rmse:.3f}\n")
    file.write(f"R-squared Score: {r2:.3f}\n")

print("Saved model_metrics.txt")

# 9. Actual vs Predicted visualization
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color="royalblue")
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red",
    linestyle="--",
    label="Perfect Prediction"
)
plt.xlabel("Actual House Value (in $100,000 units)")
plt.ylabel("Predicted House Value (in $100,000 units)")
plt.title("Actual vs Predicted House Values - Linear Regression")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "actual_vs_predicted.png"),
    dpi=300
)
print("Saved actual_vs_predicted.png")
plt.show()

# 10. Residual plot
residuals = y_test - y_pred

plt.figure(figsize=(8, 6))
plt.scatter(y_pred, residuals, alpha=0.5, color="darkorange")
plt.axhline(y=0, color="red", linestyle="--")
plt.xlabel("Predicted House Value (in $100,000 units)")
plt.ylabel("Residual (Actual - Predicted)")
plt.title("Residual Plot")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "residual_plot.png"),
    dpi=300
)
print("Saved residual_plot.png")
plt.show()

# 11. Example prediction for one test house
sample_house = X_test.iloc[[0]]
sample_prediction = model.predict(sample_house)[0]

print("\nExample Prediction:")
print(f"Predicted median house value: ${sample_prediction * 100000:,.2f}")
print(f"Actual median house value: ${y_test.iloc[0] * 100000:,.2f}")

print(f"\nAll output files are saved in the '{output_dir}' folder.")
