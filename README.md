# Regression Model for Prediction: House Price Prediction

## 1. Project Overview
This project builds a machine learning regression model to predict house values using housing-related features. It demonstrates how a regression model can learn relationships between input data and a continuous numeric output.

## 2. Objective
- Load and explore a dataset suitable for regression.
- Build and train a Linear Regression model.
- Predict house values using the trained model.
- Compare predicted values with actual values.
- Visualize model predictions and evaluate performance.
- Summarize the results and insights.

## 3. Dataset
The project uses the **California Housing dataset** available through Scikit-learn.

The dataset contains information such as:
- Median income in a district
- Average house age
- Average number of rooms
- Average number of bedrooms
- Population
- Average occupancy
- Geographic latitude and longitude

**Target variable:** `MedHouseVal`, the median house value in units of $100,000.

The dataset is loaded automatically by the code, so no separate CSV file is required. An internet connection may be needed the first time Scikit-learn downloads the dataset.

## 4. Technologies Used
- Python
- Pandas
- Matplotlib
- Scikit-learn
- Linear Regression
- Jupyter Notebook or Python IDE

## 5. Model
Linear Regression estimates the relationship between input features and the target value. It learns coefficients from the training data and uses them to predict house values for unseen test data.

## 6. Workflow
1. Import required Python libraries.
2. Load the California Housing dataset.
3. Inspect the data and check for missing values.
4. Separate input features (`X`) and target (`y`).
5. Split the dataset into training and testing sets.
6. Train a Linear Regression model.
7. Predict values for the test dataset.
8. Evaluate predictions using MAE, RMSE, and R-squared.
9. Plot actual values against predicted values.
10. Plot residuals to inspect prediction errors.

## 7. Evaluation Metrics
- **MAE (Mean Absolute Error):** Average absolute difference between actual and predicted values. Lower is better.
- **RMSE (Root Mean Squared Error):** Gives more weight to larger prediction errors. Lower is better.
- **R-squared:** Indicates how much variation in the target is explained by the model. A value closer to 1 generally indicates a better fit.

## 8. How to Run

### Install dependencies
```bash
pip install pandas matplotlib scikit-learn
```

### Run the Python file
```bash
python regression_model.py
```

You can also copy the code into a Jupyter Notebook and run it cell by cell.

## 9. Results and Visualization
The program prints:
- A preview of the dataset
- Missing-value information
- Model evaluation scores
- A table comparing actual and predicted values
- An example house-value prediction

It displays:
- **Actual vs Predicted Plot:** Points closer to the diagonal line indicate more accurate predictions.
- **Residual Plot:** Shows prediction errors. A random pattern around zero is generally desirable; visible patterns can suggest that the model misses some relationships.

## 10. Insights / Short Write-up
Linear Regression provides a simple baseline for predicting house values from housing and location features. The actual-versus-predicted plot helps assess how close the predictions are to real values, while MAE and RMSE quantify the typical prediction error. The R-squared score summarizes how much variation the model explains.

The model may not predict every house value accurately because real estate prices can depend on complex relationships, local conditions, and factors not included in the dataset. Linear Regression assumes a linear relationship between features and the target, so a more advanced model or polynomial regression could be explored for further improvement.

Run the code and use the printed MAE, RMSE, and R-squared values in your final report to describe the observed performance.

## 11. Conclusion
This project demonstrates a complete regression workflow: dataset loading, preprocessing, model training, prediction, evaluation, and visualization. It provides a foundation for applying regression to other prediction problems such as sales forecasting, demand estimation, and price prediction.

## 12. Future Enhancements
- Try Polynomial Regression.
- Compare Linear Regression with Decision Tree or Random Forest regression.
- Perform feature selection and tuning.
- Save the trained model for reuse.
- Build a simple interface where users enter housing details and receive a prediction.
