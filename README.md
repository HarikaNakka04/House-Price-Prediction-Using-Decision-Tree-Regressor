# House Price Prediction Using Decision Tree Regressor

## Project Overview
This project implements a Decision Tree Regressor using Python and Scikit-learn to predict house prices based on the area of a house.
The model learns the relationship between house area (SquareFeet) and house price (Price) and predicts the price of a new house.

## Problem Statement
A real estate company wants to estimate house prices based on the area of houses. The objective is to develop a Machine Learning model that predicts house prices using Decision Tree Regression.

## Dataset
Dataset: housing_price_dataset.csv
The dataset contains 50,000 records and 6 columns.
Features used:
- SquareFeet: Area of the house.
- Price: Target variable (house price).
Other available columns:
- Bedrooms
- Bathrooms
- Neighborhood
- YearBuilt
Only SquareFeet is used as the input feature, as required by the assignment.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Jupyter Notebook

## Machine Learning Algorithm
Decision Tree Regressor
The Decision Tree Regressor predicts continuous numerical values by dividing the input data into different decision-based regions.

## Project Workflow
1. Import required libraries.
2. Load the housing dataset.
3. Perform data exploration.
4. Handle missing values.
5. Perform Exploratory Data Analysis.
6. Identify outliers using the IQR method.
7. Select SquareFeet as the input feature.
8. Split data into training and testing sets.
9. Train the Decision Tree Regressor.
10. Experiment with different max_depth values.
11. Predict house prices.
12. Evaluate the model using MSE and R2 Score.
13. Visualize actual and predicted prices.

## Model Evaluation
The model is evaluated using:
- Mean Squared Error (MSE)
- R2 Score

## Streamlit Application
The project includes an interactive Streamlit application where users can:
- Enter house area in square feet.
- Predict house prices.
- View model evaluation metrics.
- Visualize actual and predicted prices.
- Experiment with maximum tree depth.

## Project Structure
House-Price-Prediction/
│
├── housing_price_dataset.csv
├── Decision_Tree_Regressor.ipynb
├── app.py
├── requirements.txt
└── README.md

## Installation
Install the required libraries:
pip install -r requirements.txt

## Run the Application
streamlit run app.py

## Conclusion
This project demonstrates how Decision Tree Regression can be used to predict house prices based on house area.
The model learns patterns from historical housing data and provides price predictions for new houses.
The max_depth parameter helps control model complexity and reduce overfitting.

## Author
Machine Learning Project
