# Housing Price Prediction Project

A machine learning project using scikit-learn to predict housing prices in Gurgoan. This project implements data preprocessing pipelines, feature engineering, and multiple regression models.

## Project Overview

This project builds a machine learning pipeline to predict housing prices using:
- **Data Preprocessing**: Imputation and standardization for numerical features, one-hot encoding for categorical features
- **Models**: Linear Regression, Decision Tree Regressor, and Random Forest Regressor
- **Evaluation**: Stratified train-test split and cross-validation with RMSE metrics

## Project Structure

```
project-gurgoan/
├── main.py              # Main pipeline and model training script
├── main_old.py          # Previous version of main script
├── housing.csv          # Original housing dataset
├── input_data.csv       # Input data for predictions
├── output.csv           # Model predictions output
├── .gitignore          # Git ignore file
└── README.md           # This file
```

## Files

- **housing.csv**: Training dataset with housing features and prices
- **main.py**: Core machine learning pipeline and model training
- **input_data.csv**: Test/input data for making predictions
- **output.csv**: Output file with model predictions

## Requirements

- Python 3.7+
- pandas
- numpy
- scikit-learn
- joblib

## Installation

1. Clone this repository
2. Install dependencies:
```bash
pip install pandas numpy scikit-learn joblib
```

## Usage

Run the main script to train and save the model:
```bash
python main.py
```

This will:
- Load the housing dataset
- Create stratified train-test split
- Build and train the machine learning pipeline
- Save the trained model and pipeline for later use

## Model Details

### Pipeline Components
- **Numerical Features**: SimpleImputer (median strategy) + StandardScaler
- **Categorical Features**: OneHotEncoder

### Algorithms Tested
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

### Evaluation Metrics
- Root Mean Squared Error (RMSE)
- Cross-validation scores

## Author

Rahul yadav

## License

MIT License
