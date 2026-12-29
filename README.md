# Demand Forecasting Model

A machine learning project that predicts future demand using **XGBoost**, complete with exploratory data analysis (EDA), data preprocessing, and an interactive **Streamlit** web application for real-time predictions.

## Project Structure

```text
demand-forecasting-model/
├── app.py                        # Streamlit web app for interactive demand predictions
├── dataset.csv                   # Raw input dataset
├── preprocessed_dataset.csv      # Cleaned and preprocessed dataset used for modeling
├── eda.ipynb                     # Exploratory Data Analysis notebook
├── ml.ipynb                      # Model training, tuning, and evaluation notebook
├── xgboost_demand_model.pkl      # Saved XGBoost regression model
├── label_encoders.pkl            # Saved label encoders for categorical features
└── .gitignore                    # Git ignore rules
```

## Workflow Overview

1. **Exploratory Data Analysis (`eda.ipynb`)**: Explores the raw `dataset.csv`, inspects distributions, checks for missing values, duplicates, and prepares `preprocessed_dataset.csv`.
2. **Model Training (`ml.ipynb`)**: Encodes categorical variables (saved to `label_encoders.pkl`), trains an **XGBoost** model, tunes it for improved accuracy, and exports the trained model to `xgboost_demand_model.pkl`.
3. **Web Application (`app.py`)**: Loads the saved model and encoders in a **Streamlit** interface so users can input parameters and generate demand forecasts.

## Getting Started

### Prerequisites

Make sure you have Python 3.8+ installed along with the required libraries:

```bash
pip install streamlit xgboost scikit-learn seaborn matplotlib pandas numpy
```

### Running the Streamlit App

1. Clone the repository:
   ```bash
   git clone [https://github.com/shanvidixit1902/demand-forecasting-model.git](https://github.com/shanvidixit1902/demand-forecasting-model.git)
   cd demand-forecasting-model
   ```

2. Launch the app:
   ```bash
   streamlit run app.py
   ```

3. Open the local URL shown in your terminal in your browser.

## Model Details

- **Algorithm:** XGBoost (`xgboost_demand_model.pkl`)
- **Preprocessing:** Categorical feature encoding via saved `label_encoders.pkl`
- **Performance:**
***Mean Absolute Error:*** 5.1974

***Mean Squared Error:*** 67.1701

***Root Mean Squared Error:*** 8.1957

***R²:*** 0.9695

***Mean Demand:*** 103.90

***RMSE % of Mean:*** 34.22%
