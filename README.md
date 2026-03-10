# Hyderabad House Price Prediction

This project predicts residential property prices in Hyderabad, India using Machine Learning and Python.

The goal of this repository is not only to build a working ML model, but also to present the full workflow in a way that a beginner can understand and run without confusion. If you are new to Machine Learning projects, this repository is meant to help you see how a complete end-to-end project is organized:

- how data is created or collected
- how data is cleaned before training
- how multiple models are compared
- how the best model is saved
- how predictions are made for new input
- how the final result is shown in a usable web interface

## What This Project Does

The application estimates the price of a house in Hyderabad based on details such as:

- location
- area in square feet
- number of bedrooms
- number of bathrooms
- age of the property
- parking availability
- furnishing status

The output is the estimated house price in **Lakhs**.

Example:

- A 3 BHK semi-furnished house in Gachibowli with parking and 1600 sq.ft. area will produce an estimated price in lakhs using the trained model.

## Why This Project Is Useful

House price prediction is a classic Machine Learning problem because price depends on many features together, not just one. A project like this is useful for:

- learning tabular regression problems
- understanding data preprocessing in real ML workflows
- comparing multiple regression algorithms
- building a deployable UI on top of an ML model
- creating a strong portfolio project

## Beginner-Friendly Project Flow

If you are opening this project for the first time, think of it in five steps:

1. `generate_dataset.py`
   This creates a synthetic Hyderabad housing dataset.

2. `data_preprocessing.py`
   This cleans the data and prepares it for model training.

3. `model_training.py`
   This trains multiple machine learning models and selects the best one.

4. `model_evaluation.py`
   This checks how good the trained models are using standard regression metrics and plots.

5. `app.py`
   This runs the Flask web application where a user can enter house details and get a prediction.

## Project Structure

Here is what each important file or folder does:

- `data/`
  Stores the generated dataset CSV file.

- `models/`
  Stores the trained model and metadata used during prediction.

- `outputs/`
  Stores evaluation results such as model metrics and plots.

- `templates/`
  Contains the HTML template used by the Flask web app.

- `static/`
  Contains CSS and JavaScript files used by the web interface.

- `generate_dataset.py`
  Creates synthetic Hyderabad house data.

- `hyderabad_locations.py`
  Contains the master list of Hyderabad localities used across the project.

- `data_preprocessing.py`
  Handles data cleaning, encoding, scaling, and train-test split.

- `model_training.py`
  Trains Linear Regression, Random Forest, and XGBoost-based models.

- `model_evaluation.py`
  Calculates model metrics and generates plots.

- `predict.py`
  Loads the trained model and predicts house price from user inputs.

- `app.py`
  Runs the Flask web app.

- `requirements.txt`
  Lists the Python packages needed to run the project.

## Tech Stack

This project uses the following tools and libraries:

- Python 3.10+
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Flask
- XGBoost

## Dataset Details

The dataset is synthetic, which means it is generated in code instead of downloaded from an external website.

That was done intentionally so the project can run independently and so the pricing logic can reflect Hyderabad-specific patterns such as premium localities, mid-range zones, and growth corridors.

### Features in the dataset

- `location`
  Hyderabad locality name

- `area_sqft`
  Area of the property in square feet

- `bhk`
  Number of bedrooms

- `bathrooms`
  Number of bathrooms

- `floor_number`
  Floor number of the property

- `age_years`
  Age of the property in years

- `parking`
  Whether parking is available or not

- `furnishing_status`
  Furnished, Semi-Furnished, or Unfurnished

- `price_lakhs`
  Target variable, i.e. the house price

### Locality coverage

The project includes a centralized Hyderabad locality catalog in `hyderabad_locations.py`.

This means:

- the UI dropdown supports all configured localities
- the preprocessing pipeline knows all supported locations
- the generated dataset includes the listed Hyderabad areas when row count allows

## Data Preprocessing Explained Simply

Machine Learning models do not work well on raw real-world data. Before training, the data has to be cleaned and transformed.

This is handled in `data_preprocessing.py`.

### 1. Handling missing values

Why it is needed:

- Real datasets often have incomplete rows
- many ML models cannot train with missing values

What happens if we skip it:

- training may fail completely
- or valuable rows may be dropped unnecessarily

How it helps:

- preserves more usable data
- makes the model training more stable

### 2. Outlier removal using IQR

Why it is needed:

- some values may be extremely high or low compared to normal properties
- those extreme points can distort training

What happens if we skip it:

- the model may learn unstable relationships
- prediction errors can increase for normal houses

How it helps:

- improves robustness
- makes the model better at handling regular market cases

### 3. Encoding categorical variables

Why it is needed:

- models understand numbers, not text labels like `Madhapur` or `Furnished`

What happens if we skip it:

- the model cannot process those columns properly

How it helps:

- converts categories into model-friendly numeric form
- preserves important information like locality and furnishing

This project uses **One-Hot Encoding**, which is a good choice because localities do not have an order.

### 4. Feature scaling

Why it is needed:

- some numerical features have very different ranges
- for example, `area_sqft` can be in thousands while `bhk` is only between 1 and 4

What happens if we skip it:

- some models can become biased toward larger-scale features

How it helps:

- makes training more balanced
- improves optimization for scale-sensitive models

This project uses `StandardScaler`.

### 5. Train-test split

Why it is needed:

- we need to check whether the model works on unseen data

What happens if we skip it:

- the model may look good only because it memorized training data

How it helps:

- gives a more honest estimate of real-world performance

This project uses an **80/20 split**.

## Models Used

This project compares three regression models.

### 1. Linear Regression

This is the simplest baseline model.

What it does:

- tries to learn a straight-line relationship between input features and house price

Why it is used:

- fast
- easy to interpret
- useful as a baseline

### 2. Random Forest Regressor

What it does:

- builds many decision trees
- averages their predictions

Why it is used:

- handles nonlinear relationships
- works well on structured/tabular data
- robust to noise

### 3. XGBoost Regressor

What it does:

- builds trees sequentially
- each new tree tries to correct the mistakes of the previous trees

Why it is used:

- often performs strongly on tabular datasets
- captures complex feature interactions

## Model Evaluation Metrics

The project evaluates the models using three common regression metrics.

### MAE - Mean Absolute Error

What it means:

- average error between predicted and actual values

Why it matters:

- easy to understand
- shows the typical prediction mistake in lakhs

Lower is better.

### RMSE - Root Mean Squared Error

What it means:

- similar to MAE, but gives more penalty to large errors

Why it matters:

- useful when large mistakes are especially undesirable

Lower is better.

### R² Score

What it means:

- tells how much of the variation in house prices is explained by the model

Why it matters:

- gives a high-level sense of model fit

Closer to 1 is better.

## Visual Outputs

The project also generates plots to help understand model behavior:

- Actual vs Predicted prices
- Feature Importance chart
- Residual Error Distribution

These are saved in:

- `outputs/plots/actual_vs_predicted.png`
- `outputs/plots/feature_importance.png`
- `outputs/plots/residual_distribution.png`

## Prediction Module

The reusable prediction function is available in `predict.py`.

Function:

```python
predict_price(location, area_sqft, bhk, bathrooms, age, parking, furnishing)
```

It returns:

- predicted price in lakhs
- a confidence note based on whether the input lies within familiar training ranges

## Web Application

The project includes a Flask web application with a professional UI.

What the web app offers:

- full Hyderabad locality support
- interactive property input form
- model-based price estimate
- insights section for model performance
- coverage section for locality support

Run the app using:

```bash
python app.py
```

Then open:

```bash
http://127.0.0.1:5000
```

## How to Install and Run the Project

If you are a beginner, follow these steps exactly.

### Step 1: Open the project folder

Open terminal in the project directory:

```bash
d:\HousePP
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

### Step 3: Activate the virtual environment

On Windows:

```bash
.venv\Scripts\activate
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Generate dataset

```bash
python generate_dataset.py
```

### Step 6: Train the model

```bash
python model_training.py
```

### Step 7: Evaluate the model

```bash
python model_evaluation.py
```

### Step 8: Run the web app

```bash
python app.py
```

### Full run sequence

If everything is already installed, you can run the project in this order:

```bash
python generate_dataset.py
python model_training.py
python model_evaluation.py
python app.py
```

## Current Saved Outputs

After running the project, you should see files like:

- `data/hyderabad_house_data.csv`
- `models/house_price_model.pkl`
- `models/model_metadata.json`
- `outputs/model_metrics.csv`
- `outputs/plots/actual_vs_predicted.png`
- `outputs/plots/feature_importance.png`
- `outputs/plots/residual_distribution.png`

## What a Beginner Should Learn from This Repository

If you study this project carefully, you will understand:

- how to structure a complete ML project
- how preprocessing affects model quality
- why multiple models should be compared
- how regression metrics are interpreted
- how to save and reload models
- how to connect an ML model to a web application

## Possible Future Improvements

This project is already usable, but it can still be improved in several ways:

- use real Hyderabad property data instead of synthetic data
- add latitude and longitude features
- add distance to schools, metro stations, and IT hubs
- tune hyperparameters using GridSearchCV or Optuna
- deploy as an API using FastAPI
- containerize with Docker
- add authentication and user history in the web app

## Final Note

This repository is designed to be both a working application and a learning resource.

If you are a beginner, do not try to understand everything at once. Start by running the project, then open each file one by one and connect it to the output you see. That is the fastest way to understand how Machine Learning projects are built in practice.
#   H o u s e - P r i c e - P r e d i c t i o n -  
 