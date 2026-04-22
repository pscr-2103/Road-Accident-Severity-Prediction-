# AI-Based Road Accident Severity Prediction System

Predicts whether a road accident will be **High** or **Low** severity using weather and time features.

## Project Structure
```
ml/
├── data/               # Place US_Accidents.csv here
├── model/              # Saved model artifacts (auto-generated)
├── train.py            # Model training script
├── app.py              # Streamlit web app
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Dataset
Download `US_Accidents.csv` from:
https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents

Place it inside the `data/` folder.

## Train the Model

```bash
python train.py
```

This will:
- Load 100,000 rows from the dataset
- Preprocess and engineer features
- Apply SMOTE for class balancing
- Train a Voting Classifier (Random Forest + XGBoost)
- Save the model to `model/`

## Run the Web App

```bash
streamlit run app.py
```

## Features Used
| Feature | Description |
|---|---|
| Temperature(F) | Ambient temperature |
| Humidity(%) | Relative humidity |
| Visibility(mi) | Visibility in miles |
| Weather_Condition | Encoded weather type |
| Hour | Hour of accident |
| Day | Day of month |
| Month | Month of year |

## Target
- **0 → Low Severity** (Severity ≤ 2)
- **1 → High Severity** (Severity > 2)

## Expected Accuracy
~90% on binary classification
