# 🏦 Loan Approval Predictor

A small Streamlit app that predicts whether a loan application will be **Approved** or **Rejected**,
and shows the model's confidence and a probability chart.

**Live app:** https://mlweek6task-dlheyhsjmy5dxzgib4rgws.streamlit.app/

## Dataset
Loan Prediction dataset (`loan_prediction.csv`, Kaggle) – 614 loan applications, 12 input columns.
Target: `Loan_Status` (1 = approved, 0 = rejected). `prepare_data.py` cleans it into `data.csv`
(missing values filled, text columns turned into numbers).

## Model
Random Forest (`n_estimators=200`, `max_depth=3`) with `StandardScaler` in one pipeline.
These values come from my Week 4 tuning with GridSearchCV.

## Results
- Test accuracy: **85.4%** (105 of 123 test rows).
- 5-fold cross-validation score on the training data was about **0.80**, so the real accuracy on new
  data is probably between 80% and 85%.

## Limitation
The model is weak at spotting **rejected** loans: on the test set it caught only 21 of 38 rejected
applications and wrongly approved 17. It also depends mostly on `Credit_History`. The dataset is small
(614 rows), so this app is a learning project and must not be used for real lending decisions.

## How to run
```
pip install -r requirements.txt
python prepare_data.py   # creates data.csv from loan_prediction.csv
python train.py          # trains and saves the model in models/
streamlit run app.py
```

## Project files
| File | Job |
|---|---|
| `prepare_data.py` | Cleans `loan_prediction.csv` and saves `data.csv` |
| `train.py` | Trains the model and saves `models/model.joblib` and `models/meta.json` |
| `src/predict_pipeline.py` | One function that turns inputs into a prediction |
| `app.py` | The Streamlit page |
