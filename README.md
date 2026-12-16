# ChurnIQ · Telecom customer churn

Explore 7,043 telecom customer records in a Streamlit dashboard and estimate churn risk for an individual customer. A separate benchmark shows how much a logistic regression model improves on always predicting that customers stay.

[Dashboard source](app/app.py) · [Benchmark](evaluate_baseline.py) · [Cleaned dataset](data/cleaned_dataset.csv)

![ChurnIQ dashboard showing 1,869 churned customers out of 7,043 and breakdowns by payment, contract and internet service](dashboard.webp)

Of the 7,043 customers, 1,869 left (26.5%). The contract chart shows more departures among monthly subscribers. Compare churn rates within each group before drawing conclusions from the counts.

## What does accuracy hide?

Of 1,409 test customers, 374 left. Always predicting “stay” achieves **73.5% accuracy** while missing every customer who left. Logistic regression identifies **54.8%** of those customers. At the default threshold, it still misses nearly half.

| Fresh benchmark | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Majority class | 73.5% | 0.0% | 0.0% | 0.000 |
| Logistic regression | 79.6% | 63.5% | 54.8% | 0.588 |

Churn is the positive class. Precision is reported as zero when there are no positive predictions. Results describe one stratified 80/20 split with seed 42. The benchmark drops customer IDs and fits one-hot encoding and numeric scaling on the 5,634 training rows only.

## Run locally

Use Python 3.12 in a virtual environment.

```sh
git clone https://github.com/MohamedAyman-Devs/Telecom-Customer-Churn-Prediction.git
cd Telecom-Customer-Churn-Prediction
python -m pip install -r requirements.txt
python -m unittest test_dashboard
python evaluate_baseline.py
python -m streamlit run app/app.py
```

In **Analytics Dashboard**, explore the dataset and compare customer groups. In **Churn Prediction**, enter a customer profile and submit the form to see the estimated risk.

## How the dashboard differs

The app loads the saved [logistic regression model](models/logistic_regression_model.pkl) and rebuilds label encoders and a scaler from the original split. The benchmark trains a separate model in memory and leaves the saved model untouched. Its scores apply only to the benchmark.

A useful next experiment is to select a decision threshold on a validation set using the cost of missed churn versus unnecessary outreach. A churn score alone cannot establish whether an offer would persuade a customer to stay.

[Take a look at my other projects](https://github.com/MohamedAyman-Devs) · [LinkedIn](https://www.linkedin.com/in/mohamed-ayman-2036413a5)
