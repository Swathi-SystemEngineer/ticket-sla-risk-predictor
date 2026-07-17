# Ticket SLA Risk Predictor

A small machine-learning project that estimates whether an open IT support ticket is at risk of breaching its SLA. It combines categorical service-desk fields with numeric aging and reassignment signals.

## Model

- One-hot encoding for category and priority
- Logistic regression classifier
- Fictional labeled training records

## Run

```powershell
pip install -r requirements.txt
python predict_risk.py sample_sla_tickets.csv
```

The dataset is intentionally small and synthetic. Predictions demonstrate a workflow and should not drive production decisions without validated historical data.
