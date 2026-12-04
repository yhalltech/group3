# Running Instructions — Mobile Money Fraud Detection System Group 3

## Requirements

- Python 3.11 or later
- pip (comes with Python)

---

## Step 1 — Clone the Repository

Open a terminal and run:

```bash
git clone https://github.com/yhalltech/group3.git
cd group3
```

---

## Step 2 — Create a Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

On Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

---

## Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Step 4 — Run the Application

```bash
streamlit run app.py
```

The app will open in your browser at:

```
http://localhost:8501
```

---

## Step 5 — Using the App

Select the transaction type, enter the transaction step and amount, then fill in the origin and destination account balances before and after the transaction. Click Check Transaction and the fraud probability result will appear on the right side of the screen.

---

## Project Files

| File | Description |
|------|-------------|
| `app.py` | Web application |
| `requirements.txt` | Python dependencies |
| `tuned_random_forest.joblib` | Primary prediction model |
| `random_forest.joblib` | Random forest model |
| `decision_tree.joblib` | Decision tree model |
| `logistic_regression.joblib` | Logistic regression model |
| `standard_scaler.joblib` | Feature scaler |
| `onehot_encoder.joblib` | Categorical encoder |

---

## Troubleshooting

If the port is already in use, run on a different port:

```bash
streamlit run app.py --server.port 8502
```

If you get a module not found error, make sure the virtual environment is activated and you have run the install step.

If a model file is not found, make sure you are running the command from inside the group3 folder.
