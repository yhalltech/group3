# Running Instructions — Mobile Money Fraud Detection System Group 3

## Requirements

- Python 3.11 or later
- pip (comes with Python)

---

## 1. Clone the Repository

Open a terminal and run:

```bash
git clone https://github.com/yhalltech/group3.git
cd group3
```

---

## 2. Create a Virtual Environment (recommended)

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

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Run the Application

```bash
streamlit run app.py
```

The app will open automatically in your browser at:

```
http://localhost:8501
```

---

## 5. Using the App

1. Select the **Transaction Type** (defaults to TRANSFER)
2. Enter the **Transaction Step** and **Amount**
3. Fill in the **Origin** and **Destination** account balances before and after the transaction
4. Click **Check Transaction**
5. The result will appear on the right side showing the fraud probability and classification

---

## Project Files

| File | Description |
|------|-------------|
| `app.py` | Streamlit web application |
| `requirements.txt` | Python dependencies |
| `tuned_random_forest.joblib` | Primary prediction model |
| `random_forest.joblib` | Random forest model |
| `decision_tree.joblib` | Decision tree model |
| `logistic_regression.joblib` | Logistic regression model |
| `standard_scaler.joblib` | Feature scaler |
| `onehot_encoder.joblib` | Categorical encoder |

---

## Troubleshooting

**Port already in use:**

```bash
streamlit run app.py --server.port 8502
```

**Module not found error:**  
Make sure the virtual environment is activated and dependencies are installed.

**Model file not found:**  
Ensure you are running the command from inside the `group3` directory.
