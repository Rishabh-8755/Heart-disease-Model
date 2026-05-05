# Heart Disease Risk Assessment — Final Version

## What's inside
| File | Purpose |
|---|---|
| `heart_disease_app.html` | Complete frontend — open in browser |
| `server.py` | Flask ML backend (unchanged, stable) |
| `model.py` | ML model training & prediction (unchanged, stable) |
| `uci_heart_disease_cleaned.csv` | Dataset (UCI) |
| `supabase_setup.sql` | One-time SQL to create patients table |

---

## How to Run

### 1. Install Python dependencies
```
pip install flask flask-cors scikit-learn pandas numpy matplotlib seaborn
```

### 2. Start the Flask backend
```
python server.py
```
Leave this terminal running. Models train on startup (~30s).

### 3. Start Ollama (for medical report analysis)
```
# One-time model download
ollama pull llava

# Start Ollama with CORS enabled — REQUIRED for browser access
# Windows CMD:
set OLLAMA_ORIGINS=* && ollama serve

# Mac / Linux:
OLLAMA_ORIGINS='*' ollama serve
```

### 4. Open the app
Double-click `heart_disease_app.html` in your browser.

---

## Supabase Setup (Patient Records tab)
1. Create a free project at https://supabase.com
2. Go to **SQL Editor** → paste contents of `supabase_setup.sql` → Run
3. In the app → **Patient Records** tab → enter your Project URL + Anon key → Test Connection

---

## Features
- **Risk Assessment** — 13-parameter ML prediction (Logistic / Random Forest / Gradient Boosting)
- **Medical Report Analysis** — Upload ECG / lab report image or PDF → Ollama llava analyzes it
- **Patient Records** — Save / view / delete records in Supabase cloud database
- **Model Analytics** — ROC curves, feature importance, performance metrics
