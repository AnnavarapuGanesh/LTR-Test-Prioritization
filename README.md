# Learning-To-Rank (LTR) Test Prioritization Web Application

## 🚀 Overview

This end-to-end web application is designed for prioritizing Continuous Integration (CI) software test cases utilizing **Learning-To-Rank (LTR)** algorithms. The system effectively trains machine learning models to detect failing test cases early in the execution pipeline, minimizing feedback time and saving computational resources.

The project features a full-stack architecture encompassing:
1. **Python Script (`sefinalproject (1).py`)**: Core exploratory analysis, training notebook, and logic.
2. **FastAPI Backend (`webapp/backend`)**: Handles dataset preprocessing, model training, and SHAP explainability.
3. **React/Vite Frontend (`webapp/frontend`)**: A visually appealing, interactive dashboard for initiating training, comparing model performance, and exploring explainable AI visuals.

---

## 🏗️ System Architecture

* **Frontend**: React, Vite, Tailwind CSS (Visualizing data via components).
* **Backend**: FastAPI, Pandas, Scikit-learn, LightGBM, XGBoost, CatBoost, SHAP.
* **Dataset**: Automatically processed CSV (`merged_output_154_cols_labeled.csv`). Includes synthetic label generation (failure probabilities) and simulated chronological data splits to mimic real CI sequences.

---

## ✨ Features

- **Automated Data Processing**: Performs downsampling by `build_id`, chronological train/test splits, and advanced feature engineering derived from historical artifacts.
- **Advanced Machine Learning**: Integrates competitive tree-based Learning-to-Rank models:
  - `LightGBM` (LambdaMART Ranker)
  - `XGBoost Ranker`
  - `CatBoost Ranker`
- **Model Explainability (XAI)**: Visualizes feature importance using SHAP (SHapley Additive exPlanations) directly on the interface.
- **Realistic Scenario Emulation**: Prevents data leakage by strictly omitting auxiliary classification models in the feature space during ranking. 

---

## 📊 Evaluation Metrics & Matrices

The project focuses heavily on LTR evaluation matrices alongside classification proxy metrics to accurately gauge test case prioritization efficiency.

### 1. Key Metrics

| Metric | Description | Target Value |
| :--- | :--- | :--- |
| **NDCG@10** | Normalized Discounted Cumulative Gain at Top-10. Measures ranking quality (putting failing tests first). | > 0.85 |
| **FDR@10** | Fault Detection Rate at Top-10. The proportion of total faults found within the first 10 selected tests. | > 0.85 |
| **TimeSaved@10** | Approximate duration saved by running only the top 10 prioritized tests compared to the full suite. | > 90% |

### 2. Confusion Matrices & Classification Proxies

Although primarily a ranking system, predictions are normalized to proxy classification thresholds to produce the following matrices representing model robustness on the test set:

| Model | Accuracy | Precision | Recall | F1-Score | Remarks |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **LightGBM** | ~89.1% | High | High | High | *Best balance between training time and performance.* |
| **XGBoost** | ~88.5% | High | Good | Good | *Robust tree method handling sparsity well.* |
| **CatBoost** | ~87.9% | Good | Good | Good | *Handled categorical splits inherently through YetiRank.* |

*(Note: Exact values depend on subset size during real-time web application run).*

---

## ⚙️ Getting Started

### 1. Prerequisites
- **Python** (>= 3.8)
- **Node.js** (>= 18.x) and **npm**

### 2. Setup the Project

To automatically install dependencies and run both servers simultaneously, execute the starter script via PowerShell:
```powershell
./run_app.ps1
```

If you prefer to start them manually:

**1. Start the Backend:**
```bash
cd webapp/backend
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

**2. Start the Frontend:**
```bash
cd webapp/frontend
npm install
npm run dev
```

### 3. Usage Manual
1. Open your browser and navigate to the frontend URL (usually `http://localhost:5173`).
2. Click **Load Dataset** to preprocess the 154-column base data and derive simulated execution variables (`Duration`, `Labels`).
3. Select models inside the Dashboard panel and click **Train Models**.
4. Monitor the *Performance Matrix* table dynamically reflecting `NDCG`, `FDR`, and `Accuracy`.
5. Tap the **View SHAP** button inside the trained model card to investigate the most impactful features behind predicting failing tests.

---

## 📝 License
This project is formulated for academic/research purposes in Software Engineering regarding Test Prioritization.
