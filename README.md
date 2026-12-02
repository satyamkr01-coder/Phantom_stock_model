# Phantom Stock Detection & Daily Audit Ranking System

A supervised machine learning pipeline built with **LightGBM** to detect **phantom inventory** (items showing positive stock in the ERP system while physically out of stock on store shelves) across **4.32 million daily retail records** spanning **25 stores** and **800 SKUs**.

---

## Problem Statement
In retail operations, theft, cashier scan errors, and unrecorded damage cause physical shelf stock to hit zero while the digital inventory system still reports positive stock (`system_stock > 0`). Because automated replenishment relies on digital stock levels, reorder triggers remain blocked—leading to silent daily revenue loss.

---

## Key Results (Chronological Holdout Test Set)
Evaluated on a strict time-series holdout split across 25 stores and 800 SKUs:

| Metric | Score | Operational Impact |
| :--- | :--- | :--- |
| **Recall@20** | **99.09%** | Reviewing just 20 SKUs/store/day (2.5% of catalog) catches 99.09% of all phantom stockouts |
| **PR-AUC** | **0.9183** | High precision-recall separation under class imbalance (2.88% base rate) |
| **ROC-AUC** | **0.9568** | Strong overall discrimination between phantom stockouts and normal zero-sale days |
| **Precision@5** | **60.56%** | Over 3 in 5 items in the top-5 urgent audit queue are confirmed phantom stockouts (21× lift) |

---

## Repository Structure

```text
Phantom_stock_model/
├── eda.ipynb               # Exploratory data analysis across 4.32M rows & 8 relational tables
├── model.ipynb             # Feature engineering, candidate filtering, LightGBM training & evaluation
├── phantom_model.pkl       # Trained LightGBM binary classifier artifact
├── phantom_config.json     # F1-optimal probability threshold, feature list & validation metrics
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
└── LICENSE                 # MIT License
