# 📦 StockGuard — Inventory Decision Intelligence

> **Not a dashboard. A decision system.**
> Turns uncertain demand + real inventory state + supplier constraints into auditable buy/hold/review decisions.

---

## 📋 Table of Contents

1. [What Is StockGuard? (Plain English)](#1-what-is-stockguard-plain-english)
2. [The Problem It Solves](#2-the-problem-it-solves)
3. [System Architecture (Big Picture)](#3-system-architecture-big-picture)
4. [The Full Data Flow — Step by Step](#4-the-full-data-flow--step-by-step)
5. [Project File Structure Explained](#5-project-file-structure-explained)
6. [Every Source File — Line by Line](#6-every-source-file--line-by-line)
   - [src/data.py — Data Loading & Validation](#srcdata-py--data-loading--validation)
   - [src/demand_recovery.py — The Core Innovation](#srcdemand_recoverypy--the-core-innovation)
   - [src/baselines.py — Benchmark Forecasters](#srcbaselinespy--benchmark-forecasters)
   - [src/features.py — Feature Engineering](#srcfeaturespy--feature-engineering)
   - [src/train.py — All ML Models](#srctrainpy--all-ml-models)
   - [src/evaluate.py — Honest Measurement](#srcevaluatepy--honest-measurement)
   - [src/inventory/decision.py — The Heart of the Product](#srcinventorydecisionpy--the-heart-of-the-product)
   - [src/predict.py — Production Inference](#srcpredictpy--production-inference)
   - [src/cold_start.py — New Product Forecasting](#srccold_startpy--new-product-forecasting)
   - [src/simulator.py — Virtual Retail Environment](#srcsimulatorpy--virtual-retail-environment)
   - [src/monitoring.py — Drift & Model Health](#srcmonitoringpy--drift--model-health)
   - [src/audit.py — Immutable Decision Ledger](#srcauditpy--immutable-decision-ledger)
   - [src/canonical.py — CSV Upload & Validation](#srccanonicalpy--csv-upload--validation)
7. [The API Layer — app/main.py](#7-the-api-layer--appmainpy)
8. [The Frontend — HTML, CSS, JavaScript](#8-the-frontend--html-css-javascript)
9. [Tests — All 94 Tests Explained](#9-tests--all-94-tests-explained)
10. [Research Grounding](#10-research-grounding)
11. [How to Run the Project](#11-how-to-run-the-project)
12. [Glossary (Jargon Explained Simply)](#12-glossary-jargon-explained-simply)

---

## 1. What Is StockGuard? (Plain English)

Imagine you run a small grocery store that sells 10 products: Milk, Eggs, Bread, Rice, Oil, etc.

Every morning, you must answer one critical question:

> **"What should I order today, how much, and why?"**

If you order too little → you run out → customers leave unhappy → you lose money.  
If you order too much → items expire / sit in storage → you waste money.

StockGuard answers this question using mathematics and software:

```
Your past 120 days of sales data
         +
How much stock you have right now
         +
What your supplier's rules are (minimum order, delivery time)
         +
Uncertainty in future demand
         ↓
  ┌─────────────────────────────────┐
  │         STOCKGUARD              │
  │  "Buy 60 units of Eggs today"  │
  │  "Hold — Milk is fine for 8d"  │
  │  "Review — Sugar is unusual"   │
  └────────────────┬────────────────┘
                   ↓
          HUMAN APPROVES
                   ↓
         PURCHASE ORDER CREATED
                   ↓
            AUDIT LOGGED
```

Every recommendation comes with a **5-point explanation** (why it says buy, how much, what could go wrong) and every action is logged forever. A manager can look back 6 months later and see exactly what was decided, why, and what happened.

---

## 2. The Problem It Solves

### The Hidden Problem: Sales ≠ Demand

This is the most important idea in the whole project.

When a product runs out of stock, sales go to zero — **not because people stopped wanting it, but because there was nothing to sell**.

```
Real world example:
  Day 1: 50 units on shelf → 20 units sold  (sales = real demand ✅)
  Day 2: 20 units on shelf → 20 units sold  (sales = real demand ✅)
  Day 3:  0 units on shelf →  0 units sold  (sales = 0, BUT real demand was ~20 ❌)
  Day 4:  0 units on shelf →  0 units sold  (same problem ❌)
  Day 5: 50 units restocked → 28 units sold (catch-up demand ✅)
```

If you train a machine learning model on this data without fixing it, the model will **learn that demand on Day 3 was 0** — which is wrong. It will under-forecast and you'll run out of stock again.

**StockGuard fixes this** using a technique called **Censoring-Aware Demand Recovery** (inspired by the Tobit statistical model).

### The Core Research Claim

> **Fixing the data quality problem (censored demand) improves replenishment decisions more than upgrading the ML model.**

In other words:
- **Wrong data + powerful model = bad decisions**
- **Fixed data + simple model = better decisions**

This is the hypothesis that the entire project is designed to prove (or disprove honestly).

---

## 3. System Architecture (Big Picture)

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         USER UPLOADS DATA                               │
│                    (CSV / Excel / Shopify export)                       │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │   src/canonical.py           │
                    │   Schema validation          │
                    │   Column mapping             │
                    │   Data quality report        │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │   src/data.py                │
                    │   Load CSVs                  │
                    │   Validate schemas           │
                    │   Enforce leakage rules      │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │   src/demand_recovery.py     │  ← CORE INNOVATION
                    │   Detect stockout days       │
                    │   Recover hidden demand      │
                    │   (Tobit / Analog methods)   │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │   src/features.py            │
                    │   Calendar features          │
                    │   Lag/rolling statistics     │
                    │   Price & promo signals      │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │   src/train.py               │
                    │   6 forecasting models       │
                    │   Temporal validation split  │
                    │   Model versioning           │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │   src/inventory/decision.py  │  ← THE BRAIN
                    │   Inventory position calc    │
                    │   Safety stock formula       │
                    │   MOQ + case pack rules      │
                    │   BUY / HOLD / REVIEW        │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │   src/audit.py               │
                    │   SQLite decision log        │
                    │   Purchase order creation    │
                    │   Human override tracking    │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │   app/main.py (FastAPI)      │
                    │   REST API endpoints         │
                    │   Serves dashboard HTML      │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │   Browser Dashboard          │
                    │   (index.html + app.js)      │
                    │   Actions, Charts, POs       │
                    └──────────────────────────────┘
```

---

## 4. The Full Data Flow — Step by Step

Here is what happens from raw data to a purchase order recommendation:

### Step 1: Raw Data Comes In
The store's point-of-sale system generates a CSV file like this:

```
date,       sku,    sales, opening_stock, price, promo
2024-01-01, Milk,   18,    40,            55,    0
2024-01-02, Milk,   22,    22,            55,    0
2024-01-03, Milk,   0,     0,             55,    0   ← STOCKOUT! Sales=0 but demand≠0
2024-01-04, Milk,   0,     0,             55,    0   ← STOCKOUT! Same problem
2024-01-05, Milk,   25,    50,            55,    1   ← Restocked + promo
```

### Step 2: Schema Validation (`src/canonical.py`)
StockGuard checks:
- Are all required columns present? (`date`, `sku`, `sales` are mandatory)
- Are there negative sales? (impossible — gets clipped to 0 and reported)
- Are there duplicate rows for the same date/product?
- What dates are covered? (date range report)
- Which days look like stockouts? (sales = 0 AND stock = 0)

The result is a **Data Quality Report** with warnings and errors. Nothing is silently "fixed" — every automatic correction is visible.

### Step 3: Demand Recovery (`src/demand_recovery.py`)
For stockout days (Day 3, Day 4 in the example above), we use statistics to estimate what the true demand probably was:

**Tobit Method (default):**
1. Calculate the average and standard deviation of sales on normal (non-stockout) days
2. For each stockout day, apply the Tobit formula:
   - `E[demand | stockout] = mean + std × (pdf(z) / (1 - cdf(z)))`
   - This is the "expected value of the normal distribution above the censoring threshold"
3. The result for Day 3: estimated demand = ~21 units (not 0)

**Why this matters:** Now when the model trains on this data, it sees realistic demand instead of false zeros.

### Step 4: Feature Engineering (`src/features.py`)
We create predictive signals for the ML model:

| Feature | What it means | Example |
|---------|---------------|---------|
| `lag_1` | Yesterday's (recovered) demand | 21 units |
| `lag_7` | Demand exactly 7 days ago (same weekday) | 19 units |
| `rolling_mean_7` | Average demand last 7 days | 20.3 units |
| `rolling_std_7` | How variable demand was last week | 2.1 units |
| `day_of_week` | Monday=0 ... Sunday=6 | 1 (Tuesday) |
| `is_weekend` | 1 if Saturday or Sunday | 0 |
| `price` | Current selling price | ₹55 |
| `promo` | Is there a promotion running? | 0 |

**Important leakage rule:** We never use future information. Lag features are always shifted so we only see the past, never the current day's sales.

### Step 5: Model Training (`src/train.py`)
Six different models are trained:

| Model | What it does |
|-------|-------------|
| Naïve | "Tomorrow = Yesterday" — simplest possible baseline |
| Seasonal Naïve | "Tomorrow = Same day last week" |
| Moving Average (7d) | "Tomorrow = Average of last 7 days" |
| Linear Regression | Finds a straight-line relationship between features and sales |
| Random Forest | Many decision trees voting together |
| Censoring-Aware (default) | Gradient Boosting trained on recovered demand data |

All splits are **chronological** (train on the past, test on the future). Never random shuffling — that would be cheating for time series.

### Step 6: Replenishment Decision (`src/inventory/decision.py`)
This is where the purchase recommendation is made:

```
GIVEN:
  on_hand    = 18 units (in the store right now)
  on_order   = 0  units (nothing ordered yet)
  in_transit = 0  units (nothing in delivery)
  reserved   = 0  units (none promised to customers)

STEP 1: Inventory Position
  = on_hand + on_order + in_transit - reserved
  = 18 + 0 + 0 - 0 = 18 units

STEP 2: Expected demand during lead time
  Lead time = 3 days (supplier takes 3 days to deliver)
  Daily demand (P50 forecast) = 20 units/day
  Lead-time demand = 20 × 3 = 60 units

STEP 3: Safety Stock
  (Buffer for uncertainty in demand AND in supplier delay time)
  SS = 1.645 × sqrt(LT × σ_demand² + D_avg² × σ_LT²)
  SS = 1.645 × sqrt(3 × 2.1² + 20² × 0.5²) ≈ 18 units

STEP 4: Target Stock
  = lead_time_demand + safety_stock
  = 60 + 18 = 78 units

STEP 5: Raw Shortage
  = target_stock - inventory_position
  = 78 - 18 = 60 units

STEP 6: Apply Supplier Constraints
  MOQ (minimum order qty) = 50 units
  Case pack size = 12 units
  
  base_order  = max(shortage, MOQ) = max(60, 50) = 60
  final_order = ceil(60 / 12) × 12 = 5 × 12 = 60 units

DECISION: BUY 60 units
```

### Step 7: Audit Logging (`src/audit.py`)
Every decision is written to an SQLite database:
- Decision ID: `SG-20241015-A3F7`
- What was recommended: Buy 60 units
- Inputs that led to it: inventory position, forecast, safety stock
- What the human did: APPROVED / ADJUSTED / DISMISSED
- When the PO was created

### Step 8: Dashboard & API (`app/main.py`)
The FastAPI server serves:
- The web dashboard (HTML page)
- REST API endpoints that the frontend JavaScript calls
- Results as JSON to any external system

---

## 5. Project File Structure Explained

```
StockGuard/
│
├── app/                        ← Web application layer
│   ├── main.py                 ← FastAPI server: all REST endpoints
│   ├── schemas/                ← Data types for API requests/responses
│   │   ├── decision.py         ← Action queue response types
│   │   ├── audit.py            ← Audit history response types
│   │   └── ingestion.py        ← CSV upload response types
│   ├── services/
│   │   └── decision_service.py ← Connects API to business logic
│   ├── static/
│   │   ├── app.js              ← All frontend JavaScript (vanilla, no React)
│   │   ├── style.css           ← Enterprise light-theme styling
│   │   ├── landing.css         ← Landing page styling
│   │   └── vendor/             ← Offline Chart.js (no CDN needed)
│   └── templates/
│       ├── index.html          ← Main dashboard (9 tabs)
│       └── landing.html        ← Marketing landing page
│
├── src/                        ← All business logic and ML
│   ├── data.py                 ← Load and validate CSV data
│   ├── demand_recovery.py      ← Fix censored demand (core innovation)
│   ├── baselines.py            ← Simple benchmark forecasters
│   ├── features.py             ← Create ML features from raw data
│   ├── train.py                ← Train and save all 6 models
│   ├── evaluate.py             ← Measure model performance honestly
│   ├── predict.py              ← Serve predictions via API
│   ├── cold_start.py           ← Forecast demand for new products
│   ├── simulator.py            ← Simulate 180 days of store operations
│   ├── simulate.py             ← High-level simulation runner
│   ├── monitoring.py           ← Detect when model is degrading
│   ├── audit.py                ← SQLite decision ledger
│   ├── canonical.py            ← Validate user-uploaded CSV files
│   └── inventory/
│       ├── __init__.py         ← Makes this a Python package
│       └── decision.py         ← Core inventory math (buy/hold/review)
│
├── tests/                      ← 94 automated tests
│   ├── test_data.py            ← Tests for data loading
│   ├── test_demand_recovery.py ← Tests for censoring fix
│   ├── test_baselines.py       ← Tests for simple models
│   ├── test_features.py        ← Tests for feature engineering
│   ├── test_train.py           ← Tests for ML training
│   ├── test_evaluate.py        ← Tests for metrics
│   ├── test_decision_contract.py ← Tests for inventory math
│   ├── test_decision_invariants.py ← Tests for business rules
│   ├── test_inventory_logic.py ← Tests for MOQ/case pack rules
│   ├── test_predict.py         ← Tests for prediction API
│   ├── test_simulate.py        ← Tests for simulation
│   ├── test_monitoring.py      ← Tests for drift detection
│   ├── test_audit.py           ← Tests for audit ledger
│   ├── test_canonical.py       ← Tests for CSV validation
│   ├── test_cold_start.py      ← Tests for new product forecasting
│   └── test_api.py             ← Tests for REST API endpoints
│
├── data/
│   ├── raw/
│   │   ├── observed_daily.csv  ← What a real store logs (no hidden info)
│   │   └── with_ground_truth.csv ← Includes true demand (only for evaluation)
│   └── README.md               ← Explains the data format
│
├── models/                     ← Saved trained models
│   ├── censoring_aware_v1.joblib ← Best model (trained on recovered demand)
│   ├── gradient_boost_v1.joblib  ← Standard XGBoost without recovery
│   ├── model_registry.json       ← Tracks all model versions
│   └── drift_report.json         ← Latest monitoring health report
│
├── docs/                       ← Research documentation
│   ├── RESEARCH_QUESTION.md    ← Falsifiable hypothesis and metrics
│   ├── data_contract.md        ← Exact schema rules
│   └── WHY_NOT_JUST_XGBOOST.md ← Proof that data quality > model choice
│
├── experiments/                ← Logged experiment results
│   ├── 001_baseline_vs_ml.md
│   ├── 002_censoring_recovery.md
│   └── 003_stochastic_lead_time.md
│
├── notebooks/                  ← Jupyter analysis notebooks
│   ├── 01_data_collection.ipynb
│   ├── 02_eda.ipynb            ← Exploratory data analysis
│   ├── 03_baseline.ipynb
│   └── 04_model_comparison.ipynb
│
├── pyproject.toml              ← Project configuration (Python version, dependencies)
├── requirements.txt            ← Python packages needed
├── Makefile                    ← Shortcuts (make run, make test, make train)
├── Dockerfile                  ← Container deployment instructions
└── docker-compose.yml          ← Multi-service container setup
```

---

## 6. Every Source File — Line by Line

### `src/data.py` — Data Loading & Validation

**Purpose:** Load the store's CSV data files into Python DataFrames (tables), and verify that the data is clean and correct before any model sees it.

**Key Concept: The Leakage Rule**
In machine learning, "leakage" means accidentally giving the model information about the future while training. This is like letting a student see the test answers during the exam — the model will appear to perform great in training but will fail in real life.

StockGuard enforces strict leakage rules: the model can only see **observable** information (what a store manager would know at the time of the decision).

```python
# These columns exist in the simulated data but CANNOT be used as model inputs
GROUND_TRUTH_ONLY_COLS = [
    "true_demand",   # The actual hidden demand (only known because data is simulated)
    "lost_sales",    # Units that couldn't be sold due to stockout
    "is_censored",   # 1 if the observation was during a stockout
    "demand_mean",   # The simulation's true demand parameter
]
```

**Why do these exist?** Because our training data is simulated — we know the "true" demand. But in a real store, you only see what was sold. We use `true_demand` only in evaluation (to measure how accurate we were), never in training.

```python
# These are the columns a real store POS system would generate
OBSERVED_COLS = [
    "date",          # Which day
    "store",         # Which store
    "product",       # Which product (Milk, Eggs, etc.)
    "opening_stock", # How many units at the start of the day
    "sales",         # How many units actually sold
    "closing_stock", # Units remaining at end of day (= opening_stock - sales)
    "price",         # Selling price that day
    "promo",         # 1 if there's a promotion, 0 otherwise
    "holiday",       # 1 if public holiday
    "delivery_qty",  # Units received from supplier that day
    "stockout_flag", # 1 if the store ran out of stock during the day
    "data_source",   # "simulator" or "user_canonical_import"
]
```

**Key Functions:**

`load_observed()` — Loads the observed (real-world observable) data:
1. Reads `data/raw/observed_daily.csv`
2. Checks all required columns exist
3. Ensures no negative values for sales, stock, or price
4. Ensures binary columns (promo, holiday, stockout_flag) only contain 0 or 1
5. Converts the "date" column to a proper datetime type
6. Returns a clean DataFrame (table) ready for feature engineering

`load_with_ground_truth()` — Loads data with hidden truth (for evaluation only):
1. Same as above, but also loads `true_demand` and `lost_sales`
2. Includes a special check: `true_demand >= sales` must always be true (you can't sell more than was demanded)

---

### `src/demand_recovery.py` — The Core Innovation

**Purpose:** Fix the most fundamental problem in retail ML — the fact that sales data during stockout periods is systematically wrong (always 0 or artificially low).

**The Core Insight:**
When a product is out of stock, `sales = 0`. But real demand didn't change. Customers who didn't find the product may have:
- Bought a substitute product
- Gone to a competitor
- Simply didn't buy that day

If we train a demand forecasting model on the raw sales data, it learns that "demand on stockout days was zero." This causes the model to systematically underforecast demand, leading to more stockouts — a vicious cycle.

**Three Recovery Methods:**

#### Method 1: Naive (Baseline, Wrong)
```python
latent_demand = sales  # Just use what was recorded
```
This is what most systems do. It produces bad forecasts during stockout periods.

#### Method 2: Tobit (Default, Correct)
Named after economist James Tobin's 1958 paper on censored regression.

**Mathematical intuition:** We know the real demand was "at least" as high as observed sales. We use the statistical properties of days when the store had stock to estimate what the demand probably was on stockout days.

```python
# For each stockout day:
# 1. Find the average (mu) and spread (sigma) of sales on normal days
base_mean = mean(sales on non-stockout days)  # e.g., 20 units
base_std  = std(sales on non-stockout days)   # e.g., 3 units

# 2. Apply Tobit formula (conditional expectation above censoring point)
z = (observed_sales - base_mean) / base_std    # standardized value
pdf = normal_pdf(z)                             # height of bell curve at z
cdf = normal_cdf(z)                             # area under bell curve up to z
mills_ratio = pdf / (1 - cdf)                  # the "inverse Mills ratio"

# 3. Recover estimated demand
estimated_demand = base_mean + base_std × mills_ratio
# Result: e.g., 22.3 units (higher than the 0 recorded, as expected)
```

**Why the inverse Mills ratio?** It mathematically computes: "given that demand was censored (we only saw 0 or a small number), what was the expected true demand above that threshold?" This comes from truncated normal distribution theory.

#### Method 3: Analog (Practical Fallback)
Uses a 7-day rolling median of non-stockout days to fill in stockout gaps. Simpler than Tobit but still much better than using zeros.

**The `DemandRecoveryEngine` class:**
```python
class DemandRecoveryEngine:
    def __init__(self, method="tobit"):
        # method = "naive", "tobit", or "analog"

    def fit_transform(self, df):
        # 1. Detect stockout days: opening_stock <= 0 → is_censored = 1
        # 2. For each product separately:
        #    a. Find days where we have good data (not censored)
        #    b. Calculate statistics from those good days
        #    c. Impute censored days using the chosen method
        # 3. Return dataframe with new column: latent_demand
```

The output adds a new column `latent_demand` to the data, which represents our best estimate of true consumer demand regardless of whether there was stock available.

---

### `src/baselines.py` — Benchmark Forecasters

**Purpose:** Provide simple, honest benchmark models that any ML model must beat to be considered useful.

**The philosophy:** Before claiming a machine learning model works, you must show it outperforms even the simplest possible approaches. If XGBoost barely beats "yesterday's sales," it's not adding much value.

#### `NaiveForecaster`
```python
# Training: just remember the last value
self.last_value = sales[-1]  # e.g., 18 units

# Prediction: tomorrow will be the same as today
forecast = [18, 18, 18, ...]  # for any number of days ahead
```

#### `SeasonalNaiveForecaster`
```python
# Training: remember the last `seasonality` days (default: 7)
# Prediction: tomorrow = same day last week
# Monday → previous Monday, Tuesday → previous Tuesday, etc.
```
This works surprisingly well for products with strong weekly patterns (like bread sales being highest on weekends).

#### `MovingAverageForecaster`
```python
# Training: calculate mean of last `window` days (default: 7)
mean_of_last_7_days = average(sales[-7:])

# Prediction: same value for all future days
forecast = [mean_of_last_7_days, mean_of_last_7_days, ...]
```

#### `CrostonSBAForecaster` (for intermittent demand)
Some products don't sell every day. A specialty spice might sell 0, 0, 0, 5, 0, 0, 0, 8, 0, 0 units. Regular moving averages don't work well here.

Croston's method (1972) separately tracks:
1. **Demand size:** When the product does sell, how much?
2. **Inter-arrival time:** How many days between sales events?

**SBA = Syntetos-Boylan Approximation (2005):** A bias-corrected version of Croston that prevents systematic over-forecasting.

```python
# Example: Product sells 5 units every 3 days on average
# Croston estimates:
#   demand_size = 5 units (when sales happen)
#   inter_arrival = 3 days (days between sales)
#   forecast per day = 5 / 3 = 1.67 units/day

# SBA applies a small correction factor: × (1 - α/2)
# to remove statistical bias in the estimate
```

---

### `src/features.py` — Feature Engineering

**Purpose:** Transform raw time-series data into a table of numeric values (a "feature matrix") that a machine learning model can learn from.

**Key concept:** Features are inputs to the model. Good features capture patterns that predict demand. Bad features (especially ones that "leak" future information) make the model appear good during testing but fail in production.

**All 15 features produced:**

```python
FEATURE_COLS = [
    # ── Calendar features (time-of-week patterns) ──
    "day_of_week",    # 0=Monday ... 6=Sunday (bread sells more on weekends)
    "month",          # 1=January ... 12=December (ice cream in summer)
    "is_weekend",     # 1 if Saturday or Sunday, else 0
    "is_holiday",     # 1 if public holiday, else 0

    # ── Product signals (known before the day starts) ──
    "price",          # Current selling price (higher price → lower demand)
    "promo",          # 1 if promotion active (e.g., 20% off → higher demand)
    "opening_stock",  # Units on shelf at start of day

    # ── Lag features (past sales, shifted by ≥1 day) ──
    "lag_1",          # Sales yesterday (strong predictor)
    "lag_7",          # Sales exactly 7 days ago (same day of week)

    # ── Rolling statistics (smoothed history) ──
    "rolling_mean_7",  # Average sales over last 7 days
    "rolling_mean_14", # Average sales over last 14 days (longer trend)
    "rolling_std_7",   # How much sales varied last 7 days (uncertainty)
    "rolling_min_7",   # Lowest sales day in last week
    "rolling_max_7",   # Highest sales day in last week
]
```

**Why lag and rolling features are computed carefully:**
```python
# WRONG (data leakage — uses today's sales to predict today's sales):
df["lag_1"] = df.groupby("product")["sales"].shift(0)  # ← WRONG

# CORRECT (only uses yesterday's data):
df["lag_1"] = df.groupby("product")["sales"].shift(1)  # ← CORRECT

# For rolling mean: shift first, then roll
df["rolling_mean_7"] = (
    df.groupby("product")["sales"]
    .shift(1)           # ← exclude today
    .rolling(7)         # ← look at 7 days of past data
    .mean()             # ← average them
)
```

**The leakage guard function:**
```python
def _leakage_guard(df):
    """Crash immediately if any forbidden column appears in the feature matrix."""
    FORBIDDEN = ["true_demand", "lost_sales", "is_censored", "demand_mean", "closing_stock"]
    for col in FORBIDDEN:
        if col in df.columns:
            raise ValueError(f"LEAKAGE: '{col}' must never appear as a model feature!")
```

This function runs every time features are built — it acts as a safety net to catch accidental leakage during development.

---

### `src/train.py` — All ML Models

**Purpose:** Define, train, evaluate, save, and load all forecasting models.

**Temporal Split (most important concept):**
```python
def temporal_split(df, train_frac=0.70, val_frac=0.10):
    """
    Split by date, NEVER by random.
    
    Example with 100 days of data:
    ├── Days 1–70:  TRAIN   (model learns patterns here)
    ├── Days 71–80: VAL     (tune parameters here)
    └── Days 81–100: TEST   (final honest evaluation here — only look once!)
    
    ALL products share the same date boundaries.
    Never use train_test_split(shuffle=True) for time series!
    """
```

**Why chronological split?** In the real world, you always predict the future based on the past. If you randomly mix future and past data during training ("random split"), the model accidentally learns from future patterns — producing optimistic but fake performance numbers.

**The 6 Model Classes:**

#### `NaiveForecast` and `MovingAverageForecast`
Simple baseline models (same as in baselines.py) but wrapped in the standard model interface for consistency.

#### `LinearRegressionModel`
```python
from sklearn.linear_model import LinearRegression
# Fits a linear equation: demand = a×lag_1 + b×price + c×promo + ...
# Fast to train. Good baseline for linear relationships.
```

#### `RandomForestModel`
```python
from sklearn.ensemble import RandomForestRegressor
# Creates 100 decision trees, each trained on a random subset of data
# Final prediction = average of all 100 trees
# More powerful than linear regression, handles non-linear patterns
```

#### `GradientBoostingModel` (XGBoost)
```python
from xgboost import XGBRegressor
# Creates trees one at a time, each correcting the errors of the previous
# Very powerful for tabular data (state-of-the-art in Kaggle competitions)
# Used as the "complex model" in the research comparison
```

#### `CensoringAwareModel` (The Differentiator)
```python
# Same as GradientBoostingModel BUT:
# Trained on `latent_demand` (the Tobit-recovered demand)
# instead of raw `sales` data
# This is the "simple model + fixed data" vs "complex model + raw data" comparison
```

**Model Versioning:**
Every time you save a model, it gets a version number:
```
models/censoring_aware_v1.joblib  ← first version
models/censoring_aware_v2.joblib  ← retrained next week
models/censoring_aware_v3.joblib  ← retrained after new data
```
A `model_registry.json` file tracks which version is current, when it was trained, and what metrics it achieved.

#### `StockoutClassifier`
A separate binary classifier that predicts:
- "Will this product run out of stock in the next 3 days? Yes/No (with probability)"

Uses XGBClassifier trained on the same features but with a binary target (1 if stockout happened within 3 days, 0 otherwise).

---

### `src/evaluate.py` — Honest Measurement

**Purpose:** Measure how good the forecasts really are using multiple metrics, including the important walk-forward cross-validation.

**Metrics implemented:**

```python
def mae(actual, predicted):
    """Mean Absolute Error: average of |actual - predicted|
    Example: if actual=[10,20,15] and predicted=[12,18,14]
    errors = [2, 2, 1] → MAE = 5/3 ≈ 1.67 units
    Interpretation: on average, we're off by 1.67 units per day"""

def rmse(actual, predicted):
    """Root Mean Squared Error: sqrt(mean of (actual - predicted)²)
    Penalizes large errors more than small ones
    Example: error of 10 contributes 100 to the sum, error of 1 contributes 1"""

def wape(actual, predicted):
    """Weighted Absolute Percentage Error (industry standard)
    = sum(|actual - predicted|) / sum(actual)
    Better than MAPE for retail because it handles near-zero values
    Lower is better. 27.6% means predictions are off by ~27.6% on average"""

def bias(actual, predicted):
    """Systematic over- or under-forecasting
    = mean(predicted - actual)
    Positive bias = we over-forecast (order too much)
    Negative bias = we under-forecast (order too little)
    Should be close to 0 for a well-calibrated model"""
```

**Walk-Forward Cross-Validation:**
```python
def walk_forward_cv(df, model_factory, n_folds=5, test_days=7):
    """
    More honest than a single train/test split.
    
    Fold 1: Train on Days 1-63, Test on Days 64-70
    Fold 2: Train on Days 1-56, Test on Days 57-63
    Fold 3: Train on Days 1-49, Test on Days 50-56
    Fold 4: Train on Days 1-42, Test on Days 43-49
    Fold 5: Train on Days 1-35, Test on Days 36-42
    
    Report mean and std of metrics across all folds.
    
    Why is this better? It tests the model in multiple different "futures"
    and shows whether performance is consistent or variable.
    """
```

**Pinball Loss (for probabilistic forecasts):**
```python
def pinball_loss(actual, predicted_quantile, alpha):
    """Measures the quality of probabilistic forecasts.
    
    For alpha=0.9 (P90 forecast):
    - If actual > predicted: penalty = 0.9 × (actual - predicted)   ← underestimated
    - If actual < predicted: penalty = 0.1 × (predicted - actual)   ← overestimated
    
    The asymmetry makes sense: at 90th percentile, you care 9× more about
    under-estimating than over-estimating (you need enough stock!)
    """

def interval_coverage(actual, lower, upper):
    """For a P10–P90 forecast interval, what fraction of actual values
    fall within [P10, P90]?
    
    Target: ~80% (that's what "80% prediction interval" means)
    If you get 95%, your uncertainty bounds are too wide (too conservative)
    If you get 60%, your uncertainty bounds are too tight (overconfident)
    """
```

---

### `src/inventory/decision.py` — The Heart of the Product

**Purpose:** The single most important file. Pure mathematics. Zero machine learning. Zero database. Zero API. Just: given a forecast and current inventory state, compute the optimal order quantity with full mathematical transparency.

**Why is this separate from the ML code?** Because the ordering logic is deterministic (always gives the same answer for the same inputs) and must be testable and auditable independently of ML.

#### `InventoryState` — A Snapshot of Stock Reality

```python
@dataclass(frozen=True)  # frozen=True means it cannot be changed after creation
class InventoryState:
    sku: str              # Which product? "Milk", "Eggs", etc.
    on_hand: int          # Units physically in the store right now
    on_order: int = 0     # Units ordered but not yet shipped
    in_transit: int = 0   # Units shipped, currently in delivery truck
    reserved: int = 0     # Units promised to specific customers
    lead_time_days: float = 3.0  # How long supplier takes to deliver
    lead_time_std: float = 0.5   # How much the lead time varies (uncertainty)
    moq: int = 1          # Minimum Order Quantity (supplier's rule)
    pack_size: int = 1    # Must order in multiples of this (case packs)
    unit_cost: float = 0.0    # What we pay the supplier per unit
    unit_price: float = 0.0   # What we sell it for

    @property
    def inventory_position(self):
        """The fundamental supply chain equation.
        
        We don't just count what's on the shelf.
        We count everything that will be available when the next delivery arrives.
        
        on_hand:   40 units on shelf
        on_order:  20 units coming (ordered yesterday)
        in_transit: 0 units (nothing shipped yet)
        reserved:   5 units (promised to a customer)
        
        inventory_position = 40 + 20 + 0 - 5 = 55 units
        
        This is the right number to compare against "how much will we need?"
        """
        return self.on_hand + self.on_order + self.in_transit - self.reserved
```

**All validation happens in `__post_init__`:**
```python
def __post_init__(self):
    if self.on_hand < 0:
        raise ValueError(...)  # Can't have -5 units on shelf
    if self.moq < 1:
        raise ValueError(...)  # Can't order less than 1 unit
    if self.lead_time_days <= 0:
        raise ValueError(...)  # Can't have negative delivery time
```

#### `DemandForecast` — What We Expect to Sell

```python
@dataclass(frozen=True)
class DemandForecast:
    p10: float  # P10: 10% chance demand is below this (lower bound)
    p50: float  # P50: 50% chance demand is below this (median, "best guess")
    p90: float  # P90: 90% chance demand is below this (upper bound for planning)
    daily_run_rate: float  # Units per day (point estimate)
    daily_std: float       # How much daily demand varies

    def __post_init__(self):
        # Enforce quantile ordering: P10 ≤ P50 ≤ P90
        # If P90 < P50, something went very wrong in the forecast
        if not (self.p10 <= self.p50 <= self.p90):
            raise ValueError("Quantile monotonicity violated!")
```

#### `DecisionContract` — The Auditable Result

```python
@dataclass(frozen=True)
class DecisionContract:
    sku: str
    action: ActionType                    # BUY, HOLD, or REVIEW
    recommended_order: int                # Units to order (0 if HOLD)
    raw_shortage: int                     # How many units we're short
    inventory_position: int               # Total effective stock
    target_stock: int                     # What we need to reach
    safety_stock: int                     # Buffer for uncertainty
    expected_lead_time_demand: float      # Demand during delivery period
    runway_days: float                    # Days until we run out
    stockout_probability_pct: float       # 0-100% chance of running out
    financial_exposure_cost: float        # ₹ at risk if we don't order
    holding_cost_penalty: float           # ₹ cost of holding excess stock
    constraints_applied: dict             # What MOQ/pack rules were applied
    reasoning_chain: list[str]            # Human-readable explanation list
```

**This structure means every recommendation can be explained:**
```
Decision ID: SG-20241015-A3F7
SKU: Eggs
Action: BUY

Reasoning:
  1. Expected demand during 3-day lead time: 60 units (P50=59.4, P90=72.1)
  2. Inventory position: 18 units (18 on-hand + 0 on-order + 0 in-transit - 0 reserved)
  3. Safety buffer of 18 units required for 95% service level with ±0.5d supplier delay
  4. Raw shortage of 60 units elevated to satisfy supplier MOQ of 50 units
  5. Final approved order quantity: 60 units
```

#### `DecisionEngine.compute_stochastic_safety_stock()` — The Safety Buffer Formula

```python
@staticmethod
def compute_stochastic_safety_stock(
    lead_time_mean,   # Average supplier delivery time (e.g., 3 days)
    lead_time_std,    # How much delivery time varies (e.g., ±0.5 days)
    demand_mean,      # Average daily demand (e.g., 20 units)
    demand_std,       # How much daily demand varies (e.g., 3 units)
    service_factor_z = 1.645  # Z-score for 95% service level
):
    """
    Standard supply chain formula for stochastic (uncertain) environments.
    
    Safety Stock = z × sqrt(LT_avg × σ_demand² + d_avg² × σ_LT²)
    
    Two sources of uncertainty:
    1. Demand uncertainty:  LT_avg × σ_demand²
       "Even if the supplier delivers exactly on time, demand might spike"
    2. Lead time uncertainty: d_avg² × σ_LT²
       "Even if demand is predictable, the supplier might be late"
    
    When lead_time_std = 0 (deterministic delivery):
    SS = z × sqrt(LT × σ_demand²) = z × sqrt(LT) × σ_demand
    (the classic formula)
    
    Why z = 1.645?
    From the normal distribution: P(demand ≤ mean + 1.645σ) = 95%
    This means 95% of the time, our safety stock is enough.
    The remaining 5% of the time, we may face a stockout.
    This is called "95% cycle service level."
    """
    variance = (lead_time_mean * demand_std**2) + (demand_mean**2 * lead_time_std**2)
    return max(0, int(math.ceil(service_factor_z * math.sqrt(variance))))
```

#### `DecisionEngine.evaluate()` — The Main Decision Logic

```python
@classmethod
def evaluate(cls, state: InventoryState, forecast: DemandForecast) -> DecisionContract:
    """
    Step 1: Calculate current inventory position
      inv_pos = on_hand + on_order + in_transit - reserved
    
    Step 2: Calculate expected demand during lead time
      ltd_p50 = daily_run_rate × lead_time_days
    
    Step 3: Calculate safety stock (stochastic formula above)
      ss = z × sqrt(LT × σd² + d̄² × σLT²)
    
    Step 4: Calculate target stock level
      target = ceil(ltd_p50 + ss)
    
    Step 5: Calculate raw shortage
      shortage = target - inv_pos
    
    Step 6a: If shortage <= 0 → HOLD
      Stock is sufficient. Calculate runway (days until empty).
    
    Step 6b: If shortage > 0 → BUY
      Apply supplier constraints:
      base_order  = max(shortage, MOQ)     ← must meet minimum order qty
      final_order = ceil(base_order / pack_size) × pack_size   ← round up to case pack
    
    Step 7: Calculate financial exposure (if no order is placed)
      financial_exposure = max(unfulfilled_units) × unit_margin
    
    Step 8: Return DecisionContract with full audit trail
    """
```

---

### `src/predict.py` — Production Inference

**Purpose:** When the dashboard asks "what should I order for Milk with 24 units on hand?", this file:
1. Validates the input
2. Loads the appropriate model from disk
3. Builds features for the current state
4. Runs the model to get a demand forecast
5. Passes that forecast to the decision engine
6. Returns a complete structured response

**Request structure:**
```python
@dataclass
class PredictionRequest:
    product: str           # "Milk", "Eggs", etc.
    current_inventory: int # How many units on hand right now
    price: float           # Current selling price
    promo: int             # 0 or 1 (is there a promotion?)
    model_name: str = "censoring_aware"  # Which model to use
    lead_time_days: int = 2              # Supplier delivery time
    on_order: int = 0                    # Already ordered units
    reserved: int = 0                    # Customer commitments
    moq: int = 1                         # Minimum order quantity
    case_pack_size: int = 1              # Case pack multiple
```

**Input validation (before touching any ML):**
```python
def _validate_request(req, known_products):
    errors = []
    if req.current_inventory < 0:
        errors.append("inventory cannot be negative")
    if req.price <= 0:
        errors.append("price must be positive")
    if req.promo not in (0, 1):
        errors.append("promo must be 0 or 1")
    if req.product not in known_products:
        errors.append(f"Unknown product: {req.product}")
    if errors:
        raise ValueError(" | ".join(errors))  # Fail clearly, never silently
```

**Risk labeling:**
```python
def _compute_risk_label(risk: float) -> str:
    """Convert probability to human label"""
    if risk >= 0.70: return "HIGH"    # 70%+ chance of stockout
    if risk >= 0.40: return "MEDIUM"  # 40-70% chance
    return "LOW"                       # Under 40%
```

**Order calculation (simplified version used for quick predictions):**
```python
def _compute_recommended_order(forecast_demand, current_inventory, lead_time_days, moq=1, case_pack_size=1):
    lead_time_demand = forecast_demand × lead_time_days
    sigma_d = max(1.0, forecast_demand × 0.30)   # 30% of mean as uncertainty estimate
    safety_stock = z × sqrt(lead_time_days) × sigma_d
    safety_stock = max(safety_stock, forecast_demand × 1.5)  # At least 1.5 days buffer
    
    raw_order = ceil(lead_time_demand + safety_stock - current_inventory)
    raw_order = max(0, raw_order)  # Never negative
    
    if raw_order > 0:
        if case_pack_size > 1:
            raw_order = ceil(raw_order / case_pack_size) × case_pack_size  # round up
        raw_order = max(raw_order, moq)  # Meet minimum order
    
    return raw_order
```

**Response structure:**
```python
@dataclass
class PredictionResponse:
    product: str
    forecast_demand: float      # Units per day prediction
    stockout_risk: float        # 0.0 to 1.0
    stockout_risk_label: str    # "LOW", "MEDIUM", or "HIGH"
    recommended_order: int      # Units to order now
    days_until_stockout: float  # Estimated days until empty
    model_name: str             # Which model produced this
    model_version: str          # Which version (v1, v2, v3...)
    explanation: dict           # Full breakdown for the UI drawer
    history: dict               # Last 30 days for the chart
    financial_impact: dict      # ₹ holding cost vs lost sales comparison
    substitution_alert: dict    # "If Milk runs out, Yogurt demand may spike"
```

---

### `src/cold_start.py` — New Product Forecasting

**Purpose:** When you add a brand new product to your store (say, "Almond Milk 1L"), you have zero sales history. Normal ML models can't forecast demand because they have no data to learn from.

**Solution: Analog Matching with Gower Distance**

Find existing products in the catalog that are most similar to the new product, then borrow their historical demand patterns.

**Step 1: Attribute Encoding**
Every product is described by attributes:
```python
# New product attributes
new_product = {
    "category": "Dairy",
    "price": 65.0,
    "pack_size": 1,
    "is_perishable": 1,     # expires quickly
    "shelf_life_days": 7,
    "supplier_lead_time": 2,
}

# Existing products in catalog (Milk, Eggs, Bread, Yogurt, Biscuits, etc.)
CATALOG_METADATA = {
    "Milk": {"category": "Dairy", "price": 55, "is_perishable": 1, ...},
    "Yogurt": {"category": "Dairy", "price": 45, "is_perishable": 1, ...},
    "Eggs": {"category": "Dairy & Eggs", "price": 72, "is_perishable": 1, ...},
    ...
}
```

**Step 2: Gower Distance**
Gower distance (1971) measures similarity between items that have both numeric and categorical attributes.

For numeric attributes (price, shelf_life):
```
distance = |new_value - catalog_value| / range_of_all_values
Example: |65 - 55| / (140 - 30) = 10/110 ≈ 0.09
```

For categorical attributes (category, brand):
```
distance = 0 if same category, 1 if different
"Dairy" vs "Dairy" → 0 (identical)
"Dairy" vs "Snacks" → 1 (completely different)
```

Final Gower similarity = 1 - weighted_average_distance

**Step 3: Borrow Demand Distribution**
Find top-3 most similar existing products:
```
1. Yogurt    (similarity: 0.94) ← most similar
2. Milk      (similarity: 0.87)
3. Eggs      (similarity: 0.71)
```

Look at their historical demand on launch week. Calculate:
```
P10 = 10th percentile of combined launch demand → e.g., 8 units/day
P50 = 50th percentile → e.g., 14 units/day
P80 = 80th percentile → e.g., 18 units/day
P90 = 90th percentile → e.g., 22 units/day
```

**Step 4: Confidence Guard**
```python
if max_similarity < 0.60:
    # No good analog exists — refuse to forecast
    return {
        "confidence": "LOW",
        "action": "ABSTAIN",
        "recommendation": "Start with a small pilot batch (7-14 days) and collect actual demand data"
    }
```

**Why refuse?** Giving a confident-sounding forecast when the data doesn't support it is worse than admitting uncertainty. A pharmacy stocking a new drug shouldn't order 1000 units based on a similarity score of 0.3.

---

### `src/simulator.py` — Virtual Retail Environment

**Purpose:** Generate realistic synthetic retail data for testing. Since we're building a system to handle stockouts, we need data that actually has stockouts — and we need to know what "true demand" was during those stockouts (which real store data doesn't have).

**What the simulator does:**
1. Creates 10 FMCG (Fast Moving Consumer Goods) products with realistic demand patterns
2. Runs a virtual 180-day store with realistic inventory management
3. Generates sales data WITH the true hidden demand recorded (for evaluation purposes only)
4. Writes two CSVs: `observed_daily.csv` (what a store would record) and `with_ground_truth.csv` (with true demand)

**Stochastic Lead Time (key feature):**
```python
def simulate_product(lead_time_days=2, lead_time_std=0.5, ...):
    """
    lead_time_std = 0.5 means:
    - Sometimes supplier arrives in 1.5 days (early)
    - Usually arrives in 2 days
    - Sometimes arrives in 2.5 days (late)
    
    For each order placed:
    actual_lt = max(1, round(normal(lead_time_days, lead_time_std)))
    arrival_day = order_day + actual_lt
    
    This creates realistic variability. Fixed 2-day lead time is unrealistic.
    Real suppliers sometimes get stuck in traffic, customs, etc.
    """
```

**Stochastic Safety Stock Formula (updated for lead time uncertainty):**
```python
# OLD (wrong for variable lead time):
safety_stock = 1.645 × sqrt(LT) × sigma_demand

# NEW (correct — accounts for both demand AND lead time uncertainty):
safety_stock = 1.645 × sqrt(LT × sigma_demand² + d_avg² × sigma_LT²)
```

---

### `src/monitoring.py` — Drift & Model Health

**Purpose:** Detect when the world has changed and the model is no longer accurate.

**The Problem:** A model trained in January may perform well in January but poorly in July (summer demand for ice cream is different from winter). "Model drift" is when the real-world patterns change but the model doesn't know.

**Three Types of Drift Detected:**

#### 1. Feature Drift (Continuous Variables) — PSI + KS Test
**Population Stability Index (PSI):**
```
PSI = sum over buckets of:
  (actual_% - expected_%) × ln(actual_% / expected_%)

Interpretation:
PSI < 0.10  → No drift    (HEALTHY)
PSI 0.10–0.25 → Minor shift  (MONITOR)
PSI > 0.25  → Major shift  (RETRAIN!)
```

**Kolmogorov-Smirnov (KS) Test:**
Statistical test asking: "Are these two distributions the same?"
Returns a p-value: if p < 0.05, the distributions are significantly different.

#### 2. Feature Drift (Binary Variables) — Wilson Confidence Interval
For features like `promo` (0 or 1):
```
Compare: Was promo active 30% of the time in training?
         Is promo active 55% of the time now?

If the confidence intervals don't overlap → drift detected
```

#### 3. Feature Drift (Categorical Variables) — Jensen-Shannon Divergence
For features like `day_of_week`:
```
JSD measures how different two probability distributions are.
Range: 0 (identical) to 1 (completely different)
JSD > 0.15 → DRIFT WARNING
JSD > 0.30 → DRIFT CRITICAL
```

**Decision Flow:**
```
Feature drift detected?
├── YES → Check performance metrics (WAPE, bias)
│         ├── WAPE worsened significantly → RETRAIN
│         ├── WAPE stable → MONITOR (maybe it's just seasonal)
│         └── WAPE improved → No action needed
└── NO  → Check business metrics (stockout rate, fill rate)
          └── Business KPIs declining → Investigate
```

**Why not just "PSI > 0.25 → RETRAIN"?**
That's too simplistic. Feature distributions can shift seasonally (summer vs. winter) without harming model performance. We need to check whether performance actually degraded before triggering expensive retraining.

---

### `src/audit.py` — Immutable Decision Ledger

**Purpose:** Create a permanent, tamper-resistant record of every inventory decision ever made.

**Why is this critical?**
1. **Compliance:** Regulated industries require proof of decision rationale
2. **Post-mortems:** "Why did we run out of Milk on Oct 15?" → Look up the decision log
3. **Model improvement:** Track when human operators override recommendations and why
4. **Trust building:** Users trust systems that can explain their past decisions

**SQLite Database Schema:**

```sql
-- Table 1: Every recommendation the system made
CREATE TABLE decisions (
    decision_id TEXT PRIMARY KEY,     -- "SG-20241015-A3F7"
    created_at TEXT NOT NULL,         -- "2024-10-15T09:32:14"
    sku TEXT NOT NULL,                -- "Milk"
    forecast_p50 REAL NOT NULL,       -- 20.3 units/day
    forecast_p90 REAL NOT NULL,       -- 26.1 units/day
    inventory_position INTEGER NOT NULL, -- 18 units
    recommended_order INTEGER NOT NULL,  -- 60 units
    action_status TEXT NOT NULL,      -- "PENDING", "APPROVED", "ADJUSTED", "DISMISSED"
    approved_order INTEGER,           -- What operator actually ordered (if different)
    reason TEXT,                      -- System reasoning text
    model_used TEXT,                  -- "censoring_aware_v2"
    user_notes TEXT                   -- "Promotion starts next week, ordered extra"
)

-- Table 2: Every purchase order created
CREATE TABLE purchase_orders (
    po_number TEXT PRIMARY KEY,       -- "PO-20241015-001"
    created_at TEXT NOT NULL,
    sku TEXT NOT NULL,
    ordered_units INTEGER NOT NULL,
    supplier TEXT,                    -- "FreshFarm Foods"
    status TEXT NOT NULL,             -- "DRAFT" → "APPROVED" → "IN_TRANSIT" → "RECEIVED"
    unit_price REAL,                  -- Cost per unit (₹)
    total_cost REAL,                  -- Total order value (₹)
    expected_delivery_date TEXT       -- "2024-10-18"
)
```

**Decision ID format:**
```
SG-20241015-A3F7
│  │         └── 4-character random hex (unique)
│  └────────────── YYYYMMDD date
└───────────────── StockGuard prefix
```

**Functions:**
```python
log_recommendation(sku, forecast_p50, forecast_p90, inventory_position, recommended_order, reason)
    → Returns decision_id (e.g., "SG-20241015-A3F7")

record_action(decision_id, action, approved_units=None, user_notes="")
    → Updates the decision record with human action
    → If action=APPROVED, creates a purchase order record

get_audit_history(limit=50)
    → Returns last 50 decisions in reverse chronological order

get_purchase_orders(limit=50)
    → Returns all purchase orders
```

---

### `src/canonical.py` — CSV Upload & Validation

**Purpose:** Allow any user with any CSV format to upload their store data and have it validated and mapped to StockGuard's internal schema.

**The Problem:** Different stores use different column names:
- Shopify calls it "Quantity"
- WooCommerce calls it "qty"
- Custom ERPs might call it "units_sold" or "SalesQty"

StockGuard must handle all of these gracefully.

**Auto-column mapping using aliases:**
```python
CANONICAL_FIELDS = {
    "sales": {
        "required": True,
        "aliases": [
            "sales", "quantity", "qty", "units_sold", "demand",
            "qty_sold", "volume", "sold_units", "quantity_sold"
        ]
    },
    "date": {
        "required": True,
        "aliases": [
            "date", "order_date", "invoicedate", "trans_date",
            "day", "timestamp", "sale_date", "created_at"
        ]
    },
    ...
}
```

When a user uploads a CSV with column "qty_sold", the system automatically detects this maps to "sales".

**Validation steps:**
1. Detect column headers
2. Auto-match to canonical fields
3. Parse dates (handles multiple formats)
4. Clip negative sales to 0 (returns/refunds)
5. Detect duplicates and aggregate by sum
6. Detect stockout days (closing_stock = 0)
7. Report: total rows, unique SKUs, date range, warnings, errors

**Crucially: Transparency over Silence**
```python
# WRONG approach (silent correction):
df["sales"] = df["sales"].clip(lower=0)  # Just quietly fix it

# StockGuard's approach (transparent correction):
if negative_count > 0:
    warnings.append(
        f"Found {negative_count} negative sales rows (returns/refunds). "
        f"Clipped to 0 for demand estimation."  # ← User sees this
    )
    df["sales"] = df["sales"].clip(lower=0)
```

---

## 7. The API Layer — `app/main.py`

**Purpose:** FastAPI web server that connects the frontend (browser) to the backend (Python business logic).

**What is FastAPI?** A Python framework for building APIs. When your browser visits `http://127.0.0.1:8000/api/v1/actions`, FastAPI runs a Python function and sends the result back as JSON.

**All API Endpoints:**

| Method | URL | What it does |
|--------|-----|-------------|
| GET | `/` | Returns the landing page HTML |
| GET | `/dashboard` | Returns the main app HTML |
| GET | `/api/v1/products` | List all 10 products with stats |
| POST | `/api/v1/predict` | Run demand forecast for one SKU |
| POST | `/api/v1/cold-start` | Forecast new product demand |
| GET | `/api/v1/store/overview` | All SKUs with risk classification |
| GET | `/api/v1/actions` | Prioritized action queue (BUY/HOLD/REVIEW) |
| POST | `/api/v1/actions/execute` | Record APPROVED/ADJUSTED/DISMISSED |
| GET | `/api/v1/simulation-results` | Policy comparison table |
| GET | `/api/v1/drift` | Model health telemetry |
| GET | `/api/v1/audit/history` | Past decisions from SQLite |
| POST | `/api/v1/upload/preview` | Parse CSV headers and suggest mapping |
| POST | `/api/v1/upload/validate-and-ingest` | Full CSV validation and import |
| POST | `/api/v1/store/load-sample` | Reset to demo data |
| POST | `/api/v1/what-if` | What-if scenario simulation |

**Example endpoint implementation:**
```python
@app.post("/api/v1/predict")
def predict(payload: PredictPayload) -> dict:
    """
    1. Validate the payload (FastAPI does this automatically with Pydantic)
    2. Call run_predict() from src/predict.py
    3. Return the PredictionResponse as JSON
    """
    try:
        req = PredictionRequest(
            product=payload.product,
            current_inventory=payload.current_inventory,
            ...
        )
        result = run_predict(req, models_dir=MODELS_DIR)
        return {
            "product": result.product,
            "forecast_demand": result.forecast_demand,
            "recommended_order": result.recommended_order,
            ...
        }
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))  # User error
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))  # Server error
```

**Typed Request/Response (Pydantic):**
```python
class PredictPayload(BaseModel):
    product: str = Field(..., example="Milk")
    current_inventory: int = Field(..., ge=0)  # ge=0 means >= 0
    price: float = Field(..., gt=0.0)           # gt=0 means > 0
    promo: int = Field(0, ge=0, le=1)           # 0 or 1
    moq: int = Field(1, ge=1)                   # minimum 1
```

Pydantic automatically validates this before your function runs. If the user sends `price: -5`, the API immediately returns a 422 error with a clear message — before any business logic runs.

---

## 8. The Frontend — HTML, CSS, JavaScript

**Philosophy: Zero External Dependencies at Runtime**
- No React, no Vue, no Angular
- No CDN dependencies (Chart.js is bundled locally in `app/static/vendor/`)
- Runs completely offline

**`app/templates/index.html` — The 9-Tab Dashboard**

| Tab | Purpose |
|-----|---------|
| Overview | Executive summary: inventory value, stockout exposure, service level |
| Actions | Priority queue of decisions to make today |
| Products (SKU Deep-Dive) | Single-product forecast with chart |
| Purchase Orders | Approved POs and audit ledger |
| Suppliers | Supplier directory with lead times and reliability |
| Data & Import | Upload CSV, view schema, reset to demo data |
| Policy Lab | Compare 4 replenishment policies side by side |
| Model Health | Drift telemetry for all features |
| New SKU Studio | Cold-start tool for new products |

**`app/static/app.js` — All JavaScript (~2000 lines)**

Key functions:
```javascript
async function onLoad() {
    // Called when page loads
    // Fetches all data from the API in parallel (faster than sequential)
    await Promise.allSettled([
        loadProducts(),           // GET /api/v1/products
        loadSimulationResults(),  // GET /api/v1/simulation-results
        loadStoreStatus(),        // GET /api/v1/store/overview
        loadDriftData(),          // GET /api/v1/drift
    ]);
    populateOverviewTab();        // Fill the executive summary
}

function switchTab(tabName) {
    // Show the right pane, hide all others
    // Update which nav button is highlighted
    // Load data for the tab if not already loaded
}

async function approveAction(decisionId, units, unitPrice) {
    // POST /api/v1/actions/execute with action="APPROVED"
    // Creates purchase order in SQLite
    // Reloads the action queue (removes the approved item)
    // Shows a confirmation toast message
}

function openWhyDrawer(decisionId) {
    // Find the action in the cached data
    // Fill in the 5-point reasoning panel
    // Show the right-side drawer
}

function renderActionQueue(actions) {
    // Draws the priority table of all decisions
    // Sorted by: Critical first, then Warning, then Healthy
    // Each row: [checkbox] [SKU name] [status] [runway] [recommendation] [impact] [Approve/Why buttons]
}
```

**`app/static/style.css` — Enterprise Light Theme**
Clean white background, slate borders, professional typography. Deliberately avoids:
- Neon/glow effects
- Gradients
- Cyberpunk aesthetics
- Emojis as primary UI elements
- "98% accuracy" marketing claims

---

## 9. Tests — All 94 Tests Explained

All tests live in the `tests/` folder and run with:
```bash
pytest tests/ -v
```

**Test Categories:**

#### `test_decision_contract.py` — Invariant Tests for the Core Math
6 tests that verify the fundamental supply chain equations can never be violated:
1. Quantile monotonicity: P10 ≤ P50 ≤ P90 always
2. In-transit stock prevents duplicate ordering
3. MOQ enforcement: final order always ≥ MOQ when order > 0
4. Case pack: final order always a multiple of pack_size
5. Negative inventory position: handled gracefully
6. Zero demand: still produces valid decision (HOLD)

#### `test_inventory_logic.py` — MOQ and Case Pack
6 tests:
1. MOQ enforced when order is positive
2. MOQ not applied when order is zero (enough stock)
3. Default MOQ=1 preserves backward compatibility
4. Case pack rounding: order is always multiple of pack_size
5. Both MOQ and case pack applied together
6. Order is never negative

#### `test_demand_recovery.py` — Censoring Fix
3 tests:
1. Naive method: output equals input sales
2. Tobit method: stockout days get higher estimates than raw sales
3. Analog method: fills stockout days with rolling median

#### `test_baselines.py` — Benchmark Models
6 tests verifying each baseline model produces:
1. Correct output shape (right number of predictions)
2. Non-negative predictions
3. Correct seasonal pattern for SeasonalNaive
4. Correct window for MovingAverage
5. Croston handles intermittent series (many zeros)
6. SBA is slightly different from Croston (bias correction)

#### `test_features.py` — Feature Engineering
5 tests:
1. All 15 expected features are present in output
2. No forbidden columns appear (leakage guard works)
3. Lag features are actually shifted (not current day)
4. Rolling features use past data only
5. Feature matrix has correct number of rows

#### `test_evaluate.py` — Metrics
5 tests:
1. WAPE of perfect forecast = 0
2. MAE of perfect forecast = 0
3. Bias of zero bias = 0
4. Walk-forward CV returns correct number of folds
5. Pinball loss at alpha=0.5 equals 0.5 × MAE

#### `test_simulate.py` — Simulation (19 tests)
Comprehensive tests for the virtual retail environment:
- Stockout detection works
- Safety stock formula with stochastic lead time
- Orders respect MOQ and case pack
- Stochastic lead time creates variation
- Audit trail records all events

#### `test_api.py` — API Endpoints (14 tests)
Integration tests that actually call the running API:
1. GET /products returns valid JSON
2. POST /predict with valid input returns forecast
3. POST /predict with negative inventory returns 422
4. GET /store/overview returns all SKUs
5. GET /actions returns decision queue
6. POST /actions/execute records action
7. GET /audit/history returns decisions
8. POST /upload/preview parses CSV headers
9. POST /cold-start returns analog match

#### `test_audit.py` — Audit Ledger (2 tests)
1. Recommendation gets logged with unique decision ID
2. Action (APPROVED) creates purchase order record

#### `test_monitoring.py` — Drift Detection (3 tests)
1. PSI of identical distributions = 0
2. JSD of identical distributions = 0
3. Drift detected when distributions clearly differ

---

## 10. Research Grounding

### The Falsifiable Hypothesis
```
H₁: Censoring-aware demand recovery improves inventory decisions 
    more than upgrading the forecasting model.

Formally:
E[Cost(Simple_Model(Censoring_Aware_Recovery))] <
E[Cost(Complex_Model(Naive_Recovery))]
```

Where cost = holding cost + stockout penalty + waste.

### Why This Matters
Most ML papers in retail focus on WAPE (prediction accuracy). But:
- A 5% improvement in WAPE may not translate to lower costs
- MOQ constraints can make a "more accurate" forecast produce the same order quantity as a less accurate one
- This is the gap between Kaggle-style benchmarking and real supply chain intelligence

### Secondary Hypothesis
```
H₂: WAPE improvements do NOT monotonically translate to cost improvements 
    once supplier constraints (MOQ, case packs, stochastic lead times) are enforced.
```

This is verified by the Policy Lab — comparing 4 different forecasting approaches through the same deterministic decision engine.

### Metrics Used
**Family A (Forecast Accuracy):**
- WAPE — Weighted Absolute Percentage Error
- Pinball Loss at P10, P50, P90
- Empirical Coverage of [P10, P90] interval (target: 80%)

**Family B (Inventory Outcomes):**
- Service Level (fill rate)
- Stockout Days %
- Average Days of Cover

**Family C (Business Cost):**
- Holding cost (₹)
- Lost margin from stockouts (₹)
- Decision error cost (₹)

---

## 11. How to Run the Project

### Prerequisites
- Python 3.11 or higher
- Windows 10/11 (or Linux/Mac)

### Setup (One Time)

```bash
# 1. Go to the project folder
cd c:\Users\ursra\Projects\StockGuard

# 2. Create a virtual environment (isolated Python space)
python -m venv venv

# 3. Activate it (Windows)
.\venv\Scripts\activate

# 4. Install all dependencies
pip install -e ".[dev]"
```

### Run the Server

```bash
# Start the API server
.\venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000

# Open your browser and go to:
# http://127.0.0.1:8000         ← Landing page
# http://127.0.0.1:8000/dashboard ← Main application
```

### Run All Tests

```bash
.\venv\Scripts\pytest.exe tests/ -v
# Should show: 94 passed in ~7 seconds
```

### Train Models

```bash
python scripts/train_all.py
# Trains all 6 model types, saves to models/ folder
```

### Using the Makefile (Shortcuts)

```bash
make run      # Start the server
make test     # Run all tests
make train    # Train all models
```

---

## 12. Glossary (Jargon Explained Simply)

| Term | Plain English Explanation |
|------|--------------------------|
| **API** | A way for one computer program to talk to another. Like a waiter who takes your order to the kitchen and brings food back. |
| **Audit Trail** | A permanent record of every decision made, who made it, when, and why. |
| **Bias (ML)** | When a model systematically over-estimates or under-estimates. Positive bias = always predicts too high. |
| **Case Pack** | Suppliers often sell in boxes of fixed quantity (e.g., 12 cans per box). You must order multiples of 12. |
| **Censoring** | When you can only observe a limited version of reality. Sales data is "censored" during stockouts — you see $0$ but true demand was higher. |
| **Cold Start** | The problem of forecasting demand for a brand new product with no sales history. |
| **CSV** | "Comma-Separated Values" — a simple text file format for tables (like an Excel file but simpler). |
| **DataFrame** | A table of data in Python (like Excel, but in code). Created by the pandas library. |
| **Days of Cover** | How many days until you run out at current demand rate. 7 days of cover = 7 days before stockout. |
| **Decision Contract** | StockGuard's term for an order recommendation that includes a full explanation (5-point reasoning chain). |
| **Drift** | When real-world patterns change over time, causing a trained model to become less accurate. |
| **FastAPI** | A Python library for building web APIs quickly. Handles HTTP requests and responses. |
| **Fill Rate** | Fraction of customer demand that was actually fulfilled. 95% fill rate = 5% of demand was lost to stockouts. |
| **Frozen Dataclass** | A Python data structure that cannot be changed after creation. Like a read-only receipt. |
| **Gradient Boosting** | A powerful ML algorithm that builds many weak decision trees, each correcting errors of the previous. XGBoost implements this. |
| **Gower Distance** | A way to measure similarity between items that have both numeric and categorical features. |
| **Holdout Set / Test Set** | Data kept completely separate from training, used only once for final evaluation. |
| **Hypothesis** | A specific, testable claim that could be proven wrong by data. Science requires falsifiable claims. |
| **Intermittent Demand** | Products that don't sell every day (e.g., specialty spices). Standard forecasters fail here; Croston's method is used. |
| **Inventory Position** | Total effective stock = on-hand + on-order + in-transit - reserved. More comprehensive than just "what's on the shelf." |
| **JSON** | "JavaScript Object Notation" — a text format for sending structured data between programs. Like a structured receipt. |
| **KS Test** | Kolmogorov-Smirnov test. A statistical test to check if two datasets come from the same distribution. |
| **Lead Time** | How long it takes from placing an order to receiving the goods. If supplier takes 3 days, lead time = 3 days. |
| **Leakage** | Accidentally giving the ML model information about the future during training. Produces fake-good performance. |
| **MAE** | Mean Absolute Error. Average of |predicted - actual| across all predictions. |
| **MOQ** | Minimum Order Quantity. Suppliers often require a minimum purchase (e.g., "minimum 50 units per order"). |
| **Naive Forecast** | The simplest possible prediction: "tomorrow will be the same as today." |
| **Overfitting** | When a model memorizes training data instead of learning patterns. Works great on training data, fails on new data. |
| **P50 / Median** | The value where 50% of predictions fall below. The "middle" estimate. |
| **P90** | The value where 90% of predictions fall below. A conservative (high) estimate for safety planning. |
| **Pinball Loss** | A metric for probabilistic forecasts. Asymmetric: penalizes under-estimates and over-estimates differently. |
| **PSI** | Population Stability Index. Measures how much a feature's distribution has changed over time. |
| **Pydantic** | A Python library that validates data automatically. If you send wrong data type, it raises an error. |
| **Quantile** | A value that divides data into percentile groups. P90 is the 90th percentile. |
| **REST API** | A standard way to build web APIs using HTTP methods (GET, POST, PUT, DELETE). |
| **RMSE** | Root Mean Squared Error. Like MAE but penalizes large errors more. |
| **Rolling Mean** | Average calculated over a sliding window of recent data (e.g., last 7 days). |
| **Safety Stock** | Extra inventory buffer kept to protect against demand spikes and late deliveries. |
| **Service Level** | Target probability of NOT running out. 95% service level = 5% chance of stockout per replenishment cycle. |
| **SQLite** | A self-contained database stored in a single file. No server needed. Used for the audit ledger. |
| **Stockout** | When a product runs out of stock completely. Sales drop to zero even if customers want it. |
| **Temporal Split** | Splitting data by time (train on past, test on future). Never shuffle time-series data randomly. |
| **Tobit Model** | Statistical model developed by James Tobin (1958) for data where the outcome is censored (cut off) below a threshold. |
| **WAPE** | Weighted Absolute Percentage Error. Industry-standard accuracy metric for demand forecasting. |
| **Walk-Forward CV** | Cross-validation method for time series: train on data up to day N, test on day N+1 to N+7, slide forward, repeat. |
| **What-If Simulation** | "What would happen if lead time increased by 2 days?" Run the model with modified inputs to see impact. |
| **Wilson CI** | Wilson Score Confidence Interval. A better way to calculate confidence intervals for proportions (e.g., promotion rates). |
| **XGBoost** | "Extreme Gradient Boosting." State-of-the-art ML library for structured/tabular data. |
| **z-score / z=1.645** | From the standard normal distribution: 95% of values fall within 1.645 standard deviations of the mean. Used for safety stock targeting 95% service level. |

---

> **Built with zero vibe-coding.** Every feature has a business reason, every metric has a formula, every recommendation has an explanation, and every decision is logged forever.

---

## 🛠️ CLI Inventory Audit Tool

Run rapid command-line audits for safety stock and reorder points:

```bash
python scripts/audit_cli.py --demand 120 --lead-time 5 --service-level 0.95
```

See [docs/architecture.md](docs/architecture.md) for full architectural documentation.
