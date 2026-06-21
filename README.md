# Customer Churn Classifier with Business Cost Analysis

This project builds a customer churn classifier using Python and `scikit-learn`, coupled with a business cost-benefit analysis. Traditional classifiers optimize for standard metrics like accuracy or F1-score. This project optimizes the classification threshold to **minimize total business cost** (or maximize financial savings).

## Project Structure

- `data_generator.py`: Script to generate realistic synthetic customer churn data.
- `train.py`: Preprocessing (scaling & encoding) and training of candidate classifiers (Logistic Regression, Decision Tree, Random Forest).
- `cost_analysis.py`: Contains the `BusinessCostAnalyzer` class to search for the cost-minimizing threshold.
- `run_project.py`: Master orchestrator script that runs the pipeline and outputs a summary dashboard.
- `requirements.txt`: Project dependencies.
- `.gitignore`: Configured to exclude system runtimes and cache files.

---

## The Business Cost Model

Standard models predict churn based on a default probability threshold of `0.50`. However, businesses face asymmetric costs:
- **Cost of Retention Incentive ($C_A$)**: $20.00 (cost to offer a discount/incentive).
- **Customer Lifetime Value (CLV)**: $100.00 (loss incurred if the customer churns).
- **Incentive Success Rate ($p_{success}$)**: 80% (probability a churner accepts the offer and is saved).

Using these values, the financial cost matrix for predictions is:
- **True Positive (TP)**: We offer incentive, customer stays. Expected cost = $20 + (1 - 0.8) \times 100 = \mathbf{\$40.00}$
- **False Positive (FP)**: We offer incentive to a loyal customer. Cost = $\mathbf{\$20.00}$ (wasted offer)
- **False Negative (FN)**: We do nothing, customer churns. Cost = $\mathbf{\$100.00}$ (lost CLV)
- **True Negative (TN)**: We do nothing, customer stays. Cost = $\mathbf{\$0.00}$

---

## Results & Insights

### 1. Model Performance (Test Set)
Logistic Regression performed best on our dataset:
* **Accuracy**: 76.30%
* **Precision**: 77.43%
* **Recall**: 78.73%
* **F1-Score**: 78.08%
* **ROC-AUC**: 0.8349

### 2. Campaign Costs Comparison
By sweeping thresholds from `0.00` to `1.00`, the **optimal churn threshold was determined to be 0.27**.

| Strategy | Churn Threshold | Total Cost ($) | Relative Savings ($) |
| :--- | :---: | :---: | :---: |
| **1. Baseline: Do Nothing** | N/A | $53,600.00 | Reference |
| **2. Baseline: Target Everyone** | 0.00 | $30,720.00 | $22,880.00 |
| **3. Default ML Model** | 0.50 | $30,740.00 | $22,860.00 |
| **4. Optimized ML Model** | **0.27** | **$28,880.00** | **$24,720.00 (46.1% saved)** |

### Why a Lower Threshold is Better
Since a False Negative (losing a customer, costing $100) is **five times more expensive** than a False Positive (wasting an offer, costing $20), the company saves more money by being aggressive. Lowering the threshold to **0.27** catches 79 additional churners, saving an extra **$1,860.00** on the test set compared to the default 0.50 threshold.

---

## Running the Project Locally

### 1. Install Dependencies
Run:
```bash
pip install -r requirements.txt
```

### 2. Run Pipeline
Orchestrate data generation, training, and cost optimization:
```bash
python run_project.py
```
This prints the financial dashboard and saves a visualization chart as `cost_curve.png`.
