import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

class BusinessCostAnalyzer:
    def __init__(self, cost_incentive=20.0, customer_lifetime_value=100.0, success_rate=0.8):
        """
        Initializes the business cost parameters.
        - cost_incentive (C_A): Cost of offering retention incentive (e.g., Rs. 20)
        - customer_lifetime_value (CLV): The loss value of a churned customer (e.g., Rs. 100)
        - success_rate (p_success): Probability that a churner accepts the offer and is saved (e.g., 0.8)
        """
        self.C_A = cost_incentive
        self.CLV = customer_lifetime_value
        self.p_success = success_rate
        
        # Calculate cost for each cell of the confusion matrix
        # TP: Predict churn, actually churns. We offer incentive. 
        # If success, cost is C_A. If failure, cost is C_A + CLV.
        self.cost_tp = self.C_A + (1 - self.p_success) * self.CLV
        
        # FP: Predict churn, actually stays. We offer incentive unnecessarily. Cost is C_A.
        self.cost_fp = self.C_A
        
        # FN: Predict stay, actually churns. We do nothing and lose them. Cost is CLV.
        self.cost_fn = self.CLV
        
        # TN: Predict stay, actually stays. We do nothing. Cost is 0.
        self.cost_tn = 0.0

    def calculate_total_cost(self, y_true, y_prob, threshold):
        """
        Calculates the total business cost for a given probability threshold.
        """
        y_pred = (y_prob >= threshold).astype(int)
        
        # Convert to numpy arrays if they are pandas Series
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        
        total_cost = (tp * self.cost_tp) + (fp * self.cost_fp) + (fn * self.cost_fn) + (tn * self.cost_tn)
        return total_cost, (tp, fp, fn, tn)

    def analyze_thresholds(self, y_true, y_prob):
        """
        Sweeps through thresholds from 0 to 1 to find the optimal cost-minimizing threshold.
        """
        thresholds = np.linspace(0, 1, 101)
        costs = []
        matrix_counts = []
        
        for t in thresholds:
            cost, counts = self.calculate_total_cost(y_true, y_prob, t)
            costs.append(cost)
            matrix_counts.append(counts)
            
        costs = np.array(costs)
        opt_idx = np.argmin(costs)
        optimal_threshold = thresholds[opt_idx]
        min_cost = costs[opt_idx]
        
        # Calculate Baselines
        n_total = len(y_true)
        n_churners = np.sum(y_true == 1)
        n_loyal = np.sum(y_true == 0)
        
        # Baseline 1: Do nothing (let everyone churn)
        cost_do_nothing = n_churners * self.CLV
        
        # Baseline 2: Target everyone with the incentive
        cost_target_everyone = (n_churners * self.cost_tp) + (n_loyal * self.cost_fp)
        
        # Default ML threshold (0.5)
        cost_default_ml, _ = self.calculate_total_cost(y_true, y_prob, 0.5)
        
        return {
            'thresholds': thresholds,
            'costs': costs,
            'optimal_threshold': optimal_threshold,
            'min_cost': min_cost,
            'cost_do_nothing': cost_do_nothing,
            'cost_target_everyone': cost_target_everyone,
            'cost_default_ml': cost_default_ml,
            'counts_at_optimal': matrix_counts[opt_idx],
            'counts_at_default': matrix_counts[50] # threshold 0.5 is index 50 in linspace(0,1,101)
        }

    def plot_cost_curve(self, analysis_results, model_name, save_path=None):
        """
        Generates and saves a plot of Business Cost vs. Classification Threshold.
        """
        plt.figure(figsize=(10, 6))
        
        # Plot cost curve
        plt.plot(analysis_results['thresholds'], analysis_results['costs'], 
                 label='Model-Driven Campaign Cost', color='#1f77b4', linewidth=2.5)
        
        # Plot baselines
        plt.axhline(y=analysis_results['cost_do_nothing'], color='red', linestyle='--', 
                    label=f"Baseline: Do Nothing (Rs. {analysis_results['cost_do_nothing']:,.0f})")
        plt.axhline(y=analysis_results['cost_target_everyone'], color='orange', linestyle='--', 
                    label=f"Baseline: Target Everyone (Rs. {analysis_results['cost_target_everyone']:,.0f})")
        plt.axhline(y=analysis_results['cost_default_ml'], color='purple', linestyle=':', 
                    label=f"Default ML (t=0.50) (Rs. {analysis_results['cost_default_ml']:,.0f})")
        
        # Highlight optimal threshold
        opt_t = analysis_results['optimal_threshold']
        min_c = analysis_results['min_cost']
        plt.scatter(opt_t, min_c, color='green', s=100, zorder=5, 
                    label=f"Optimal Threshold (t={opt_t:.2f}): Rs. {min_c:,.0f}")
        
        plt.title(f"Business Cost Optimization using {model_name}", fontsize=14, fontweight='bold', pad=15)
        plt.xlabel("Churn Prediction Threshold (Probability)", fontsize=12)
        plt.ylabel("Total Cost (Rs. )", fontsize=12)
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.legend(fontsize=10, loc='best')
        
        # Highlight savings in plot text
        savings_vs_do_nothing = analysis_results['cost_do_nothing'] - min_c
        savings_vs_default = analysis_results['cost_default_ml'] - min_c
        
        info_text = (f"Max Savings vs. Do Nothing: Rs. {savings_vs_do_nothing:,.0f}\n"
                     f"Extra Savings vs. Default ML (0.50): Rs. {savings_vs_default:,.0f}")
        
        plt.gca().text(0.05, 0.05, info_text, transform=plt.gca().transAxes, fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300)
            print(f"Cost curve plot saved to: {save_path}")
        plt.close()
