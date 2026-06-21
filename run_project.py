import os
import sys
# Ensure current directory is in python search path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import shutil
import pandas as pd
import numpy as np
from data_generator import generate_churn_data
from train import train_and_evaluate
from cost_analysis import BusinessCostAnalyzer

def print_section_header(title):
    print("\n" + "="*60)
    print(f" {title.upper()} ".center(60, "="))
    print("="*60)

def main():
    project_dir = r"C:\Users\harsh\.gemini\antigravity\scratch\customer_churn_project"
    artifact_dir = r"C:\Users\harsh\.gemini\antigravity\brain\58306f35-62ad-4f5c-992b-f8f6fb0e993e"
    
    os.makedirs(project_dir, exist_ok=True)
    csv_path = os.path.join(project_dir, "churn_data.csv")
    
    print_section_header("Step 1: Data Generation")
    print(f"Generating synthetic churn dataset of 5,000 customers...")
    df = generate_churn_data(num_customers=5000, random_seed=42)
    df.to_csv(csv_path, index=False)
    print(f"Saved dataset to: {csv_path}")
    print(f"Total customers: {len(df)}")
    print(f"Total churners: {df['churn'].sum()} ({df['churn'].mean()*100:.2f}%)")
    print(f"Total active: {len(df) - df['churn'].sum()} ({(1 - df['churn'].mean())*100:.2f}%)")
    
    print_section_header("Step 2: Model Training & Selection")
    training_outputs = train_and_evaluate(csv_path)
    
    best_model_name = training_outputs['best_model_name']
    best_results = training_outputs['results'][best_model_name]
    y_test = training_outputs['y_test']
    y_prob = best_results['probabilities']
    
    print_section_header("Step 3: Business Cost Analysis")
    # Parameters: Incentive Cost = $20, Customer Lifetime Value = $100, Incentive Success Rate = 80%
    cost_incentive = 20.0
    customer_lifetime_value = 100.0
    success_rate = 0.8
    
    print("Cost Model Configuration:")
    print(f"  - Cost of Retention Incentive Offer: Rs. {cost_incentive:.2f}")
    print(f"  - Customer Lifetime Value (CLV): Rs. {customer_lifetime_value:.2f} (Loss if customer churns)")
    print(f"  - Retention Success Probability: {success_rate*100:.0f}% (Chance customer stays after offer)")
    
    analyzer = BusinessCostAnalyzer(
        cost_incentive=cost_incentive,
        customer_lifetime_value=customer_lifetime_value,
        success_rate=success_rate
    )
    
    print(f"\nAnalyzing business costs using probabilities from the best model: {best_model_name}")
    analysis = analyzer.analyze_thresholds(y_test, y_prob)
    
    # Extract figures
    opt_t = analysis['optimal_threshold']
    min_cost = analysis['min_cost']
    cost_do_nothing = analysis['cost_do_nothing']
    cost_target_everyone = analysis['cost_target_everyone']
    cost_default_ml = analysis['cost_default_ml']
    
    tp_opt, fp_opt, fn_opt, tn_opt = analysis['counts_at_optimal']
    tp_def, fp_def, fn_def, tn_def = analysis['counts_at_default']
    
    # Save the cost curves
    plot_path_project = os.path.join(project_dir, "cost_curve.png")
    analyzer.plot_cost_curve(analysis, best_model_name, save_path=plot_path_project)
    
    if os.path.exists(artifact_dir):
        plot_path_artifact = os.path.join(artifact_dir, "cost_curve.png")
        shutil.copy(plot_path_project, plot_path_artifact)
        print(f"Copied cost curve plot to artifact directory: {plot_path_artifact}")

    print_section_header("Step 4: Financial Performance Summary")
    print(f"{'Strategy / Scenario':<35} | {'Total Cost (Rs. )':<15} | {'Relative Savings (Rs. )':<20}")
    print("-" * 76)
    print(f"{'1. Baseline: Do Nothing (No Retention)':<35} | Rs. {cost_do_nothing:10,.2f} | Reference")
    print(f"{'2. Baseline: Target Everyone':<35} | Rs. {cost_target_everyone:10,.2f} | Rs. {cost_do_nothing - cost_target_everyone:18,.2f}")
    print(f"{'3. Default ML Model (Threshold = 0.50)':<35} | Rs. {cost_default_ml:10,.2f} | Rs. {cost_do_nothing - cost_default_ml:18,.2f}")
    print(f"{'4. Optimized ML Model (Threshold = ' + f'{opt_t:.2f}':<35}) | Rs. {min_cost:10,.2f} | Rs. {cost_do_nothing - min_cost:18,.2f}")
    print("-" * 76)
    
    print("\n--- Additional Savings Insights ---")
    savings_opt_vs_default = cost_default_ml - min_cost
    savings_opt_vs_target_everyone = cost_target_everyone - min_cost
    
    print(f"• By tuning the threshold from 0.50 to {opt_t:.2f}, you save an extra Rs. {savings_opt_vs_default:,.2f} on the test set alone!")
    print(f"• Optimized ML Model saves Rs. {cost_do_nothing - min_cost:,.2f} compared to doing nothing (a {((cost_do_nothing - min_cost)/cost_do_nothing)*100:.1f}% reduction in loss).")
    print(f"• Optimized ML Model saves Rs. {savings_opt_vs_target_everyone:,.2f} compared to targeting everyone.")

    print_section_header("Step 5: Targeting Decisions Comparison")
    print(f"{'Confusion Matrix Count':<25} | {'Default ML (t=0.50)':<20} | {'Optimized ML (t=' + f'{opt_t:.2f})':<22}")
    print("-" * 74)
    print(f"{'True Positives (Targeted/Saved)':<25} | {tp_def:<20} | {tp_opt:<22}")
    print(f"{'False Positives (Wasted Offers)':<25} | {fp_def:<20} | {fp_opt:<22}")
    print(f"{'False Negatives (Unsaved Churn)':<25} | {fn_def:<20} | {fn_opt:<22}")
    print(f"{'True Negatives (No Offer/Stayed)':<25} | {tn_def:<20} | {tn_opt:<22}")
    print("-" * 74)
    print("\nExplanation:")
    if opt_t < 0.5:
        print("Note: The optimized threshold is LOWER than 0.50. This means the model is more aggressive\n"
              "about targeting. Even if a customer has a lower probability of churning (e.g., 30%), it is\n"
              "financially smarter to spend Rs. 20 to save them (with an 80% success probability) than to risk\n"
              "losing their entire Rs. 100 CLV.")
    else:
        print("Note: The optimized threshold is HIGHER than 0.50. This means the model is more selective\n"
              "about targeting, minimizing wasted offers (False Positives) because the incentive cost is\n"
              "relatively high compared to the CLV or success rate.")

if __name__ == "__main__":
    main()
