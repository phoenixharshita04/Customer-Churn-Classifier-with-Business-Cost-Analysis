import pandas as pd
import numpy as np
import os

def generate_churn_data(num_customers=5000, random_seed=42):
    """
    Generates a synthetic customer churn dataset with realistic correlations.
    """
    np.random.seed(random_seed)
    
    # 1. Customer IDs
    customer_ids = [f"CUST-{i:05d}" for i in range(1, num_customers + 1)]
    
    # 2. Tenure (months) - Uniform distribution between 1 and 72
    tenure_months = np.random.randint(1, 73, size=num_customers)
    
    # 3. Monthly charges - Normal distribution centered around $65
    monthly_charges = np.round(np.random.normal(loc=65, scale=25, size=num_customers), 2)
    # Ensure charges are within a realistic range [19.99, 120.00]
    monthly_charges = np.clip(monthly_charges, 19.99, 120.00)
    
    # 4. Total charges - tenure * monthly_charges with some random noise
    total_charges = np.round(tenure_months * monthly_charges + np.random.normal(loc=0, scale=15, size=num_customers), 2)
    total_charges = np.clip(total_charges, 19.99, None) # Ensure positive values
    
    # 5. Contract type
    contract_choices = ['Month-to-month', 'One year', 'Two year']
    # Probabilities: Month-to-month is most common
    contract_type = np.random.choice(contract_choices, size=num_customers, p=[0.5, 0.25, 0.25])
    
    # 6. Internet service type
    internet_choices = ['DSL', 'Fiber optic', 'No']
    internet_service = np.random.choice(internet_choices, size=num_customers, p=[0.35, 0.45, 0.20])
    
    # 7. Support calls in the last year
    # Most people have few calls; unhappy customers have more
    support_calls = np.random.poisson(lam=1.8, size=num_customers)
    support_calls = np.clip(support_calls, 0, 9)
    
    # 8. Payment method
    payment_choices = ['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card']
    payment_method = np.random.choice(payment_choices, size=num_customers, p=[0.4, 0.2, 0.2, 0.2])
    
    # 9. Compute Churn Probability using logit function
    # Initialize log-odds
    log_odds = -0.5  # Base log-odds (low base churn rate)
    
    # Tenure decreases churn risk (-0.06 per month)
    log_odds -= 0.05 * tenure_months
    
    # Monthly charges increase churn risk
    log_odds += 0.012 * monthly_charges
    
    # Contract type has a HUGE impact
    log_odds += 1.2 * (contract_type == 'Month-to-month')
    log_odds -= 1.0 * (contract_type == 'Two year')
    
    # Fiber optic internet has higher churn (often premium price, higher expectations)
    log_odds += 0.5 * (internet_service == 'Fiber optic')
    
    # Support calls strongly increase churn
    log_odds += 0.6 * support_calls
    
    # Payment method (electronic check users tend to churn more in real data)
    log_odds += 0.4 * (payment_method == 'Electronic check')
    
    # Convert log-odds to probability
    probabilities = 1 / (1 + np.exp(-log_odds))
    
    # Generate binary churn outcome
    churn = np.random.binomial(n=1, p=probabilities)
    
    # Combine into DataFrame
    df = pd.DataFrame({
        'customer_id': customer_ids,
        'tenure_months': tenure_months,
        'monthly_charges': monthly_charges,
        'total_charges': total_charges,
        'contract_type': contract_type,
        'internet_service': internet_service,
        'support_calls': support_calls,
        'payment_method': payment_method,
        'churn': churn
    })
    
    return df

if __name__ == "__main__":
    print("Generating synthetic customer churn data...")
    df = generate_churn_data(num_customers=5000)
    
    # Create directory if it doesn't exist
    output_dir = r"C:\Users\harsh\.gemini\antigravity\scratch\customer_churn_project"
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = os.path.join(output_dir, "churn_data.csv")
    df.to_csv(output_file, index=False)
    print(f"Dataset generated successfully with {len(df)} records.")
    print(f"Saved to: {output_file}")
    print("\nFirst 5 records:")
    print(df.head())
    print("\nChurn Rate Summary:")
    print(df['churn'].value_counts(normalize=True))
