import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# Ensure current directory is in search path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_generator import generate_churn_data
from train import train_and_evaluate
from cost_analysis import BusinessCostAnalyzer

# Page configuration
st.set_page_config(
    page_title="Churn Cost Optimizer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #F3F4F6;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 5px solid #2563EB;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    .metric-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #111827;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #4B5563;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    </style>
""", unsafe_allow_html=True)

# App header
st.markdown('<div class="main-header">Customer Churn & Business Cost Optimizer</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Optimize your marketing campaign thresholds based on actual financial metrics instead of standard accuracy.</div>', unsafe_allow_html=True)

# 1. Cache data generation
@st.cache_data
def get_data():
    project_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(project_dir, "churn_data.csv")
    if not os.path.exists(csv_path):
        df = generate_churn_data(5000)
        df.to_csv(csv_path, index=False)
    else:
        df = pd.read_csv(csv_path)
    return df

# 2. Cache model training
@st.cache_resource
def get_model_outputs():
    project_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(project_dir, "churn_data.csv")
    if not os.path.exists(csv_path):
        get_data()
    return train_and_evaluate(csv_path)

# Load data and run model pipeline once (cached)
df = get_data()
outputs = get_model_outputs()

best_model_name = outputs['best_model_name']
best_results = outputs['results'][best_model_name]
y_test = outputs['y_test']
y_prob = best_results['probabilities']

# Sidebar inputs
st.sidebar.header("💼 Business Cost Parameters")
st.sidebar.markdown("Adjust the financial values below to see how the optimal threshold changes:")

cost_incentive = st.sidebar.slider(
    "Retention Incentive Cost (₹)", 
    min_value=5.0, 
    max_value=100.0, 
    value=20.0, 
    step=1.0,
    help="The direct cost to send a promotion/discount to a customer."
)

customer_lifetime_value = st.sidebar.slider(
    "Customer Lifetime Value (CLV) (₹)", 
    min_value=30.0, 
    max_value=500.0, 
    value=100.0, 
    step=5.0,
    help="The lost revenue/value if a customer churns."
)

success_rate_pct = st.sidebar.slider(
    "Retention Success Rate (%)", 
    min_value=10.0, 
    max_value=100.0, 
    value=80.0, 
    step=5.0,
    help="The probability that a customer accepts the offer and decides to stay."
)
success_rate = success_rate_pct / 100.0

# Sidebar model selection (just for info/selection if they want to check others)
selected_model = st.sidebar.selectbox(
    "Select ML Classifier",
    options=list(outputs['results'].keys()),
    index=list(outputs['results'].keys()).index(best_model_name)
)

# Fetch probabilities for selected model
selected_prob = outputs['results'][selected_model]['probabilities']
selected_metrics = outputs['results'][selected_model]['metrics']

# Run cost analysis dynamically
analyzer = BusinessCostAnalyzer(
    cost_incentive=cost_incentive,
    customer_lifetime_value=customer_lifetime_value,
    success_rate=success_rate
)

analysis = analyzer.analyze_thresholds(y_test, selected_prob)

opt_t = analysis['optimal_threshold']
min_cost = analysis['min_cost']
cost_do_nothing = analysis['cost_do_nothing']
cost_target_everyone = analysis['cost_target_everyone']
cost_default_ml = analysis['cost_default_ml']

tp_opt, fp_opt, fn_opt, tn_opt = analysis['counts_at_optimal']
tp_def, fp_def, fn_def, tn_def = analysis['counts_at_default']

# Display Key metrics
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
        <div class="metric-card" style="border-left-color: #EF4444;">
            <div class="metric-label">Do Nothing Cost (Baseline)</div>
            <div class="metric-val">${cost_do_nothing:,.2f}</div>
            <div style="font-size: 0.85rem; color: #DC2626;">Losing {np.sum(y_test == 1)} churned customers</div>
        </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
        <div class="metric-card" style="border-left-color: #10B981;">
            <div class="metric-label">Optimized Model Cost (t={opt_t:.2f})</div>
            <div class="metric-val">${min_cost:,.2f}</div>
            <div style="font-size: 0.85rem; color: #059669;">Using optimal threshold</div>
        </div>
    """, unsafe_allow_html=True)

with col3:
    savings = cost_do_nothing - min_cost
    pct_savings = (savings / cost_do_nothing) * 100 if cost_do_nothing > 0 else 0
    st.markdown(f"""
        <div class="metric-card" style="border-left-color: #3B82F6; background-color: #EFF6FF;">
            <div class="metric-label">Total Net Savings</div>
            <div class="metric-val" style="color: #2563EB;">${savings:,.2f}</div>
            <div style="font-size: 0.85rem; color: #1D4ED8;">Saved {pct_savings:.1f}% of total loss!</div>
        </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# Main content: Plot and analysis
left_col, right_col = st.columns([3, 2])

with left_col:
    st.subheader("📈 Cost vs. Prediction Threshold Curve")
    st.markdown("This graph shows how the total business cost changes depending on the probability threshold you choose to target a customer.")
    
    # Generate matplotlib plot dynamically
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ax.plot(analysis['thresholds'], analysis['costs'], label='Model Campaign Cost', color='#1f77b4', linewidth=2.5)
    ax.axhline(y=cost_do_nothing, color='red', linestyle='--', label=f"Baseline: Do Nothing (₹{cost_do_nothing:,.0f})")
    ax.axhline(y=cost_target_everyone, color='orange', linestyle='--', label=f"Baseline: Target Everyone (₹{cost_target_everyone:,.0f})")
    ax.axhline(y=cost_default_ml, color='purple', linestyle=':', label=f"Default ML (t=0.50) (₹{cost_default_ml:,.0f})")
    
    ax.scatter(opt_t, min_cost, color='green', s=120, zorder=5, label=f"Optimal (t={opt_t:.2f}): ₹{min_cost:,.0f}")
    
    ax.set_title(f"Business Cost Optimization using {selected_model}", fontsize=12, fontweight='bold', pad=10)
    ax.set_xlabel("Churn Prediction Threshold (Probability)", fontsize=10)
    ax.set_ylabel("Total Cost (₹)", fontsize=10)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(fontsize=9, loc='best')
    
    st.pyplot(fig)
    plt.close(fig)

with right_col:
    st.subheader("📊 Scenario Comparison")
    
    # Dataframe comparison
    comparison_df = pd.DataFrame({
        'Strategy': [
            '1. Baseline: Do Nothing', 
            '2. Baseline: Target Everyone', 
            '3. Default ML (t=0.50)', 
            '4. Optimized ML Model'
        ],
        'Threshold': ['N/A', '0.00', '0.50', f'{opt_t:.2f}'],
        'Total Cost': [
            f"₹{cost_do_nothing:,.2f}", 
            f"₹{cost_target_everyone:,.2f}", 
            f"₹{cost_default_ml:,.2f}", 
            f"₹{min_cost:,.2f}"
        ],
        'Net Savings': [
            '-', 
            f"₹{cost_do_nothing - cost_target_everyone:,.2f}", 
            f"₹{cost_do_nothing - cost_default_ml:,.2f}", 
            f"₹{cost_do_nothing - min_cost:,.2f}"
        ]
    })
    
    st.table(comparison_df.set_index('Strategy'))
    
    # Financial insights box
    st.info(f"""
    **💡 Key Financial Insights:**
    * **Extra Savings**: By tuning the threshold from `0.50` to `{opt_t:.2f}`, you save an extra **₹{cost_default_ml - min_cost:,.2f}** on the test set!
    * **Cost Reduction**: The optimized ML model reduces total customer loss expenses by **{pct_savings:.1f}%**.
    * **Efficiency**: It saves **₹{cost_target_everyone - min_cost:,.2f}** compared to blindly sending offers to everyone.
    """)
    
    # Core mathematical reasoning
    st.subheader("🧐 Threshold Analysis")
    if opt_t < 0.5:
        st.success(f"""
        **Why the threshold shifted to {opt_t:.2f} (LOWER than 0.50):**
        
        The cost of a False Negative (losing a customer entirely, costing **₹{customer_lifetime_value}**) is much higher than the cost of a False Positive (offering a promotion to someone who stays anyway, costing **₹{cost_incentive}**).
        
        Therefore, it is financially optimal to be **more aggressive** and offer promotions to anyone with at least a **{opt_t*100:.0f}%** probability of leaving.
        """)
    else:
        st.warning(f"""
        **Why the threshold shifted to {opt_t:.2f} (HIGHER than 0.50):**
        
        The cost of the promotion (Incentive Cost = **₹{cost_incentive}**) is relatively high compared to the Customer Lifetime Value (**₹{customer_lifetime_value}**) or success probability.
        
        Therefore, it is financially optimal to be **more selective** and only target customers with a very high probability (at least **{opt_t*100:.0f}%**) of churning to minimize wasted promotions.
        """)

# Confusion matrix comparison
st.markdown("---")
st.subheader("🎯 Targeting Decisions: Default vs. Optimized")

c_col1, c_col2 = st.columns(2)

with c_col1:
    st.markdown("**Default ML Model ($t=0.50$) Matrix**")
    st.markdown(f"""
    * **True Positives (Targeted & Saved)**: {tp_def} customers
    * **False Positives (Wasted Offers)**: {fp_def} customers
    * **False Negatives (Unsaved Churners)**: {fn_def} customers
    * **True Negatives (Left Alone & Stayed)**: {tn_def} customers
    """)

with c_col2:
    st.markdown(f"**Optimized ML Model ($t={opt_t:.2f}$) Matrix**")
    st.markdown(f"""
    * **True Positives (Targeted & Saved)**: {tp_opt} customers
    * **False Positives (Wasted Offers)**: {fp_opt} customers
    * **False Negatives (Unsaved Churners)**: {fn_opt} customers
    * **True Negatives (Left Alone & Stayed)**: {tn_opt} customers
    """)

# Display model metrics for reference
st.markdown("---")
st.subheader(f"ℹ️ Model Performance Metrics ({selected_model})")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("ROC-AUC", f"{selected_metrics['roc_auc']:.4f}")
m2.metric("Accuracy", f"{selected_metrics['accuracy']*100:.2f}%")
m3.metric("Precision", f"{selected_metrics['precision']*100:.2f}%")
m4.metric("Recall", f"{selected_metrics['recall']*100:.2f}%")
m5.metric("F1-Score", f"{selected_metrics['f1_score']:.4f}")
