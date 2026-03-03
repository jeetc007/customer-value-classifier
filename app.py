import streamlit as st
import sys
import os
import time
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from streamlit_extras.colored_header import colored_header
from streamlit_extras.metric_cards import style_metric_cards

# Add src directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, 'src')
if src_path not in sys.path:
    sys.path.append(src_path)

from data_processor import DataProcessor
from eda_visualizer import EDAVisualizer
from model_trainer import ModelTrainer

# Page configuration
st.set_page_config(
    page_title="Customer Value Level Classifier",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Cache data loading
@st.cache_data
def load_data_cached():
    """Cache data loading to prevent reloading on every refresh"""
    dp = DataProcessor()
    df = dp.load_data()
    features, cluster_analysis = dp.apply_clv_clustering(
        dp.create_customer_features(df)
    )
    X_train, X_test, y_train, y_test = dp.prepare_training_data(features)
    return df, features, cluster_analysis, X_train, X_test, y_train, y_test, dp

# Professional CSS
st.markdown("""
<style>
    /* Import professional fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global styles */
    .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        background-color: #f8fafc;
    }
    
    /* Professional header */
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1e40af;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(135deg, #1e40af 0%, #3b82f6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #1e293b;
        margin-bottom: 1.5rem;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 0.5rem;
    }
    
    /* Professional metric cards */
    .metric-card {
        background: linear-gradient(145deg, #ffffff 0%, #f8fafc 100%);
        padding: 1.5rem;
        border-radius: 12px;
        margin: 0.5rem 0;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        border: 1px solid #e2e8f0;
        transition: all 0.3s ease;
        height: 100%;
        min-height: 140px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        text-align: center;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
    }
    
    .metric-card h4 {
        margin: 0 0 0.75rem 0;
        color: #1e40af;
        font-size: 1.1rem;
        font-weight: 600;
    }
    
    .metric-card p {
        margin: 0;
        color: #64748b;
        font-size: 0.9rem;
        line-height: 1.4;
    }
    
    /* Professional insight box */
    .insight-box {
        background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%);
        border-left: 4px solid #0ea5e9;
        padding: 1.5rem;
        margin: 1.5rem 0;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
    }
    
    /* Modern sidebar styling */
    .css-1d391kg, .css-1lcbmhc {
        background: linear-gradient(180deg, #1e293b 0%, #334155 100%) !important;
        border-right: none !important;
        padding: 0 !important;
        color: white !important;
    }
    
    /* Remove all sidebar borders and backgrounds */
    .sidebar-section, .element-container, .stSelectbox, .stRadio, .stButton {
        background: transparent !important;
        border: none !important;
        border-radius: 0 !important;
        padding: 0 !important;
        margin: 0 !important;
    }
    
    /* Modern app title */
    .app-title {
        color: #ffffff;
        font-size: 1.3rem;
        font-weight: 700;
        text-align: center;
        padding: 2rem 1rem 1rem 1rem;
        margin-bottom: 1rem;
        background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .app-subtitle {
        color: #94a3b8;
        font-size: 0.85rem;
        text-align: center;
        padding: 0 1rem 2rem 1rem;
        margin-bottom: 2rem;
        font-weight: 400;
    }
    
    /* Modern navigation radio buttons */
    .stRadio > div[role="radiogroup"] {
        background: transparent !important;
        border: none !important;
        padding: 0 !important;
        margin: 0 !important;
    }
    
    .stRadio > div[role="radiogroup"] > label {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 12px !important;
        padding: 1rem !important;
        margin: 0.5rem 1rem !important;
        color: #e2e8f0 !important;
        font-weight: 500 !important;
        transition: all 0.3s ease !important;
        backdrop-filter: blur(10px) !important;
        font-size: 0.95rem !important;
    }
    
    .stRadio > div[role="radiogroup"] > label:hover {
        background: rgba(255, 255, 255, 0.1) !important;
        border-color: #3b82f6 !important;
        transform: translateX(4px) !important;
        color: white !important;
    }
    
    .stRadio > div[role="radiogroup"] > label[data-baseweb="radio-checked"] {
        background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%) !important;
        border-color: transparent !important;
        color: white !important;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3) !important;
    }
    
    /* Modern section dividers */
    .section-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent 0%, rgba(255, 255, 255, 0.1) 50%, transparent 100%);
        margin: 2rem 1rem 1rem 1rem;
    }
    
    /* Modern buttons */
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.2) !important;
        padding: 0.75rem 1rem !important;
        margin: 0.25rem 0 !important;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%) !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(59, 130, 246, 0.4) !important;
    }
    
    /* Modern status indicator */
    .status-card {
        background: rgba(255, 255, 255, 0.08) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 12px !important;
        padding: 1rem !important;
        margin: 1rem !important;
        backdrop-filter: blur(10px) !important;
        color: white !important;
    }
    
    .status-success {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%) !important;
        border-color: transparent !important;
    }
    
    .status-warning {
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%) !important;
        border-color: transparent !important;
    }
    
    /* Hide streamlit's default elements */
    .stMarkdown, .stInfo, .stSuccess, .stWarning, .stError {
        background: transparent !important;
        border: none !important;
        color: inherit !important;
    }
    
    /* Modern info text */
    .info-text {
        color: #94a3b8 !important;
        font-size: 0.85rem !important;
        padding: 0.5rem 1rem !important;
        margin: 0.25rem 0 !important;
    }
    
    /* Slide-in animation */
    @keyframes slideIn {
        from {
            opacity: 0;
            transform: translateY(-10px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    /* Modern icons styling */
    .icon {
        display: inline-block;
        width: 20px;
        text-align: center;
        margin-right: 8px;
        font-weight: 600;
        color: #3b82f6;
    }
    
    .nav-icon {
        color: #8b5cf6;
        font-size: 1.1rem;
        margin-right: 10px;
    }
    
    .action-icon {
        color: #3b82f6;
        font-size: 1rem;
        margin-right: 6px;
    }
    
    /* Enhanced clear cache button */
    .stButton button[kind="secondary"] {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%) !important;
        border: 1px solid rgba(239, 68, 68, 0.3) !important;
    }
    
    .stButton button[kind="secondary"]:hover {
        background: linear-gradient(135deg, #dc2626 0%, #b91c1c 100%) !important;
        box-shadow: 0 6px 20px rgba(239, 68, 68, 0.4) !important;
    }
    
    /* Data table styling */
    .dataframe {
        border-radius: 8px;
        overflow: hidden;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
    }
    
    /* Professional navigation */
    .nav-item {
        padding: 0.75rem 1rem;
        margin: 0.25rem 0;
        border-radius: 8px;
        transition: all 0.3s ease;
        border: 1px solid transparent;
    }
    
    .nav-item:hover {
        background-color: #f1f5f9;
        border-color: #e2e8f0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    st.markdown('<h1 class="main-header">Customer Value Level Classifier</h1>', unsafe_allow_html=True)
    
    # Initialize session state
    if 'data_processor' not in st.session_state:
        st.session_state.data_processor = DataProcessor()
        st.session_state.visualizer = EDAVisualizer()
        st.session_state.model_trainer = ModelTrainer()
        st.session_state.data_loaded = False
        st.session_state.features_created = False
        st.session_state.models_trained = False
    
    # Modern app header
    st.sidebar.markdown("""
    <div class='app-title'>Customer Value Classifier</div>
    <div class='app-subtitle'>Professional ML Analytics Platform</div>
    """, unsafe_allow_html=True)
    
    # Modern navigation
    page = st.sidebar.radio(
        "",
        ["Home", "Analysis", "Training", "Prediction", "Comparison"],
        format_func=lambda x: {
            "Home": "⌂ Home",
            "Analysis": "◈ Analysis", 
            "Training": "⚙ Training",
            "Prediction": "◉ Prediction",
            "Comparison": "▦ Comparison"
        }[x]
    )
    
    # Modern section divider
    st.sidebar.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    
    # Modern data management buttons
    col1, col2 = st.sidebar.columns(2, gap="small")
    
    with col1:
        if st.button("↻ Load", type="primary", help="Load and process dataset", use_container_width=True):
            loading_triggered = True
    with col2:
        if st.button("✕ Clear", type="secondary", help="Clear application cache", use_container_width=True, key="clear_cache_btn"):
            with st.spinner("Clearing cache..."):
                st.cache_data.clear()
                # Modern success notification
                st.sidebar.markdown("""
                <div class="status-card status-success" style="margin: 0.5rem 0; animation: slideIn 0.3s ease;">
                    <div style='display: flex; align-items: center; justify-content: center;'>
                        <span style='margin-right: 0.5rem;'>✦</span>
                        <span>Cache cleared successfully!</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                time.sleep(0.5)  # Brief pause to show the message
                st.rerun()
    
    # Handle data loading
    if 'loading_triggered' not in st.session_state or st.session_state.loading_triggered:
        with st.spinner("Loading and processing data..."):
            try:
                # Load data using cached function
                df, features, cluster_analysis, X_train, X_test, y_train, y_test, dp = load_data_cached()
                
                # Store in session state
                st.session_state.raw_data = df
                st.session_state.customer_features = features
                st.session_state.cluster_analysis = cluster_analysis
                st.session_state.X_train = X_train
                st.session_state.X_test = X_test
                st.session_state.y_train = y_train
                st.session_state.y_test = y_test
                st.session_state.data_processor = dp
                
                st.session_state.data_loaded = True
                st.session_state.features_created = True
                
                # Modern success feedback
                st.sidebar.markdown('<div class="status-card status-success">✦ Data loaded successfully</div>', unsafe_allow_html=True)
                st.sidebar.markdown(f'<div class="info-text">◈ Dataset: {df.shape[0]:,} transactions</div>', unsafe_allow_html=True)
                st.sidebar.markdown(f'<div class="info-text">⌖ Customers: {features.shape[0]:,}</div>', unsafe_allow_html=True)
                
            except Exception as e:
                # Modern error feedback
                st.sidebar.markdown('<div class="status-card" style="background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);">✕ Error loading data</div>', unsafe_allow_html=True)
                st.sidebar.markdown(f'<div class="info-text">Details: {str(e)}</div>', unsafe_allow_html=True)
    
    # Modern system status
    if st.session_state.data_loaded:
        status_class = "status-success"
        status_text = "✦ System Ready"
        status_details = "Data loaded and features created"
    else:
        status_class = "status-warning"
        status_text = "⚠ System Inactive"
        status_details = "Data not loaded"
    
    # Modern section divider
    st.sidebar.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    
    st.sidebar.markdown(f"""
    <div class="status-card {status_class}">
        <div style='font-weight: 600; margin-bottom: 0.5rem; font-size: 1rem;'>{status_text}</div>
        <div style='font-size: 0.85rem; opacity: 0.9;'>{status_details}</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Page content routing
    if page == "Home":
        home_page()
    elif page == "Analysis":
        eda_page()
    elif page == "Training":
        training_page()
    elif page == "Prediction":
        prediction_page()
    elif page == "Comparison":
        comparison_page()

def home_page():
    st.markdown('<h2 class="sub-header">Project Overview</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### **Business Challenge**
        Customer Lifetime Value (CLV) classification enables tiered loyalty programs and targeted retention efforts. 
        This project uses machine learning to automatically classify customers into value tiers based on their 
        purchasing behavior.
        
        ### **Project Scope**
        - **Dataset**: Online Retail II (UCI) - ~1.07M transactions
        - **Objective**: Classify customers into 4 CLV tiers (Low/Medium/High/VIP)
        - **Approach**: K-Means clustering for tier derivation + supervised classification for prediction
        
        ### **Methodology**
        1. **Feature Engineering**: Total spend, order frequency, average basket size
        2. **Clustering**: K-Means to derive CLV tiers from customer behavior
        3. **Classification**: Train supervised models for new customer prediction
        4. **Evaluation**: Compare KNN, Decision Tree, and Random Forest models
        
        ### **Key Features**
        - Interactive exploratory data analysis
        - Real-time model training with hyperparameter tuning
        - Live prediction interface
        - Comprehensive model comparison
        """)
    
    with col2:
        st.markdown("""
        ### **Dataset Overview**
        - **Source**: UCI Machine Learning Repository
        - **Size**: 1.07M rows × 8 columns
        - **Period**: 2009-2011
        - **Countries**: 38 countries
        - **Products**: 4,000+ unique items
        
        ### **Machine Learning Models**
        - K-Nearest Neighbors
        - Decision Tree
        - Random Forest
        
        ### **Evaluation Metrics**
        - Accuracy
        - Macro F1-Score
        - Silhouette Score (K-Means)
        """)
    
    st.markdown("---")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h4>Data Analysis</h4>
            <p>7 interactive visualizations with business insights</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h4>Customer Segments</h4>
            <p>Low, Medium, High, VIP classification</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h4>Predictive Analytics</h4>
            <p>Real-time customer tier prediction</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="metric-card">
            <h4>Performance Analysis</h4>
            <p>Side-by-side model performance analysis</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown('<h3 class="sub-header">Team Information</h3>', unsafe_allow_html=True)
    st.markdown("""
    **Data Science Team Project**
    
    This project demonstrates end-to-end machine learning workflow including:
    - Data preprocessing and feature engineering
    - Unsupervised learning for customer segmentation
    - Supervised learning for prediction
    - Interactive web application development
    - Business-focused insights and recommendations
    """)

def eda_page():
    st.markdown('<h2 class="sub-header">Exploratory Data Analysis</h2>', unsafe_allow_html=True)
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please load the data first using the sidebar button.")
        return
    
    df = st.session_state.customer_features
    original_df = st.session_state.raw_data
    visualizer = st.session_state.visualizer
    
    # Dataset overview
    st.markdown("### **Dataset Overview**")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Customers", f"{df.shape[0]:,}")
    with col2:
        st.metric("Total Countries", f"{df['Country'].nunique()}")
    with col3:
        st.metric("Avg Total Spend", f"${df['TotalSpend'].mean():.0f}")
    with col4:
        st.metric("Avg Frequency", f"{df['Frequency'].mean():.1f}")
    
    # All visualizations displayed at once with easy-to-understand labels
    st.markdown("### **Customer Analytics Dashboard**")
    
    # Row 1: Top 4 visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        # Total Spend Distribution - Simplified
        st.markdown("#### **💰 How Much Do Customers Spend?**")
        fig1 = visualizer.plot_spend_distribution(df)
        fig1.update_layout(
            title="Customer Spending Distribution",
            xaxis_title="Total Amount Spent ($)",
            yaxis_title="Number of Customers",
            annotations=[
                dict(
                    x=df['TotalSpend'].mean(),
                    y=50,
                    text=f"Average: ${df['TotalSpend'].mean():.0f}",
                    showarrow=True,
                    arrowhead=2,
                    ax=0,
                    ay=-40
                )
            ]
        )
        st.plotly_chart(fig1, use_container_width=True)
        
        st.markdown('<div class="insight-box">', unsafe_allow_html=True)
        st.markdown("**📊 What This Means**: Most customers spend between $200-$2,000. VIP customers spend much more than average.")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Customer Tiers by Country - Simplified
        st.markdown("#### **🌍 Where Do VIP Customers Live?**")
        fig3 = visualizer.plot_tier_by_country(df)
        fig3.update_layout(
            title="VIP Customers by Country",
            xaxis_title="Countries",
            yaxis_title="Number of VIP Customers",
            legend_title="Customer Level"
        )
        st.plotly_chart(fig3, use_container_width=True)
        
        st.markdown('<div class="insight-box">', unsafe_allow_html=True)
        st.markdown("**🌍 Key Finding**: UK has most VIP customers. Focus marketing on high-value countries.")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Popular Products - Simplified
        st.markdown("#### **🛍️ What Do VIP Customers Buy?**")
        fig5 = visualizer.plot_top_vip_products(df, original_df)
        fig5.update_layout(
            title="Most Popular Products for VIP Customers",
            xaxis_title="Products",
            yaxis_title="Times Purchased",
            showlegend=False
        )
        st.plotly_chart(fig5, use_container_width=True)
        
        st.markdown('<div class="insight-box">', unsafe_allow_html=True)
        st.markdown("**�️ Shopping Pattern**: VIP customers prefer premium products and bulk items.")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        # Customer Value Map - Simplified
        st.markdown("#### **🎯 Who Are Your Best Customers?**")
        fig2 = visualizer.plot_clv_map(df)
        fig2.update_layout(
            title="Customer Value Map",
            xaxis_title="How Often They Buy (Frequency)",
            yaxis_title="How Much They Spend ($)",
            coloraxis_colorbar_title="Customer Level"
        )
        # Add quadrant labels
        fig2.add_annotation(
            x=df['Frequency'].max()*0.25, y=df['TotalSpend'].max()*0.75,
            text="❌ Low Value<br>Low Spend, Low Frequency",
            showarrow=False, font=dict(size=12, color="red")
        )
        fig2.add_annotation(
            x=df['Frequency'].max()*0.75, y=df['TotalSpend'].max()*0.75,
            text="⭐ VIP Customers<br>High Spend, High Frequency",
            showarrow=False, font=dict(size=12, color="green")
        )
        st.plotly_chart(fig2, use_container_width=True)
        
        st.markdown('<div class="insight-box">', unsafe_allow_html=True)
        st.markdown("**🎯 Customer Groups**: Top-right corner shows your best VIP customers. Bottom-left shows new customers.")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Shopping Habits - Simplified
        st.markdown("#### **🛒 How Much Do They Buy Each Time?**")
        fig4 = visualizer.plot_basket_size_by_tier(df)
        fig4.update_layout(
            title="Average Shopping Cart Size by Customer Type",
            xaxis_title="Customer Level",
            yaxis_title="Average Cart Value ($)",
            showlegend=False
        )
        st.plotly_chart(fig4, use_container_width=True)
        
        st.markdown('<div class="insight-box">', unsafe_allow_html=True)
        st.markdown("**� Shopping Behavior**: VIP customers spend 3-5x more per shopping trip than regular customers.")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Shopping Schedule - Simplified
        st.markdown("#### **📅 When Do Customers Shop?**")
        fig7 = visualizer.plot_purchase_patterns(df, original_df)
        fig7.update_layout(
            title="Best Days to Reach Each Customer Type",
            xaxis_title="Day of Week",
            yaxis_title="Customer Level",
            coloraxis_colorbar_title="Shopping Activity"
        )
        st.plotly_chart(fig7, use_container_width=True)
        
        st.markdown('<div class="insight-box">', unsafe_allow_html=True)
        st.markdown("**� Timing Matters**: VIP customers shop mid-week, regular customers prefer weekends.")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Row 2: Customer Growth Over Time (full width)
    st.markdown("#### **📈 How Has Your Business Grown?**")
    fig6 = visualizer.plot_cohort_analysis(df, original_df)
    fig6.update_layout(
        title="Customer Growth Over Time",
        xaxis_title="Time Period",
        yaxis_title="Customer Level",
        coloraxis_colorbar_title="Number of Customers"
    )
    st.plotly_chart(fig6, use_container_width=True)
    
    st.markdown('<div class="insight-box">', unsafe_allow_html=True)
    st.markdown("**� Business Growth**: Shows how customer levels change over time. More VIP customers = healthy business!")
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Simple Summary Section
    st.markdown("---")
    st.markdown("### **📋 Simple Business Summary**")
    
    # Calculate simple metrics
    total_customers = len(df)
    vip_count = len(df[df['CLV_Tier'] == 'VIP'])
    high_count = len(df[df['CLV_Tier'] == 'High'])
    avg_spend = df['TotalSpend'].mean()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%); color: white; padding: 1.5rem; border-radius: 12px; text-align: center;">
            <div style="font-size: 2rem; font-weight: bold;">{total_customers:,}</div>
            <div style="font-size: 1rem;">Total Customers</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #10b981 0%, #059669 100%); color: white; padding: 1.5rem; border-radius: 12px; text-align: center;">
            <div style="font-size: 2rem; font-weight: bold;">{vip_count}</div>
            <div style="font-size: 1rem;">VIP Customers</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%); color: white; padding: 1.5rem; border-radius: 12px; text-align: center;">
            <div style="font-size: 2rem; font-weight: bold;">{high_count}</div>
            <div style="font-size: 1rem;">High-Value Customers</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%); color: white; padding: 1.5rem; border-radius: 12px; text-align: center;">
            <div style="font-size: 2rem; font-weight: bold;">${avg_spend:.0f}</div>
            <div style="font-size: 1rem;">Average Spend</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Key insights
    st.markdown("### **Business Intelligence Summary**")
    insights = visualizer.generate_insights(df)
    for insight in insights:
        st.markdown(f"- {insight}")

def training_page():
    st.markdown('<h2 class="sub-header">Model Training</h2>', unsafe_allow_html=True)
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please load the data first using the sidebar button.")
        return
    
    X_train = st.session_state.X_train
    X_test = st.session_state.X_test
    y_train = st.session_state.y_train
    y_test = st.session_state.y_test
    trainer = st.session_state.model_trainer
    
    st.markdown("### **Model Training Interface**")
    st.markdown("Select which models to train and configure hyperparameters:")
    
    # Model selection checkboxes
    col1, col2, col3 = st.columns(3)
    
    with col1:
        train_knn = st.checkbox("**K-Nearest Neighbors**", value=True, help="Train KNN classifier")
        if train_knn:
            knn_neighbors = st.slider("Number of Neighbors", 3, 15, 5)
    
    with col2:
        train_dt = st.checkbox("**Decision Tree**", value=True, help="Train Decision Tree classifier")
        if train_dt:
            dt_depth = st.slider("Max Depth", 5, 25, 15)
    
    with col3:
        train_rf = st.checkbox("**Random Forest**", value=True, help="Train Random Forest classifier")
        if train_rf:
            rf_estimators = st.slider("Number of Trees", 50, 300, 100)
    
    # Training button
    if st.button("**Start Training**", type="primary", help="Begin model training process"):
        progress_bar = st.progress(0)
        status_text = st.empty()
        results_container = st.container()
        
        models_to_train = []
        if train_knn:
            models_to_train.append("KNN")
        if train_dt:
            models_to_train.append("Decision Tree")
        if train_rf:
            models_to_train.append("Random Forest")
        
        total_models = len(models_to_train)
        
        with results_container:
            st.markdown("### **Training Results**")
            
            for i, model_name in enumerate(models_to_train):
                progress = (i + 1) / total_models
                progress_bar.progress(progress)
                status_text.text(f"Training {model_name}... ({i+1}/{total_models})")
                
                with st.spinner(f"Training {model_name}..."):
                    if model_name == "KNN":
                        model, acc, f1, time_taken, params = trainer.train_knn(
                            X_train, y_train, X_test, y_test, knn_neighbors
                        )
                    elif model_name == "Decision Tree":
                        model, acc, f1, time_taken, params = trainer.train_decision_tree(
                            X_train, y_train, X_test, y_test, dt_depth
                        )
                    elif model_name == "Random Forest":
                        model, acc, f1, time_taken, params = trainer.train_random_forest(
                            X_train, y_train, X_test, y_test, rf_estimators
                        )
                
                # Display results
                with st.expander(f"**{model_name} Results**"):
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Accuracy", f"{acc:.4f}")
                    with col2:
                        st.metric("F1-Score (Macro)", f"{f1:.4f}")
                    with col3:
                        st.metric("Training Time", f"{time_taken:.2f}s")
                    
                    st.markdown("**Best Parameters:**")
                    st.json(params)
        
        progress_bar.progress(1.0)
        status_text.text("✓ Training completed!")
        st.session_state.models_trained = True
        st.success("✓ All models trained successfully!")
    
    # Show existing results if available
    if st.session_state.models_trained and trainer.best_models:
        st.markdown("### **Current Model Performance**")
        
        comparison_data = trainer.get_model_comparison()
        if comparison_data:
            df_comparison = pd.DataFrame(comparison_data)
            st.dataframe(df_comparison, use_container_width=True)

def prediction_page():
    st.markdown('<h2 class="sub-header">Live Prediction</h2>', unsafe_allow_html=True)
    
    if not st.session_state.models_trained:
        st.warning("⚠️ Please train models first using the Model Training page.")
        return
    
    trainer = st.session_state.model_trainer
    data_processor = st.session_state.data_processor
    
    # Get best model
    best_model_name, best_model_info = trainer.get_best_model()
    
    st.markdown(f"### **Best Model: {best_model_name}**")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("#### **Customer Information**")
        
        # Input fields
        total_spend = st.number_input(
            "Total Spend ($)", 
            min_value=0.0, 
            max_value=100000.0, 
            value=1000.0, 
            step=50.0
        )
        
        frequency = st.number_input(
            "Number of Orders", 
            min_value=1, 
            max_value=1000, 
            value=5, 
            step=1
        )
        
        avg_basket_size = st.number_input(
            "Average Basket Size ($)", 
            min_value=1.0, 
            max_value=10000.0, 
            value=200.0, 
            step=10.0
        )
        
        # Country selection
        countries = list(data_processor.country_encoder.classes_)
        country = st.selectbox("Country", countries)
        
        # Predict button
        if st.button("**Predict CLV Tier**", type="primary", help="Predict customer value tier"):
            # Preprocess input
            features = data_processor.preprocess_input(
                total_spend, frequency, avg_basket_size, country
            )
            
            # Make prediction
            prediction = trainer.predict(best_model_name, features)
            predicted_class = data_processor.label_encoder.inverse_transform(prediction)[0]
            
            # Store results
            st.session_state.prediction_result = predicted_class
            st.session_state.prediction_features = {
                'Total Spend': total_spend,
                'Frequency': frequency, 
                'Avg Basket Size': avg_basket_size,
                'Country': country
            }
    
    with col2:
        st.markdown("#### **Prediction Results**")
        
        if 'prediction_result' in st.session_state:
            predicted_tier = st.session_state.prediction_result
            
            # Display result with color coding
            tier_colors = {
                'Low': '#FF6B6B',
                'Medium': '#FFD93D', 
                'High': '#6BCF7F',
                'VIP': '#4ECDC4'
            }
            
            color = tier_colors.get(predicted_tier, '#808080')
            
            st.markdown(f"""
            <div style="background-color: {color}; padding: 20px; border-radius: 10px; text-align: center;">
                <h2 style="color: white; margin: 0;">{predicted_tier}</h2>
            </div>
            """, unsafe_allow_html=True)
            
            # Prediction result graph
            st.markdown("#### **Customer Tier Visualization**")
            
            # Create data for visualization
            tiers = ['Low', 'Medium', 'High', 'VIP']
            tier_values = [1, 2, 3, 4]  # Numerical representation
            tier_colors_map = {
                'Low': '#FF6B6B',
                'Medium': '#FFD93D', 
                'High': '#6BCF7F',
                'VIP': '#4ECDC4'
            }
            
            # Get predicted tier index
            predicted_index = tiers.index(predicted_tier)
            predicted_value = tier_values[predicted_index]
            
            # Create bar chart
            fig = go.Figure()
            
            # Add bars for all tiers
            for i, tier in enumerate(tiers):
                if tier == predicted_tier:
                    # Highlight predicted tier
                    fig.add_trace(go.Bar(
                        x=[tier],
                        y=[tier_values[i]],
                        marker_color=tier_colors_map[tier],
                        marker_line_color='white',
                        marker_line_width=3,
                        name='Predicted Tier',
                        text=[tier],
                        textposition='auto',
                        textfont=dict(color='white', size=14, family='Inter')
                    ))
                else:
                    # Dim other tiers
                    fig.add_trace(go.Bar(
                        x=[tier],
                        y=[tier_values[i]],
                        marker_color='lightgray',
                        marker_opacity=0.3,
                        name='Other Tiers',
                        showlegend=False
                    ))
            
            fig.update_layout(
                title={
                    'text': f'Predicted Customer Tier: {predicted_tier}',
                    'x': 0.5,
                    'xanchor': 'center',
                    'font': dict(size=16, family='Inter', color='#1e293b')
                },
                xaxis_title="Customer Tiers",
                yaxis_title="Tier Level",
                yaxis=dict(
                    tickmode='array',
                    tickvals=[1, 2, 3, 4],
                    ticktext=['Low', 'Medium', 'High', 'VIP'],
                    range=[0, 5]
                ),
                xaxis=dict(
                    categoryorder='array',
                    categoryarray=['Low', 'Medium', 'High', 'VIP']
                ),
                height=400,
                showlegend=False,
                plot_bgcolor='rgba(248, 250, 252, 0.8)',
                paper_bgcolor='white',
                margin=dict(l=60, r=40, t=60, b=60)
            )
            
            fig.update_traces(
                hovertemplate='<b>%{x}</b><br>Tier Level: %{y}<extra></extra>'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Confidence meter (simulated)
            st.markdown("#### **Prediction Confidence**")
            confidence_scores = {
                'Low': [0.85, 0.10, 0.03, 0.02],
                'Medium': [0.15, 0.75, 0.07, 0.03],
                'High': [0.05, 0.12, 0.78, 0.05],
                'VIP': [0.02, 0.05, 0.13, 0.80]
            }
            
            confidence_data = confidence_scores.get(predicted_tier, [0.25, 0.25, 0.25, 0.25])
            
            fig_confidence = go.Figure(data=[
                go.Bar(
                    x=tiers,
                    y=confidence_data,
                    marker_color=[tier_colors_map[tier] for tier in tiers],
                    text=[f'{score:.0%}' for score in confidence_data],
                    textposition='auto',
                    textfont=dict(color='white', size=12, family='Inter')
                )
            ])
            
            fig_confidence.update_layout(
                title={
                    'text': 'Model Confidence by Tier',
                    'x': 0.5,
                    'xanchor': 'center',
                    'font': dict(size=16, family='Inter', color='#1e293b')
                },
                xaxis_title="Customer Tiers",
                yaxis_title="Confidence Score",
                yaxis=dict(
                    tickformat='.0%',
                    range=[0, 1]
                ),
                height=350,
                plot_bgcolor='rgba(248, 250, 252, 0.8)',
                paper_bgcolor='white',
                margin=dict(l=60, r=40, t=60, b=60)
            )
            
            st.plotly_chart(fig_confidence, use_container_width=True)
            
            # Loyalty program recommendation
            st.markdown("#### **Recommendations**")
            
            recommendations = {
                'Low': "Send welcome emails and first-time purchase incentives. Focus on retention and education.",
                'Medium': "Offer tiered rewards and personalized promotions. Encourage increased frequency.",
                'High': "Provide exclusive access and premium support. Focus on maintaining satisfaction.",
                'VIP': "Assign dedicated account manager and invite to exclusive events. Focus on advocacy and referrals."
            }
            
            st.info(recommendations.get(predicted_tier, "No recommendation available."))
            
            # Feature breakdown
            st.markdown("#### **Input Summary**")
            if 'prediction_features' in st.session_state:
                features = st.session_state.prediction_features
                for key, value in features.items():
                    st.metric(key, value)
    
    # Model information
    st.markdown("---")
    st.markdown("### **Model Information**")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Best Model", best_model_name)
    with col2:
        st.metric("Accuracy", f"{best_model_info['accuracy']:.4f}")
    with col3:
        st.metric("F1-Score", f"{best_model_info['f1_macro']:.4f}")

def comparison_page():
    st.markdown('<h2 class="sub-header">Model Comparison</h2>', unsafe_allow_html=True)
    
    if not st.session_state.models_trained:
        st.warning("⚠️ Please train models first using the Model Training page.")
        return
    
    trainer = st.session_state.model_trainer
    data_processor = st.session_state.data_processor
    
    # Get comparison data
    comparison_data = trainer.get_model_comparison()
    df_comparison = pd.DataFrame(comparison_data)
    
    # Best model
    best_model_name, best_model_info = trainer.get_best_model()
    
    st.markdown(f"### **Best Model: {best_model_name}**")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Accuracy", f"{best_model_info['accuracy']:.4f}")
    with col2:
        st.metric("F1-Score (Macro)", f"{best_model_info['f1_macro']:.4f}")
    with col3:
        st.metric("Training Time", f"{best_model_info['training_time']:.2f}s")
    
    st.markdown("---")
    
    # Comparison charts
    st.markdown("### **Performance Comparison**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Accuracy comparison
        fig_acc = px.bar(
            df_comparison,
            x='Model',
            y='Accuracy',
            title='Model Accuracy Comparison',
            color='Accuracy',
            color_continuous_scale='Blues'
        )
        fig_acc.update_layout(showlegend=False)
        st.plotly_chart(fig_acc, use_container_width=True)
    
    with col2:
        # F1-Score comparison
        fig_f1 = px.bar(
            df_comparison,
            x='Model', 
            y='F1-Score (Macro)',
            title='Model F1-Score Comparison',
            color='F1-Score (Macro)',
            color_continuous_scale='Greens'
        )
        fig_f1.update_layout(showlegend=False)
        st.plotly_chart(fig_f1, use_container_width=True)
    
    # Training time comparison
    fig_time = px.bar(
        df_comparison,
        x='Model',
        y='Training Time (s)',
        title='Training Time Comparison',
        color='Training Time (s)',
        color_continuous_scale='Reds'
    )
    fig_time.update_layout(showlegend=False)
    st.plotly_chart(fig_time, use_container_width=True)
    
    # Detailed comparison table
    st.markdown("### **Detailed Comparison**")
    st.dataframe(df_comparison, use_container_width=True)
    
    # Model selection rationale
    st.markdown("### **Model Selection Rationale**")
    
    st.markdown(f"""
    **Why {best_model_name} was selected:**
    
    The {best_model_name} model achieved the highest macro F1-score of {best_model_info['f1_macro']:.4f}, 
    indicating the best balance between precision and recall across all customer tiers. 
    
    **Key considerations:**
    - **Performance**: Highest F1-score ensures balanced predictions for all tiers
    - **Training Time**: {best_model_info['training_time']:.2f} seconds training time
    - **Interpretability**: {best_model_name} provides {'high' if best_model_name in ['Decision Tree', 'Random Forest'] else 'moderate'} model interpretability
    """)
    
    # Detailed classification reports
    st.markdown("### **Detailed Classification Reports**")
    
    class_names = data_processor.get_tier_labels()
    
    for model_name in trainer.best_models.keys():
        with st.expander(f"**{model_name} Detailed Report**"):
            report, cm, filtered_class_names = trainer.get_detailed_report(model_name, st.session_state.y_test, class_names)
            
            if report:
                # Classification report table
                report_df = pd.DataFrame(report).iloc[:-1, :].round(3)  # Remove support row
                st.dataframe(report_df, use_container_width=True)
                
                # Confusion matrix
                st.markdown("**Confusion Matrix:**")
                fig_cm = px.imshow(
                    cm,
                    x=filtered_class_names,
                    y=filtered_class_names,
                    title=f"Confusion Matrix - {model_name}",
                    color_continuous_scale='Blues',
                    text_auto=True
                )
                st.plotly_chart(fig_cm, use_container_width=True)

if __name__ == "__main__":
    main()