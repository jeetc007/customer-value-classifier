import streamlit as st
import sys
import os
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
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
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
    
    /* Sidebar enhancements */
    .css-1d391kg {
        background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
        border-right: 1px solid #e2e8f0;
        padding: 0.5rem;
    }
    
    /* Remove all borders and containers from sidebar elements */
    .sidebar-section {
        background: transparent !important;
        border-radius: 0 !important;
        padding: 0 !important;
        margin: 0.5rem 0 !important;
        border: none !important;
        box-shadow: none !important;
    }
    
    /* Enhanced sidebar titles */
    .sidebar-title {
        color: #1e40af;
        font-size: 1.2rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        text-align: center;
        padding: 1rem 0 0.5rem 0;
    }
    
    .sidebar-subtitle {
        color: #64748b;
        font-size: 0.9rem;
        text-align: center;
        margin-bottom: 1rem;
        padding-bottom: 1rem;
        border-bottom: 1px solid #e2e8f0;
    }
    
    /* Clean section headers */
    .section-header {
        color: #1e293b;
        font-size: 0.95rem;
        font-weight: 600;
        margin: 1.5rem 0 0.75rem 0;
        padding: 0;
    }
    
    /* Professional radio buttons without containers */
    .stRadio > div[role="radiogroup"] {
        background: transparent !important;
        border: none !important;
        padding: 0 !important;
        margin: 0 !important;
    }
    
    .stRadio > div[role="radiogroup"] > label {
        background: linear-gradient(145deg, #ffffff 0%, #f8fafc 100%);
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin: 0.25rem 0;
        transition: all 0.3s ease;
        font-weight: 500;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
    }
    
    .stRadio > div[role="radiogroup"] > label:hover {
        background-color: #f1f5f9;
        border-color: #3b82f6;
        transform: translateY(-1px);
        box-shadow: 0 2px 6px rgba(59, 130, 246, 0.2);
    }
    
    .stRadio > div[role="radiogroup"] > label[data-baseweb="radio-checked"] {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        border-color: #2563eb;
        color: white;
    }
    
    /* Professional buttons */
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 500;
        transition: all 0.3s ease;
        box-shadow: 0 2px 4px rgba(59, 130, 246, 0.2);
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
        transform: translateY(-1px);
        box-shadow: 0 4px 8px rgba(59, 130, 246, 0.3);
    }
    
    /* Professional status indicators */
    .success-indicator {
        color: #10b981;
        font-weight: 500;
    }
    
    .warning-indicator {
        color: #f59e0b;
        font-weight: 500;
    }
    
    .error-indicator {
        color: #ef4444;
        font-weight: 500;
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
    
    # Enhanced sidebar header
    st.sidebar.markdown("""
    <div class='sidebar-title'>🎯 Customer Value Classifier</div>
    <div class='sidebar-subtitle'>Professional ML Analytics Platform</div>
    """, unsafe_allow_html=True)
    
    # Clean navigation section without containers
    st.sidebar.markdown('<div class="section-header">📋 Navigation</div>', unsafe_allow_html=True)
    
    # Page selection using radio buttons
    page = st.sidebar.radio(
        "Select Page:",
        ["Home", "Analysis", "Training", "Prediction", "Comparison"],
        format_func=lambda x: {
            "Home": "🏠 Home",
            "Analysis": "📊 Analysis", 
            "Training": "🤖 Training",
            "Prediction": "🔮 Prediction",
            "Comparison": "📈 Comparison"
        }[x]
    )
    
    # Clean data management section without containers
    st.sidebar.markdown('<div class="section-header">📊 Data Management</div>', unsafe_allow_html=True)
    
    # Professional action buttons
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        if st.button("🔄 Load Data", type="primary", help="Load and process dataset", use_container_width=True):
            loading_triggered = True
    with col2:
        if st.button("🗑️ Clear Cache", help="Clear application cache", use_container_width=True):
            st.cache_data.clear()
            st.sidebar.success("✓ Cache cleared successfully!")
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
                
                st.sidebar.markdown('<div class="success-indicator">✓ Data loaded successfully</div>', unsafe_allow_html=True)
                st.sidebar.info(f"📊 Dataset: {df.shape[0]:,} transactions")
                st.sidebar.info(f"👥 Customers: {features.shape[0]:,}")
                
            except Exception as e:
                st.sidebar.markdown('<div class="error-indicator">✗ Error loading data</div>', unsafe_allow_html=True)
                st.sidebar.error(f"Details: {str(e)}")
    
    # System status variables
    if st.session_state.data_loaded:
        status_color = "#10b981"
        status_text = "✓ System Ready"
        status_details = "Data loaded and features created"
    else:
        status_color = "#f59e0b"
        status_text = "⚠ System Inactive"
        status_details = "Data not loaded"
    
    # Clean system status section without containers
    st.sidebar.markdown('<div class="section-header">📊 System Status</div>', unsafe_allow_html=True)
    
    # Enhanced system status indicator
    st.sidebar.markdown(f"""
    <div style='background: {status_color}; color: white; padding: 0.75rem; border-radius: 8px; text-align: center; margin: 0.5rem 0; box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
        <div style='font-weight: 600; margin-bottom: 0.25rem;'>{status_text}</div>
        <div style='font-size: 0.8rem; opacity: 0.9;'>{status_details}</div>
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
    
    # Visualization selection
    st.markdown("### **Interactive Visualizations**")
    
    viz_options = [
        "Total Spend Distribution",
        "CLV Map (Frequency vs. Monetary)",
        "CLV Tiers by Country", 
        "Basket Size by Tier",
        "Top VIP Products",
        "Cohort Analysis",
        "Purchase Patterns Heatmap"
    ]
    
    selected_viz = st.selectbox("Select a visualization:", viz_options)
    
    if selected_viz == "Total Spend Distribution":
        fig = visualizer.plot_spend_distribution(df)
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown('<div class="insight-box">', unsafe_allow_html=True)
        st.markdown("**Key Insight**: This distribution shows how customers are spread across different spending levels, helping identify natural breakpoints between customer tiers.")
        st.markdown('</div>', unsafe_allow_html=True)
        
    elif selected_viz == "CLV Map (Frequency vs. Monetary)":
        fig = visualizer.plot_clv_map(df)
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown('<div class="insight-box">', unsafe_allow_html=True)
        st.markdown("**Key Insight**: The CLV map reveals customer segments - VIP customers show high frequency and high monetary value, while Low tier customers cluster in bottom-left.")
        st.markdown('</div>', unsafe_allow_html=True)
        
    elif selected_viz == "CLV Tiers by Country":
        fig = visualizer.plot_tier_by_country(df)
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown('<div class="insight-box">', unsafe_allow_html=True)
        st.markdown("**💡 Key Insight**: Geographic distribution of customer tiers helps identify high-value markets for targeted marketing campaigns.")
        st.markdown('</div>', unsafe_allow_html=True)
        
    elif selected_viz == "Basket Size by Tier":
        fig = visualizer.plot_basket_size_by_tier(df)
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown('<div class="insight-box">', unsafe_allow_html=True)
        st.markdown("**💡 Key Insight**: VIP customers tend to have larger average basket sizes, indicating they purchase more items per transaction.")
        st.markdown('</div>', unsafe_allow_html=True)
        
    elif selected_viz == "Top VIP Products":
        fig = visualizer.plot_top_vip_products(df, original_df)
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown('<div class="insight-box">', unsafe_allow_html=True)
        st.markdown("**💡 Key Insight**: Understanding VIP product preferences helps with inventory management and personalized marketing.")
        st.markdown('</div>', unsafe_allow_html=True)
        
    elif selected_viz == "Cohort Analysis":
        fig = visualizer.plot_cohort_analysis(df, original_df)
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown('<div class="insight-box">', unsafe_allow_html=True)
        st.markdown("**💡 Key Insight**: Time-based analysis shows how customer tier composition evolves, revealing retention patterns and business growth.")
        st.markdown('</div>', unsafe_allow_html=True)
        
    elif selected_viz == "Purchase Patterns Heatmap":
        fig = visualizer.plot_purchase_patterns(df, original_df)
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown('<div class="insight-box">', unsafe_allow_html=True)
        st.markdown("**💡 Key Insight**: Day-of-week patterns vary by tier - VIP customers may show different purchasing habits compared to other segments.")
        st.markdown('</div>', unsafe_allow_html=True)
    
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