# Customer Value Level Classifier

A comprehensive machine learning application that classifies customers into lifetime value tiers (Low/Medium/High/VIP) based on their purchasing behavior.

## 🎯 Project Overview

This project demonstrates an end-to-end machine learning workflow for Customer Lifetime Value (CLV) classification using the Online Retail II dataset from UCI. The application uses unsupervised learning (K-Means) to derive customer tiers and supervised learning (KNN, Decision Tree, Random Forest) for prediction.

## 📊 Features

### 5-Page Streamlit Application
1. **Home**: Project overview and team information
2. **EDA**: 7 interactive visualizations with business insights
3. **Model Training**: Real-time training with hyperparameter tuning
4. **Prediction**: Live customer tier prediction with recommendations
5. **Model Comparison**: Comprehensive performance analysis

### Machine Learning Pipeline
- **Data Processing**: Cleaning, feature engineering, and preprocessing
- **Clustering**: K-Means for CLV tier derivation
- **Classification**: Three supervised models with hyperparameter optimization
- **Evaluation**: Accuracy, macro F1-score, and confusion matrices

### Interactive Visualizations
1. Total spend distribution histogram
2. CLV map (frequency vs. monetary value)
3. CLV tier breakdown by country
4. Basket size analysis by tier
5. Top VIP products
6. Cohort analysis over time
7. Purchase patterns heatmap

## 🛠️ Installation

1. Clone the repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
streamlit run app.py
```

## 📁 Project Structure

```
Customer_Value_Classifier/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── data/
│   └── online_retail_II.csv  # Dataset
├── src/
│   ├── data_processor.py  # Data loading and preprocessing
│   ├── eda_visualizer.py  # EDA visualization functions
│   └── model_trainer.py   # Model training and evaluation
├── pages/                 # Streamlit pages (if using multipage)
├── models/                # Trained model storage
└── notebooks/             # Jupyter notebooks for development
```

## 🎮 How to Use

1. **Load Data**: Click "🔄 Load/Reset Data" in the sidebar
2. **Explore**: Navigate to EDA page to view interactive visualizations
3. **Train Models**: Configure hyperparameters and train classification models
4. **Predict**: Use the prediction interface to classify new customers
5. **Compare**: View detailed model performance comparisons

## 🤖 Machine Learning Models

### K-Nearest Neighbors (KNN)
- Hyperparameters: n_neighbors, weights, metric
- Best for: Local patterns and non-linear relationships

### Decision Tree
- Hyperparameters: max_depth, min_samples_split, criterion
- Best for: Interpretability and feature importance

### Random Forest
- Hyperparameters: n_estimators, max_depth, min_samples_leaf
- Best for: High accuracy and robust performance

## 📈 Evaluation Metrics

- **Accuracy**: Overall prediction correctness
- **Macro F1-Score**: Balanced measure across all classes
- **Silhouette Score**: Clustering quality (for K-Means)
- **Confusion Matrix**: Detailed classification results

## 🎯 Business Applications

- **Tiered Loyalty Programs**: Design targeted rewards for different customer segments
- **Marketing Campaigns**: Focus resources on high-value customer segments
- **Customer Retention**: Identify at-risk customers and implement retention strategies
- **Resource Allocation**: Optimize customer service and support based on value tiers

## 📊 Dataset Information

- **Source**: UCI Machine Learning Repository
- **Size**: 1.07M transactions × 8 columns
- **Period**: 2009-2011
- **Geography**: 38 countries
- **Products**: 4,000+ unique items

## 🔬 Methodology

1. **Data Preprocessing**
   - Remove cancellations and negative values
   - Handle missing customer IDs
   - Calculate total amounts

2. **Feature Engineering**
   - Total spend per customer
   - Order frequency
   - Average basket size
   - Country encoding

3. **Clustering**
   - K-Means with 4 clusters
   - Map clusters to CLV tiers (Low/Medium/High/VIP)

4. **Classification**
   - Train supervised models
   - Hyperparameter optimization
   - Performance evaluation

## 🎨 Key Insights

The application provides business-focused insights including:
- Customer distribution across value tiers
- Geographic patterns in customer value
- Product preferences by customer segment
- Temporal trends in customer behavior
- Day-of-week purchasing patterns

## 🚀 Technologies Used

- **Streamlit**: Interactive web application framework
- **scikit-learn**: Machine learning algorithms
- **Plotly**: Interactive visualizations
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing

## 📚 Learning Outcomes

This project demonstrates:
- End-to-end ML pipeline development
- Unsupervised and supervised learning techniques
- Interactive web application development
- Business-focused data visualization
- Model evaluation and selection
- Feature engineering for classification problems

## � Deployment

This app is deployed on Streamlit Community Cloud: **[Live Demo](https://your-app-name.streamlit.app)**

### Local Development

1. Clone the repository
2. Create virtual environment: `python -m venv customer_value_env`
3. Activate environment: `source customer_value_env/bin/activate` (Mac/Linux) or `customer_value_env\Scripts\activate` (Windows)
4. Install dependencies: `pip install -r requirements.txt`
5. Run the app: `streamlit run app.py`

### Streamlit Community Cloud Deployment

The app is automatically deployed from the main branch. The deployment includes:
- **Requirements**: All dependencies specified in `requirements.txt`
- **Data**: Online Retail II dataset in `data/` folder
- **Configuration**: Streamlit config in `.streamlit/config.toml`

## �👥 Team

Data Science Team Project demonstrating practical ML application development and business intelligence.
