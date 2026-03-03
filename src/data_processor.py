import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import os

class DataProcessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.country_encoder = LabelEncoder()
        
    def load_data(self):
        """Load and clean the Online Retail II dataset"""
        base_path = os.path.dirname(os.path.dirname(__file__))
        file_path = os.path.join(base_path, "data", "online_retail_II.csv")
        
        df = pd.read_csv(file_path)
        
        # Data cleaning
        df = df.dropna(subset=["Customer ID"])
        df = df[~df["Invoice"].astype(str).str.startswith("C")]  # Remove cancellations
        df = df[df["Quantity"] > 0]  # Remove negative quantities
        df = df[df["Price"] > 0]  # Remove negative prices
        
        # Convert date column
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
        
        # Calculate total amount
        df["TotalAmount"] = df["Quantity"] * df["Price"]
        
        return df
    
    def create_customer_features(self, df):
        """Create customer-level features for CLV analysis"""
        customer_features = df.groupby("Customer ID").agg({
            "TotalAmount": ["sum", "mean", "count"],
            "Quantity": ["sum", "mean"],
            "Invoice": "nunique",
            "Country": "first"
        }).round(2)
        
        # Flatten column names
        customer_features.columns = [
            "TotalSpend", "AvgOrderValue", "OrderCount", 
            "TotalQuantity", "AvgQuantity", "UniqueInvoices", "Country"
        ]
        
        # Calculate additional features
        customer_features["AvgBasketSize"] = customer_features["TotalSpend"] / customer_features["UniqueInvoices"]
        customer_features["Frequency"] = customer_features["UniqueInvoices"]
        
        # Select relevant features
        features = customer_features[[
            "TotalSpend", "Frequency", "AvgBasketSize", "Country"
        ]].reset_index()
        
        return features
    
    def apply_clv_clustering(self, features):
        """Apply K-Means clustering to derive CLV tiers"""
        # Prepare features for clustering
        numeric_features = features[["TotalSpend", "Frequency", "AvgBasketSize"]]
        
        # Standardize features
        X_scaled = self.scaler.fit_transform(numeric_features)
        
        # Apply K-Means with 4 clusters (Low, Medium, High, VIP)
        kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(X_scaled)
        
        # Add cluster labels to features
        features["Cluster"] = cluster_labels
        
        # Map clusters to meaningful CLV tiers based on TotalSpend
        cluster_analysis = features.groupby("Cluster")["TotalSpend"].agg(["mean", "count"]).round(2)
        cluster_analysis = cluster_analysis.sort_values("mean")
        
        # Map clusters to tiers
        tier_mapping = {
            cluster_analysis.index[0]: "Low",
            cluster_analysis.index[1]: "Medium", 
            cluster_analysis.index[2]: "High",
            cluster_analysis.index[3]: "VIP"
        }
        
        features["CLV_Tier"] = features["Cluster"].map(tier_mapping)
        
        # Store the model and mappings
        self.kmeans = kmeans
        self.tier_mapping = tier_mapping
        
        return features, cluster_analysis
    
    def prepare_training_data(self, features):
        """Prepare data for supervised learning"""
        # Encode categorical variables
        features["Country_Encoded"] = self.country_encoder.fit_transform(features["Country"])
        
        # Prepare features and target
        X = features[["TotalSpend", "Frequency", "AvgBasketSize", "Country_Encoded"]]
        y = self.label_encoder.fit_transform(features["CLV_Tier"])
        
        # Check class distribution
        unique_classes, class_counts = np.unique(y, return_counts=True)
        min_class_count = min(class_counts)
        
        # Use stratified split only if all classes have at least 2 members
        if min_class_count >= 2:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
        else:
            # Use regular split if stratification is not possible
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
        
        return X_train, X_test, y_train, y_test
    
    def get_feature_names(self):
        """Get feature names for prediction"""
        return ["TotalSpend", "Frequency", "AvgBasketSize", "Country_Encoded"]
    
    def get_tier_labels(self):
        """Get CLV tier labels"""
        return list(self.label_encoder.classes_)
    
    def get_country_mapping(self):
        """Get country encoding mapping"""
        return dict(zip(self.country_encoder.classes_, self.country_encoder.transform(self.country_encoder.classes_)))
    
    def preprocess_input(self, total_spend, frequency, avg_basket_size, country):
        """Preprocess user input for prediction"""
        # Encode country
        if country not in self.country_encoder.classes_:
            # Handle unknown country by assigning to most common country
            country = self.country_encoder.classes_[0]
        
        country_encoded = self.country_encoder.transform([country])[0]
        
        # Create feature array
        features = np.array([[total_spend, frequency, avg_basket_size, country_encoded]])
        
        return features
