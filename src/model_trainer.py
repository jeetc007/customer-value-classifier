from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV
import time
import joblib
import numpy as np

class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.best_models = {}
        self.training_history = {}
        
    def train_knn(self, X_train, y_train, X_test, y_test, n_neighbors=5):
        """Train K-Nearest Neighbors classifier"""
        start_time = time.time()
        
        # Hyperparameter grid
        param_grid = {
            'n_neighbors': [3, 5, 7, 9],
            'weights': ['uniform', 'distance'],
            'metric': ['euclidean', 'manhattan']
        }
        
        # Grid search
        knn = KNeighborsClassifier()
        grid_search = GridSearchCV(knn, param_grid, cv=5, scoring='f1_macro', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        # Best model
        best_knn = grid_search.best_estimator_
        predictions = best_knn.predict(X_test)
        
        # Metrics
        accuracy = accuracy_score(y_test, predictions)
        f1_macro = f1_score(y_test, predictions, average='macro')
        
        training_time = time.time() - start_time
        
        # Store results
        self.models['KNN'] = best_knn
        self.best_models['KNN'] = {
            'model': best_knn,
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'training_time': training_time,
            'best_params': grid_search.best_params_,
            'predictions': predictions
        }
        
        return best_knn, accuracy, f1_macro, training_time, grid_search.best_params_
    
    def train_decision_tree(self, X_train, y_train, X_test, y_test, max_depth=None):
        """Train Decision Tree classifier"""
        start_time = time.time()
        
        # Hyperparameter grid
        param_grid = {
            'max_depth': [5, 10, 15, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'criterion': ['gini', 'entropy']
        }
        
        # Grid search
        dt = DecisionTreeClassifier(random_state=42)
        grid_search = GridSearchCV(dt, param_grid, cv=5, scoring='f1_macro', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        # Best model
        best_dt = grid_search.best_estimator_
        predictions = best_dt.predict(X_test)
        
        # Metrics
        accuracy = accuracy_score(y_test, predictions)
        f1_macro = f1_score(y_test, predictions, average='macro')
        
        training_time = time.time() - start_time
        
        # Store results
        self.models['Decision Tree'] = best_dt
        self.best_models['Decision Tree'] = {
            'model': best_dt,
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'training_time': training_time,
            'best_params': grid_search.best_params_,
            'predictions': predictions
        }
        
        return best_dt, accuracy, f1_macro, training_time, grid_search.best_params_
    
    def train_random_forest(self, X_train, y_train, X_test, y_test, n_estimators=100):
        """Train Random Forest classifier"""
        start_time = time.time()
        
        # Hyperparameter grid
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }
        
        # Grid search
        rf = RandomForestClassifier(random_state=42, n_jobs=-1)
        grid_search = GridSearchCV(rf, param_grid, cv=5, scoring='f1_macro', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        # Best model
        best_rf = grid_search.best_estimator_
        predictions = best_rf.predict(X_test)
        
        # Metrics
        accuracy = accuracy_score(y_test, predictions)
        f1_macro = f1_score(y_test, predictions, average='macro')
        
        training_time = time.time() - start_time
        
        # Store results
        self.models['Random Forest'] = best_rf
        self.best_models['Random Forest'] = {
            'model': best_rf,
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'training_time': training_time,
            'best_params': grid_search.best_params_,
            'predictions': predictions
        }
        
        return best_rf, accuracy, f1_macro, training_time, grid_search.best_params_
    
    def get_best_model(self):
        """Get the best model based on macro F1-score"""
        if not self.best_models:
            return None, None
        
        best_model_name = max(self.best_models.keys(), 
                            key=lambda x: self.best_models[x]['f1_macro'])
        
        return best_model_name, self.best_models[best_model_name]
    
    def get_model_comparison(self):
        """Get comparison of all models"""
        if not self.best_models:
            return None
        
        comparison_data = []
        for name, results in self.best_models.items():
            comparison_data.append({
                'Model': name,
                'Accuracy': results['accuracy'],
                'F1-Score (Macro)': results['f1_macro'],
                'Training Time (s)': results['training_time']
            })
        
        return comparison_data
    
    def get_detailed_report(self, model_name, y_test, class_names):
        """Get detailed classification report for a model"""
        if model_name not in self.best_models:
            return None
        
        predictions = self.best_models[model_name]['predictions']
        
        # Get unique classes from both y_test and predictions
        unique_classes = sorted(list(set(y_test) | set(predictions)))
        
        # Filter class_names to only include classes present in data
        filtered_class_names = [class_names[i] for i in unique_classes]
        
        report = classification_report(y_test, predictions, labels=unique_classes, target_names=filtered_class_names, output_dict=True)
        cm = confusion_matrix(y_test, predictions, labels=unique_classes)
        
        return report, cm, filtered_class_names
    
    def save_model(self, model_name, filepath):
        """Save a trained model"""
        if model_name in self.best_models:
            joblib.dump(self.best_models[model_name]['model'], filepath)
            return True
        return False
    
    def load_model(self, filepath):
        """Load a trained model"""
        try:
            return joblib.load(filepath)
        except:
            return None
    
    def predict(self, model_name, X):
        """Make predictions using a trained model"""
        if model_name in self.best_models:
            return self.best_models[model_name]['model'].predict(X)
        return None
