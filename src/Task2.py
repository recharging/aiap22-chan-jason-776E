import numpy as np
import pandas as pd
import sqlite3
import os
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score
import tensorflow as tf
import keras
from keras import optimizers, layers
import matplotlib.pyplot as plt
import seaborn as sns

# Set CUDA_VISIBLE_DEVICES as needed
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# List available GPUs
gpus = tf.config.experimental.list_physical_devices('GPU')
if not gpus:
    raise RuntimeError("No GPU available. Please ensure a compatible GPU is installed.")

# Optional: Limit TensorFlow to only the specified GPU and not allocate memory on the CPU
try:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    tf.config.set_visible_devices(gpus[0], 'GPU')

except RuntimeError as e:
    print(f"Error occurred: {e}")

# Check if TensorFlow can solely run on the GPU
@tf.function
def test_gpu():
    with tf.device("/GPU:0"):
        a = tf.constant([1.0, 2.0, 3.0])
        return a

# Run a test operation
result = test_gpu()
print("Tensor result (should be on GPU):", result)

# Check TensorFlow and Keras versions
print("Using TensorFlow version " + str(tf.__version__))
print("Using Keras version " + str(keras.__version__))

# Connecting to database
conn = sqlite3.connect('data/phishing.db')
cursor = conn.cursor()
cursor.execute('SELECT * FROM phishing_data')  
cols = [column[0] for column in cursor.description]

# Converting database into DataFrame
phishing = pd.DataFrame.from_records(data=cursor.fetchall(), columns=cols)
phishing.set_index('Unnamed: 0', inplace=True)

## Data Sanitization
# Create a copy of the original DataFrame
phishing_processed = phishing.copy()

# Drop rows where 'NoOfImage' is negative
phishing_processed = phishing_processed[phishing_processed['NoOfImage'] >= 0]

# Clean 'Industry' column
phishing_processed['Industry'] = phishing_processed['Industry'].astype(str).replace('eCommerce ', 'eCommerce')
phishing_processed['Industry'] = phishing_processed['Industry'].astype('category')
phishing_processed['HostingProvider'] = phishing_processed['HostingProvider'].astype('category')

# Define numerical and categorical columns
numerical_columns = ['LineOfCode', 'LargestLineLength', 'NoOfURLRedirect', 'NoOfSelfRedirect',
                     'NoOfPopup', 'NoOfiFrame', 'NoOfImage', 'NoOfSelfRef', 'NoOfExternalRef', 
                     'DomainAgeMonths']
categorical_columns = [col for col in phishing_processed.columns if col not in numerical_columns]

# Create DataFrames for processing
# This is where we define phishing_LineOfCode
phishing_LineOfCode = phishing_processed[phishing_processed['LineOfCode'].notna()]
phishing_LineOfCodeNaN = phishing_processed[phishing_processed['LineOfCode'].isna()].copy()
phishing_LineOfCodeNaN.drop(columns='LineOfCode', inplace=True)

class DatabaseConnector:
    def __init__(self, db_path):
        self.db_path = db_path
        self.connection = None
        self.cursor = None

    def connect(self):
        self.connection = sqlite3.connect(self.db_path)
        self.cursor = self.connection.cursor()

    def fetch_data(self, query):
        self.cursor.execute(query)
        cols = [column[0] for column in self.cursor.description]
        return pd.DataFrame.from_records(data=self.cursor.fetchall(), columns=cols)

    def close(self):
        if self.connection:
            self.connection.close()


class DataCleaner:
    def __init__(self, data):
        self.data = data

    def sanitize(self):
        # Drop rows where 'NoOfImage' is negative
        self.data = self.data[self.data['NoOfImage'] >= 0].copy()  # Use .copy() to ensure we work on a copy

        # Clean 'Industry' column using .loc to avoid SettingWithCopyWarning
        self.data.loc[:, 'Industry'] = (
            self.data['Industry']
            .astype(str)
            .replace('eCommerce ', 'eCommerce')
            .astype('category')
        )
        
        self.data.loc[:, 'HostingProvider'] = self.data['HostingProvider'].astype('category')
        return self.data


class DataPreprocessor:
    def __init__(self, data, cat_cols, numerical_columns, target_column):
        self.data = data
        self.cat_cols = cat_cols
        self.numerical_columns = numerical_columns
        self.target_column = target_column
        self.label_encoder = LabelEncoder()

    def encode_categorical_columns(self):
        for cat_col in self.cat_cols:
            if self.data[cat_col].nunique() <= 2:
                # Use .loc to avoid SettingWithCopyWarning
                self.data.loc[:, cat_col] = self.label_encoder.fit_transform(self.data[cat_col])
            else:
                self.data = pd.get_dummies(self.data, columns=[cat_col], drop_first=True)

    def normalize_numerical_features(self):
        scaler = StandardScaler()
        self.data[self.numerical_columns] = scaler.fit_transform(self.data[self.numerical_columns])

    def separate_features_labels(self):
        X = self.data.drop(columns=self.target_column)
        y = self.data[self.target_column]
        return X, y

    def create_subsets(self):
        # Create DataFrames for processing
        phishing_LineOfCode = self.data[self.data['LineOfCode'].notna()]
        phishing_LineOfCodeNaN = self.data[self.data['LineOfCode'].isna()].copy()
        phishing_LineOfCodeNaN.drop(columns='LineOfCode', inplace=True)
        return phishing_LineOfCode, phishing_LineOfCodeNaN


class ModelEvaluator:
    def __init__(self, models):
        self.models = models
        self.metrics = []

    def evaluate(self, X_train, y_train, X_test, y_test):
        f1_scores = {}
        
        for model_name, model in self.models.items():
            if isinstance(model, keras.Sequential):
                self.evaluate_neural_network(model, X_train, y_train, X_test, y_test, model_name, f1_scores)
            else:
                self.evaluate_other_models(model, X_train, y_train, X_test, y_test, model_name, f1_scores)

        return f1_scores

    def evaluate_neural_network(self, model, X_train, y_train, X_test, y_test, model_name, f1_scores):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = []
        accuracies = []
        
        # To store the training history
        all_histories = []

        for train_index, val_index in cv.split(X_train, y_train):
            X_train_fold, X_val_fold = X_train.iloc[train_index], X_train.iloc[val_index]
            y_train_fold, y_val_fold = y_train.iloc[train_index], y_train.iloc[val_index]

            # Fit the model
            history = model.fit(X_train_fold, y_train_fold, epochs=20, batch_size=32, 
                                validation_data=(X_val_fold, y_val_fold), verbose=0)
            all_histories.append(history.history)  # Save history for each fold

        # Aggregate metrics for visualization
        mean_accuracy = [0] * 20
        mean_val_accuracy = [0] * 20
        mean_loss = [0] * 20
        mean_val_loss = [0] * 20
        
        for history in all_histories:
            for i in range(20):
                mean_accuracy[i] += history['accuracy'][i] / 5
                mean_val_accuracy[i] += history['val_accuracy'][i] / 5
                mean_loss[i] += history['loss'][i] / 5
                mean_val_loss[i] += history['val_loss'][i] / 5

        # Plotting training and validation accuracy and loss
        epochs = range(1, 21)  # Assuming 20 epochs
        plt.figure(figsize=(14, 5))

        # Accuracy plot
        plt.subplot(1, 2, 1)
        plt.plot(epochs, mean_accuracy, label='Training Accuracy')
        plt.plot(epochs, mean_val_accuracy, label='Validation Accuracy')
        plt.title('Training and Validation Accuracy')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.legend()

        # Loss plot
        plt.subplot(1, 2, 2)
        plt.plot(epochs, mean_loss, label='Training Loss')
        plt.plot(epochs, mean_val_loss, label='Validation Loss')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()

        plt.tight_layout()
        plt.show()

        # Predictions on the test set
        y_pred = model.predict(X_test)
        y_pred = (y_pred > 0.5).astype(int)  # Binary classification threshold

        # Store accuracy, precision, recall
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        # Store all metrics in f1_scores
        f1_scores[model_name] = {
            'f1': f1,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall
        }

        # Append to metrics list
        self.metrics.append({
            'Model': model_name,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1,
            'Train Accuracy': np.mean(accuracies)
        })

    def evaluate_other_models(self, model, X_train, y_train, X_test, y_test, model_name, f1_scores):
        pipeline = Pipeline(steps=[('classifier', model)])
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='f1')
        average_f1 = scores.mean()

        # Collect accuracy and other metrics as well
        y_pred = pipeline.fit(X_train, y_train).predict(X_test)
        report = classification_report(y_test, y_pred, output_dict=True)

        precision = report['1']['precision'] if '1' in report else 0
        recall = report['1']['recall'] if '1' in report else 0
        
        # Store all metrics in f1_scores
        f1_scores[model_name] = {
            'f1': average_f1,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision,
            'recall': recall
        }

        self.metrics.append({
            'Model': model_name,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': average_f1,
            'Train Accuracy': None,
        })

    def plot_metrics(self):
        metrics_df = pd.DataFrame(self.metrics)
        fig, ax = plt.subplots(figsize=(12, 8))
        metrics_df.set_index('Model')[['Precision', 'Recall', 'F1 Score', 'Train Accuracy']].plot(kind='bar', ax=ax)
        plt.title('Model Performance Metrics')
        plt.ylabel('Scores')
        plt.xticks(rotation=45)
        plt.legend(loc='lower right')
        plt.ylim(0, 1)
        plt.grid(axis='y')
        plt.tight_layout()
        plt.show()


class ModelTrainer:
    def __init__(self, best_model, X_train, y_train):
        self.best_model = best_model
        self.X_train = X_train
        self.y_train = y_train

    def fit(self):
        if isinstance(self.best_model, keras.Sequential):
            return self.best_model.fit(self.X_train, self.y_train, epochs=20, batch_size=32, validation_split=0.2, verbose=1)
        else:
            pipeline = Pipeline(steps=[('classifier', self.best_model)])
            return pipeline.fit(self.X_train, self.y_train)


class ModelPredictor:
    def __init__(self, model, X_train, X_test, y_test):
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.y_test = y_test

    def predict(self):
        if isinstance(self.model, keras.Sequential):
            y_pred_prob = self.model.predict(self.X_test)
            y_pred = (y_pred_prob > 0.5).astype("int32")
        else:
            y_pred = self.model.predict(self.X_test)
        return y_pred

    def generate_classification_report(self, y_pred, model_name):
        report = classification_report(self.y_test, y_pred, output_dict=True)
        precision = report['1']['precision']
        recall = report['1']['recall']
        f1 = report['1']['f1-score']
        
        print(f'\nClassification Report for best model, {model_name}:')
        print(f'Precision: {precision:.4f}')
        print(f'Recall: {recall:.4f}')
        print(f'F1 Score: {f1:.4f}')

class FeatureImportancePlotter:
    def __init__(self, model, feature_names):
        self.model = model
        self.feature_names = feature_names

    def plot_feature_importances(self):
        feature_importances = self.model.feature_importances_
        indices = np.argsort(feature_importances)[::-1]

        plt.figure(figsize=(12, 8))
        plt.title("Feature Importances for Random Forest")
        plt.bar(range(len(self.feature_names)), feature_importances[indices], align="center")
        plt.xticks(range(len(self.feature_names)), self.feature_names[indices], rotation=90)
        plt.xlim([-1, len(self.feature_names)])
        plt.tight_layout()
        plt.show()

# Main Execution
if __name__ == "__main__":
    # Connecting to the database
    conn = sqlite3.connect('data/phishing.db')
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM phishing_data')  
    cols = [column[0] for column in cursor.description]
    
    # Converting database into DataFrame
    phishing = pd.DataFrame.from_records(data=cursor.fetchall(), columns=cols)
    phishing.set_index('Unnamed: 0', inplace=True)

    # Data Sanitization
    cleaner = DataCleaner(phishing)
    sanitized_data = cleaner.sanitize()

    # Define numerical and categorical columns
    numerical_columns = ['LineOfCode', 'LargestLineLength', 'NoOfURLRedirect', 'NoOfSelfRedirect',
                         'NoOfPopup', 'NoOfiFrame', 'NoOfImage', 'NoOfSelfRef', 'NoOfExternalRef', 
                         'DomainAgeMonths']
    categorical_columns = [col for col in sanitized_data.columns if col not in numerical_columns]

    # Create DataFrames for processing
    phishing_LineOfCode = sanitized_data[sanitized_data['LineOfCode'].notna()]
    phishing_LineOfCodeNaN = sanitized_data[sanitized_data['LineOfCode'].isna()].copy()
    phishing_LineOfCodeNaN.drop(columns='LineOfCode', inplace=True)

    # Instantiate DataPreprocessor with appropriate parameters
    target_column = 'label'  # Replace with your actual target column name
    preprocessor = DataPreprocessor(phishing_LineOfCode, categorical_columns, numerical_columns, target_column)
    
    # Process data
    preprocessor.encode_categorical_columns()
    preprocessor.normalize_numerical_features()
    X, y = preprocessor.separate_features_labels()

    # Split the data into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Define models
    models = {
        "Logistic Regression": LogisticRegression(),
        "Random Forest": RandomForestClassifier(),
        "Support Vector Machine": SVC(),
        "XGBoost": XGBClassifier(eval_metric='logloss'),
        "Neural Network": keras.Sequential([
            layers.Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
            layers.Dropout(0.4),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.4),
            layers.Dense(1, activation='sigmoid')
        ])
    }

    # Compile the Neural Network
    models["Neural Network"].compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    # Evaluate models
    evaluator = ModelEvaluator(models)
    metrics = evaluator.evaluate(X_train, y_train, X_test, y_test)
    print("Returned metrics structure:", metrics)  # Debugging line

    # Print out metrics for all models
    print("\nMetrics for all models:")
    for model_name, scores in metrics.items():
        print(f"{model_name}: F1 Score = {scores['f1']:.4f}, Accuracy = {scores['accuracy']:.4f}, "
            f"Precision = {scores['precision']:.4f}, Recall = {scores['recall']:.4f}")

    # Prepare data for visualization
    metrics_df = pd.DataFrame.from_dict(metrics, orient='index')

    # Visualize metrics
    metrics_df.plot(kind='bar', figsize=(12, 6))
    plt.title('Model Evaluation Metrics')
    plt.xlabel('Model')
    plt.ylabel('Score')
    plt.ylim(0.6, 1)
    plt.xticks(rotation=45)
    plt.grid(axis='y')
    plt.legend(loc='upper left')
    plt.tight_layout()
    plt.show()

    # Plot feature importances for Random Forest, regardless of its performance
    if 'Random Forest' in models:
        rf_pipeline = Pipeline(steps=[('classifier', RandomForestClassifier())])
        rf_pipeline.fit(X_train, y_train)
        feature_importance_plotter = FeatureImportancePlotter(rf_pipeline.named_steps['classifier'], X.columns)
        feature_importance_plotter.plot_feature_importances()

    # Find the best performing model based on F1 score
    best_model_name = max(metrics, key=lambda k: metrics[k]['f1'])
    best_model = models[best_model_name]

    # Fit the best model
    trainer = ModelTrainer(best_model, X_train, y_train)
    trainer.fit()

    # After making predictions
    predictor = ModelPredictor(best_model, X_train, X_test, y_test)
    y_pred = predictor.predict()
    predictor.generate_classification_report(y_pred, model_name=best_model_name)  # Pass the model name

    # Close the database connection
    conn.close()
