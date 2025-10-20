# Complete Machine Learning Pipeline for Mixed Data Types
# This script handles both numeric and categorical features for classification or regression tasks.

# Install required packages (run this command in terminal first)
# pip install lazypredict category_encoders joblib pandas numpy matplotlib seaborn scikit-learn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
from lazypredict.Supervised import LazyClassifier, LazyRegressor
import joblib
import time

# Set up plotting
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("All libraries imported successfully!")


def load_and_explore_data(file_path: str) -> pd.DataFrame:
    """
    Load dataset and perform initial exploration.
    
    Parameters:
    -----------
    file_path : str
        Path to the CSV file containing the dataset
    
    Returns:
    --------
    pd.DataFrame
        Loaded dataset
    """
    # Load your dataset
    data = pd.read_csv(file_path)

    print("Dataset Shape:", data.shape)
    print("\nDataset Info:")
    print(data.info())

    # Display first few rows
    print("\nFirst 5 rows:")
    print(data.head())

    # Check for missing values
    print("\nMissing values:")
    print(data.isnull().sum())
    
    return data


def prepare_features_target(data: pd.DataFrame, target_column: str, 
                          columns_to_remove: list = None) -> tuple:
    """
    Separate features and target variable, and remove unnecessary columns.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Input dataset
    target_column : str
        Name of the target column
    columns_to_remove : list, optional
        List of columns to remove from features
    
    Returns:
    --------
    tuple
        (X, y) where X is features DataFrame and y is target Series
    """
    if columns_to_remove is None:
        columns_to_remove = ['full_label', 'label2', 'label3', 'label4']
    
    # Separate features and target
    y = data[target_column]
    X = data.drop(columns=[target_column])

    # Remove additional columns if needed
    columns_to_remove = [col for col in columns_to_remove if col in X.columns]
    X = X.drop(columns=columns_to_remove)

    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Target variable type: {y.dtype}")
    print(f"Columns removed: {columns_to_remove}")
    
    return X, y


def analyze_data_types(X: pd.DataFrame, y: pd.Series) -> tuple:
    """
    Analyze numeric and categorical features, and target variable.
    
    Parameters:
    -----------
    X : pd.DataFrame
        Features DataFrame
    y : pd.Series
        Target variable Series
    
    Returns:
    --------
    tuple
        (numeric_features, categorical_features, model_type)
    """
    # Identify numeric and categorical features
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

    print(f"Numeric features ({len(numeric_features)}): {numeric_features}")
    print(f"Categorical features ({len(categorical_features)}): {categorical_features}")

    # Display unique values in categorical features
    for feature in categorical_features:
        print(f"\n{feature}: {X[feature].nunique()} unique values")
        print(X[feature].value_counts().head())

    # Analyze target variable and determine problem type
    print(f"\nTarget variable analysis:")
    print(f"Type: {y.dtype}")
    
    if y.dtype == 'object':
        model_type = 'classification'
        print("Unique values:", y.nunique())
        print(y.value_counts())
    else:
        model_type = 'regression'
        print(f"Range: {y.min()} to {y.max()}")
        print(f"Mean: {y.mean():.2f}, Std: {y.std():.2f}")
    
    return numeric_features, categorical_features, model_type


def create_preprocessor(numeric_features: list, categorical_features: list) -> ColumnTransformer:
    """
    Create preprocessing pipeline for mixed data types.
    
    Parameters:
    -----------
    numeric_features : list
        List of numeric feature names
    categorical_features : list
        List of categorical feature names
    
    Returns:
    --------
    ColumnTransformer
        Preprocessing pipeline for mixed data types
    """
    # Create preprocessing transformers
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),  # Handle missing values with median
        ('scaler', StandardScaler())  # Standardize numeric features
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),  # Fill missing categories
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))  # One-hot encode categories
    ])

    # Combine transformers
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    print("Preprocessor created successfully!")
    return preprocessor


def encode_target_variable(y: pd.Series) -> tuple:
    """
    Encode target variable for model training.
    
    Parameters:
    -----------
    y : pd.Series
        Target variable Series
    
    Returns:
    --------
    tuple
        (y_encoded, label_encoder, model_type)
    """
    # Encode target if it's string (for classification)
    if y.dtype == 'object':
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)
        print("Target classes encoded:")
        for i, class_name in enumerate(label_encoder.classes_):
            print(f"  {i}: {class_name}")
        model_type = 'classification'
    else:
        y_encoded = y
        label_encoder = None
        model_type = 'regression'
        print("Numeric target - regression problem")

    print(f"Problem type: {model_type}")
    return y_encoded, label_encoder, model_type


def split_data(X: pd.DataFrame, y_encoded: np.ndarray, 
              model_type: str, test_size: float = 0.2, 
              random_state: int = 42) -> tuple:
    """
    Split data into training and testing sets.
    
    Parameters:
    -----------
    X : pd.DataFrame
        Features DataFrame
    y_encoded : np.ndarray
        Encoded target variable
    model_type : str
        Type of problem ('classification' or 'regression')
    test_size : float, default=0.2
        Proportion of dataset to include in test split
    random_state : int, default=42
        Random seed for reproducibility
    
    Returns:
    --------
    tuple
        (X_train, X_test, y_train, y_test)
    """
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y_encoded if model_type == 'classification' else None
    )

    print(f"Training set: {X_train.shape}")
    print(f"Testing set: {X_test.shape}")
    
    if model_type == 'classification':
        print(f"Training target distribution: {pd.Series(y_train).value_counts().to_dict()}")
    else:
        print("Training target distribution: N/A for regression")
    
    return X_train, X_test, y_train, y_test


def create_model_pipeline(preprocessor: ColumnTransformer, 
                        model_type: str, 
                        n_estimators: int = 100,
                        random_state: int = 42) -> Pipeline:
    """
    Create a complete ML pipeline with preprocessing and model.
    
    Parameters:
    -----------
    preprocessor : ColumnTransformer
        Preprocessing pipeline
    model_type : str
        Type of problem ('classification' or 'regression')
    n_estimators : int, default=100
        Number of trees in random forest
    random_state : int, default=42
        Random seed for reproducibility
    
    Returns:
    --------
    Pipeline
        Complete ML pipeline
    """
    if model_type == 'classification':
        model = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', RandomForestClassifier(
                n_estimators=n_estimators,
                random_state=random_state,
                n_jobs=-1,  # Use all available cores
                verbose=1
            ))
        ])
    else:
        model = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', RandomForestRegressor(
                n_estimators=n_estimators,
                random_state=random_state,
                n_jobs=-1,  # Use all available cores
                verbose=1
            ))
        ])
    
    return model


def train_model(model: Pipeline, X_train: pd.DataFrame, 
               y_train: np.ndarray) -> float:
    """
    Train the ML model and return training time.
    
    Parameters:
    -----------
    model : Pipeline
        ML pipeline to train
    X_train : pd.DataFrame
        Training features
    y_train : np.ndarray
        Training target
    
    Returns:
    --------
    float
        Training time in seconds
    """
    print("Training model...")
    start_time = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start_time
    print(f"Model training completed in {training_time:.2f} seconds")
    
    return training_time


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, 
                  y_test: np.ndarray, model_type: str, 
                  label_encoder: LabelEncoder = None) -> dict:
    """
    Evaluate model performance and generate visualizations.
    
    Parameters:
    -----------
    model : Pipeline
        Trained ML pipeline
    X_test : pd.DataFrame
        Test features
    y_test : np.ndarray
        Test target
    model_type : str
        Type of problem ('classification' or 'regression')
    label_encoder : LabelEncoder, optional
        Encoder for classification labels
    
    Returns:
    --------
    dict
        Dictionary containing evaluation metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)
    
    metrics = {}

    # Evaluate model based on problem type
    if model_type == 'classification':
        accuracy = accuracy_score(y_test, y_pred)
        metrics['accuracy'] = accuracy
        print(f"Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, 
                                  target_names=label_encoder.classes_))
        
        # Confusion Matrix
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=label_encoder.classes_, 
                    yticklabels=label_encoder.classes_)
        plt.title('Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.show()
        
    else:
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        metrics['mse'] = mse
        metrics['rmse'] = rmse
        metrics['r2'] = r2
        
        print(f"RMSE: {rmse:.4f}")
        print(f"MSE: {mse:.4f}")
        print(f"R² Score: {r2:.4f}")
        
        # Regression plot
        plt.figure(figsize=(8, 6))
        plt.scatter(y_test, y_pred, alpha=0.6)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                'r--', lw=2)
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title(f'Actual vs Predicted (R² = {r2:.3f})')
        plt.grid(True, alpha=0.3)
        plt.show()
    
    return metrics


def run_lazypredict_comparison(X: pd.DataFrame, y_encoded: np.ndarray, 
                             preprocessor: ColumnTransformer,
                             model_type: str, 
                             test_size: float = 0.2,
                             random_state: int = 42) -> tuple:
    """
    Run LazyPredict to compare multiple models automatically.
    
    Parameters:
    -----------
    X : pd.DataFrame
        Features DataFrame
    y_encoded : np.ndarray
        Encoded target variable
    preprocessor : ColumnTransformer
        Preprocessing pipeline
    model_type : str
        Type of problem ('classification' or 'regression')
    test_size : float, default=0.2
        Proportion of dataset to include in test split
    random_state : int, default=42
        Random seed for reproducibility
    
    Returns:
    --------
    tuple
        (models_df, execution_time)
    """
    # Preprocess data for LazyPredict
    print("Preprocessing data for LazyPredict...")
    X_processed = preprocessor.fit_transform(X)

    # Split processed data
    X_train_lazy, X_test_lazy, y_train_lazy, y_test_lazy = train_test_split(
        X_processed, y_encoded, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y_encoded if model_type == 'classification' else None
    )

    # Run LazyPredict
    print("Running LazyPredict...")
    start_time = time.time()

    if model_type == 'classification':
        lazy_model = LazyClassifier(
            verbose=0,
            ignore_warnings=True,
            custom_metric=None,
            random_state=random_state,
            classifiers='all'
        )
    else:
        lazy_model = LazyRegressor(
            verbose=0,
            ignore_warnings=True,
            custom_metric=None,
            random_state=random_state,
            regressors='all'
        )

    models_df, predictions = lazy_model.fit(X_train_lazy, X_test_lazy, 
                                          y_train_lazy, y_test_lazy)

    execution_time = time.time() - start_time
    print(f"LazyPredict completed in {execution_time:.2f} seconds")

    # Display top models
    print(f"\nTop 10 {model_type} models:")
    print(models_df.head(10))

    # Plot top models
    plt.figure(figsize=(12, 8))
    top_models = models_df.head(10)
    
    if model_type == 'classification':
        metric = 'Accuracy'
        top_models = top_models.sort_values('Accuracy', ascending=True)
        plt.barh(top_models.index, top_models['Accuracy'])
    else:
        metric = 'R-Squared'
        top_models = top_models.sort_values('R-Squared', ascending=True)
        plt.barh(top_models.index, top_models['R-Squared'])

    plt.xlabel(metric)
    plt.title(f'Top 10 Models by {metric}')
    plt.tight_layout()
    plt.show()
    
    return models_df, execution_time


def analyze_feature_importance(model: Pipeline, preprocessor: ColumnTransformer,
                             numeric_features: list, 
                             categorical_features: list,
                             model_type: str, 
                             top_n: int = 15) -> pd.DataFrame:
    """
    Analyze and visualize feature importance from the trained model.
    
    Parameters:
    -----------
    model : Pipeline
        Trained ML pipeline
    preprocessor : ColumnTransformer
        Preprocessing pipeline
    numeric_features : list
        List of numeric feature names
    categorical_features : list
        List of categorical feature names
    model_type : str
        Type of problem ('classification' or 'regression')
    top_n : int, default=15
        Number of top features to display
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with feature importance scores
    """
    # Get feature names after preprocessing
    feature_names = []
    
    if hasattr(preprocessor, 'named_transformers_'):
        if 'num' in preprocessor.named_transformers_:
            feature_names.extend(numeric_features)
        if 'cat' in preprocessor.named_transformers_:
            cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
            cat_features = cat_encoder.get_feature_names_out(categorical_features)
            feature_names.extend(cat_features)

    # Get feature importance from the model
    if model_type == 'classification':
        feature_importance = model.named_steps['classifier'].feature_importances_
    else:
        feature_importance = model.named_steps['regressor'].feature_importances_

    # Create importance dataframe
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)

    # Plot top features
    plt.figure(figsize=(10, 8))
    top_features = importance_df.head(top_n)
    plt.barh(top_features['feature'], top_features['importance'])
    plt.xlabel('Feature Importance')
    plt.title(f'Top {top_n} Most Important Features')
    plt.gca().invert_yaxis()  # Most important at the top
    plt.tight_layout()
    plt.show()

    print(f"Top 10 most important features:")
    print(importance_df.head(10))
    
    return importance_df


def save_pipeline(model: Pipeline, preprocessor: ColumnTransformer,
                 label_encoder: LabelEncoder, X: pd.DataFrame,
                 numeric_features: list, categorical_features: list,
                 model_type: str, target_column: str,
                 data_shape: tuple, training_time: float,
                 filename: str = 'mixed_data_ml_pipeline.pkl') -> None:
    """
    Save the complete ML pipeline for future use.
    
    Parameters:
    -----------
    model : Pipeline
        Trained ML pipeline
    preprocessor : ColumnTransformer
        Preprocessing pipeline
    label_encoder : LabelEncoder
        Target variable encoder (for classification)
    X : pd.DataFrame
        Features DataFrame
    numeric_features : list
        List of numeric feature names
    categorical_features : list
        List of categorical feature names
    model_type : str
        Type of problem ('classification' or 'regression')
    target_column : str
        Name of the target column
    data_shape : tuple
        Original dataset shape
    training_time : float
        Model training time in seconds
    filename : str, default='mixed_data_ml_pipeline.pkl'
        Filename for saving the pipeline
    """
    # Create pipeline metadata
    pipeline_metadata = {
        'model': model,
        'preprocessor': preprocessor,
        'label_encoder': label_encoder,
        'feature_names': X.columns.tolist(),
        'numeric_features': numeric_features,
        'categorical_features': categorical_features,
        'model_type': model_type,
        'target_column': target_column,
        'data_shape': data_shape,
        'training_time': training_time,
        'saved_at': pd.Timestamp.now(),
        'version': '1.0'
    }

    # Save the pipeline
    joblib.dump(pipeline_metadata, filename)
    print(f"Pipeline saved as '{filename}'")
    print(f"Model type: {model_type}")
    print(f"Features: {len(X.columns)} total ({len(numeric_features)} numeric, {len(categorical_features)} categorical)")
    print(f"Target: {target_column}")


def load_and_test_pipeline(filename: str = 'mixed_data_ml_pipeline.pkl', 
                         test_sample: pd.DataFrame = None) -> dict:
    """
    Load and test the saved pipeline with new data.
    
    Parameters:
    -----------
    filename : str, default='mixed_data_ml_pipeline.pkl'
        Filename of the saved pipeline
    test_sample : pd.DataFrame, optional
        Sample data for testing predictions
    
    Returns:
    --------
    dict
        Pipeline metadata
    """
    # Load the pipeline
    pipeline_metadata = joblib.load(filename)
    
    print("Pipeline loaded successfully!")
    print(f"Model type: {pipeline_metadata['model_type']}")
    print(f"Target column: {pipeline_metadata['target_column']}")
    print(f"Features: {len(pipeline_metadata['feature_names'])}")
    print(f"Numeric features: {len(pipeline_metadata['numeric_features'])}")
    print(f"Categorical features: {len(pipeline_metadata['categorical_features'])}")
    print(f"Saved at: {pipeline_metadata['saved_at']}")

    # Test with sample data if provided
    if test_sample is not None:
        model = pipeline_metadata['model']
        predictions = model.predict(test_sample)
        
        if pipeline_metadata['model_type'] == 'classification':
            label_encoder = pipeline_metadata['label_encoder']
            predicted_classes = label_encoder.inverse_transform(predictions)
            print(f"\nPredictions: {predicted_classes}")
        else:
            print(f"\nPredictions: {predictions}")

    return pipeline_metadata


def main():
    """
    Main function to run the complete ML pipeline.
    """
    print("=" * 60)
    print("COMPLETE MACHINE LEARNING PIPELINE FOR MIXED DATA TYPES")
    print("=" * 60)
    
    # Step 1: Load and explore data
    print("\nStep 1: Loading and exploring data...")
    data = load_and_explore_data('your_dataset.csv')  # Update with your file path
    
    # Step 2: Prepare features and target
    print("\nStep 2: Preparing features and target...")
    target_column = 'label1'  # Update with your target column name
    X, y = prepare_features_target(data, target_column)
    
    # Step 3: Analyze data types
    print("\nStep 3: Analyzing data types...")
    numeric_features, categorical_features, model_type = analyze_data_types(X, y)
    
    # Step 4: Create preprocessor
    print("\nStep 4: Creating preprocessing pipeline...")
    preprocessor = create_preprocessor(numeric_features, categorical_features)
    
    # Step 5: Encode target variable
    print("\nStep 5: Encoding target variable...")
    y_encoded, label_encoder, model_type = encode_target_variable(y)
    
    # Step 6: Split data
    print("\nStep 6: Splitting data into train/test sets...")
    X_train, X_test, y_train, y_test = split_data(X, y_encoded, model_type)
    
    # Step 7: Create and train model
    print("\nStep 7: Creating and training model...")
    model = create_model_pipeline(preprocessor, model_type)
    training_time = train_model(model, X_train, y_train)
    
    # Step 8: Evaluate model
    print("\nStep 8: Evaluating model...")
    metrics = evaluate_model(model, X_test, y_test, model_type, label_encoder)
    
    # Step 9: Compare models with LazyPredict
    print("\nStep 9: Running LazyPredict for model comparison...")
    lazypredict_models, lazypredict_time = run_lazypredict_comparison(
        X, y_encoded, preprocessor, model_type
    )
    
    # Step 10: Analyze feature importance
    print("\nStep 10: Analyzing feature importance...")
    importance_df = analyze_feature_importance(
        model, preprocessor, numeric_features, categorical_features, model_type
    )
    
    # Step 11: Save pipeline
    print("\nStep 11: Saving pipeline...")
    save_pipeline(
        model=model,
        preprocessor=preprocessor,
        label_encoder=label_encoder,
        X=X,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        model_type=model_type,
        target_column=target_column,
        data_shape=data.shape,
        training_time=training_time
    )
    
    # Generate summary report
    print("\n" + "=" * 60)
    print("ML PIPELINE SUMMARY REPORT")
    print("=" * 60)
    print(f"Dataset: {data.shape[0]} samples, {data.shape[1]} features")
    print(f"Target: {target_column} ({model_type})")
    print(f"Features: {len(numeric_features)} numeric, {len(categorical_features)} categorical")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"LazyPredict time: {lazypredict_time:.2f} seconds")
    
    if model_type == 'classification':
        print(f"Model Accuracy: {metrics.get('accuracy', 0):.4f}")
    else:
        print(f"Model R²: {metrics.get('r2', 0):.4f}")
        print(f"Model RMSE: {metrics.get('rmse', 0):.4f}")
    
    print(f"\nTop performing model from LazyPredict:")
    top_model_name = lazypredict_models.index[0]
    top_model_score = lazypredict_models.iloc[0]['Accuracy' if model_type == 'classification' else 'R-Squared']
    print(f"  {top_model_name}: {top_model_score:.4f}")
    
    print(f"\nPipeline saved: mixed_data_ml_pipeline.pkl")
    print("=" * 60)
    
    # Save LazyPredict results
    lazypredict_models.to_csv('lazypredict_results.csv')
    print("LazyPredict results saved to 'lazypredict_results.csv'")
    
    print("\nPipeline execution completed successfully!")


if __name__ == "__main__":
    # Run the complete pipeline
    main()