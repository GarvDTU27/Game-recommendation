import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
import numpy as np
 
def preprocess_and_cluster(df):
    # Define preprocessing for numerical features (standard scaling)
    numeric_features = ['session_duration', 'past_scores', 'levels_crossed']
    numeric_transformer = StandardScaler()
 
    # Define preprocessing for categorical features (one-hot encoding)
    categorical_features = ['game_category']
    # handle_unknown='ignore' prevents errors when the user has a category
    # not seen during training (e.g. a new category added later)
    categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
 
    # Combine preprocessing steps
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
 
    # Fit and transform the data using the preprocessor
    processed_data = preprocessor.fit_transform(df)
 
    # FIX: derive the number of one-hot columns dynamically from the encoder
    # instead of hardcoding -3. This stays correct if new categories are added.
    n_cat_cols = len(preprocessor.named_transformers_['cat'].categories_[0])
    weights = np.ones(processed_data.shape[1])
    weights[-n_cat_cols:] = 5  # higher weight on game_category columns
 
    # Weighted data
    weighted_data = processed_data * weights
 
    # FIX: n_clusters must not exceed the number of samples.
    # With 100 rows, 12 clusters is fine, but guard against small datasets.
    n_clusters = min(12, len(df))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
    df = df.copy()  # avoid mutating the caller's DataFrame
    df['cluster'] = kmeans.fit_predict(weighted_data)
 
    # Analyze cluster characteristics
    cluster_summary = df.groupby('cluster').mean().reset_index()
 
    return df, cluster_summary, kmeans, preprocessor, weights