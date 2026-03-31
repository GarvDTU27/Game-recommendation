import pandas as pd
import numpy as np
import random
from performance_analyzer import preprocess_and_cluster
from game_assignment import recommend_game
 
# FIX: seed random for reproducibility
random.seed(42)
np.random.seed(42)
 
# Sample data for all users.
# FIX: use correlated synthetic data so KMeans has a real signal.
# Category 3 players tend to have higher scores and more levels crossed;
# category 1 players tend to have shorter sessions and lower scores.
records = []
for _ in range(100):
    category = random.randint(1, 3)
    records.append({
        'session_duration': random.randint(1 + (category - 1) * 2, 4 + (category - 1) * 2),
        'past_scores':      random.randint(40 + (category - 1) * 15, 70 + (category - 1) * 10),
        'levels_crossed':   random.randint(1 + (category - 1) * 2, 4 + (category - 1) * 3),
        'game_category':    category,
    })
df = pd.DataFrame(records)
 
# Preprocess and cluster the population
df, cluster_summary, kmeans, preprocessor, weights = preprocess_and_cluster(df)
 
print("=== Cluster summary (first 5 clusters) ===")
print(cluster_summary.head(), "\n")
 
# --- Example user A: strong performer, all categories recently played ---
user_history_a = pd.DataFrame({
    'session_duration': [5, 7, 8, 6, 9],
    'past_scores':      [85, 90, 78, 88, 92],
    'levels_crossed':   [3, 5, 4, 6, 7],
    'game_category':    [3, 3, 3, 2, 1],
})
 
# --- Example user B: beginner, only played category 1 ---
user_history_b = pd.DataFrame({
    'session_duration': [2, 3, 2, 4, 3],
    'past_scores':      [45, 50, 98, 95, 52],
    'levels_crossed':   [1, 1, 2, 2, 2],
    'game_category':    [1, 1, 2, 2, 1],
})
 
for label, history in [("User A (strong performer)", user_history_a),
                        ("User B (beginner)",         user_history_b)]:
    category, cluster, peer_stats = recommend_game(
        history, df, cluster_summary, kmeans, preprocessor, weights
    )
    print(f"=== {label} ===")
    print(f"  Assigned cluster : {cluster}")
    print(f"  Peer avg score   : {peer_stats['past_scores']:.1f}")
    print(f"  Peer avg levels  : {peer_stats['levels_crossed']:.1f}")
    print(f"  Recommended category: {category}\n")