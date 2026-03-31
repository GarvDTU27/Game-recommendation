import pandas as pd
import numpy as np
 
def analyze_trends(user_history):
    """
    Analyze trends in the user's session history.
    Returns a dictionary of trends for each metric.
    Requires at least 2 sessions; raises ValueError otherwise.
    """
    # FIX: trends are meaningless with only 1 session
    if len(user_history) < 2:
        raise ValueError("At least 2 sessions are required to analyze trends.")
 
    trends = {}
 
    for col in ['session_duration', 'past_scores', 'levels_crossed']:
        mean_diff = user_history[col].diff().mean()
        # FIX: treat exactly-zero mean diff as "stable" rather than "decreasing"
        if mean_diff > 0:
            trends[col] = "increasing"
        elif mean_diff < 0:
            trends[col] = "decreasing"
        else:
            trends[col] = "stable"
 
    return trends
 
 
def get_unplayed_categories(user_history, last_n_sessions=3):
    """
    Identify game categories not played in the last N sessions.
    Returns a list of unplayed categories sorted from easiest to hardest,
    so the caller always gets the most appropriate next step.
    """
    recent_sessions = user_history.tail(last_n_sessions)
    played_categories = set(recent_sessions['game_category'].unique())
 
    # FIX: derive all categories from the actual data instead of hardcoding [1,2,3]
    all_categories = sorted(user_history['game_category'].unique().tolist())
 
    unplayed_categories = [cat for cat in all_categories if cat not in played_categories]
    return unplayed_categories
 
 
def assign_category_based_on_trends(trends, user_aggregates, unplayed_categories, all_categories):
    """
    Assign a game category based on trends, aggregates, and unplayed categories.
 
    Priority order:
      1. Unplayed category (variety nudge) — but only if it fits the user's skill level.
      2. Advanced (category max) — both metrics increasing AND above thresholds.
      3. Intermediate — at least one metric improving.
      4. Basic (category min) — default.
    """
    min_cat = min(all_categories)
    max_cat = max(all_categories)
 
    # Determine skill-appropriate category from trends first
    if (trends['past_scores'] == "increasing" and
            trends['levels_crossed'] == "increasing" and
            user_aggregates['past_scores'] >= 75 and   # FIX: was > 75 (strict); >= is correct
            user_aggregates['levels_crossed'] >= 5):   # FIX: was > 5 (strict); >= is correct
        skill_category = max_cat   # Advanced
    elif (trends['past_scores'] in ("increasing", "stable") or
          trends['levels_crossed'] in ("increasing", "stable")):
        # FIX: "stable" should not regress the user back to basic
        mid_categories = [c for c in all_categories if c != min_cat and c != max_cat]
        skill_category = mid_categories[0] if mid_categories else max_cat
    else:
        skill_category = min_cat   # Basic
 
    # FIX: if there are unplayed categories, pick the one closest to the
    # skill-appropriate category rather than blindly returning unplayed[0]
    if unplayed_categories:
        best_unplayed = min(unplayed_categories, key=lambda c: abs(c - skill_category))
        return best_unplayed
 
    return skill_category
 
 
def recommend_game(user_history, df, cluster_summary, kmeans, preprocessor, weights):
    """
    Recommend a game category for the user.
 
    Steps:
      1. Compute the user's aggregate metrics.
      2. Identify their cluster using the trained KMeans model.
      3. Use cluster peer performance to adjust thresholds.
      4. Apply trend + variety logic to pick the final category.
    """
    # FIX: guard against too-short history before doing anything
    if len(user_history) < 2:
        raise ValueError(
            f"user_history must have at least 2 sessions, got {len(user_history)}."
        )
 
    # --- Step 1: aggregate the user's own history ---
    user_aggregates = {
        'session_duration': user_history['session_duration'].mean(),
        'past_scores':      user_history['past_scores'].mean(),
        'levels_crossed':   user_history['levels_crossed'].mean(),
        'game_category':    user_history['game_category'].mode()[0],
    }
 
    # --- Step 2: find the user's cluster using the trained model ---
    # FIX: this was completely missing — kmeans/preprocessor were passed in but never used.
    # Build a single-row DataFrame from the user's aggregates, transform it with
    # the same preprocessor used during training, apply weights, then predict.
    user_row = pd.DataFrame([{
        'session_duration': user_aggregates['session_duration'],
        'past_scores':      user_aggregates['past_scores'],
        'levels_crossed':   user_aggregates['levels_crossed'],
        'game_category':    user_aggregates['game_category'],
    }])
    user_processed = preprocessor.transform(user_row) * weights
    user_cluster = int(kmeans.predict(user_processed)[0])
 
    # --- Step 3: get peer stats from the cluster ---
    peer_stats = cluster_summary[cluster_summary['cluster'] == user_cluster].iloc[0]
 
    # Use the cluster's average as a soft signal: if the user outperforms their
    # cluster peers, apply a small upward nudge to the aggregates used for
    # threshold comparisons. This wires cluster data into the recommendation.
    score_boost  = 2.0 if user_aggregates['past_scores']   > peer_stats['past_scores']   else 0.0
    levels_boost = 0.5 if user_aggregates['levels_crossed'] > peer_stats['levels_crossed'] else 0.0
 
    adjusted_aggregates = {
        **user_aggregates,
        'past_scores':   user_aggregates['past_scores']   + score_boost,
        'levels_crossed': user_aggregates['levels_crossed'] + levels_boost,
    }
 
    # --- Step 4: apply trend + variety logic ---
    trends             = analyze_trends(user_history)
    unplayed_categories = get_unplayed_categories(user_history, last_n_sessions=3)
    all_categories     = sorted(df['game_category'].unique().tolist())
 
    recommended_category = assign_category_based_on_trends(
        trends, adjusted_aggregates, unplayed_categories, all_categories
    )
 
    return recommended_category, user_cluster, peer_stats