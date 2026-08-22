import math
import numpy as np
from surprise import accuracy


def train_test_split(interactions, test_fraction=0.2, seed=42):
    rng = np.random.default_rng(seed)
    train_parts, test_parts = [], []

    for _, group in interactions.groupby("user_id"):
        n = len(group)
        if n < 2:
            train_parts.append(group)
            continue
        n_test = max(1, round(n * test_fraction))
        idx = rng.permutation(n)
        test_parts.append(group.iloc[idx[:n_test]])
        train_parts.append(group.iloc[idx[n_test:]])

    import pandas as pd

    train = pd.concat(train_parts).reset_index(drop=True) if train_parts else pd.DataFrame(columns=interactions.columns)
    test = pd.concat(test_parts).reset_index(drop=True) if test_parts else pd.DataFrame(columns=interactions.columns)
    return train, test


def compute_rmse(predictions):
    return accuracy.rmse(predictions, verbose=False)


def precision_at_k(recommended, relevant, k=10):
    if k == 0:
        return 0.0
    top_k = recommended[:k]
    hits = len(set(top_k) & set(relevant))
    return hits / k


def recall_at_k(recommended, relevant, k=10):
    if not relevant:
        return 0.0
    top_k = recommended[:k]
    hits = len(set(top_k) & set(relevant))
    return hits / len(relevant)


def ndcg_at_k(recommended, relevant, k=10):
    top_k = recommended[:k]
    relevant_set = set(relevant)

    dcg = sum(1 / math.log2(i + 2) for i, pid in enumerate(top_k) if pid in relevant_set)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))

    return dcg / idcg if idcg > 0 else 0.0


def evaluate_all(per_user_recommendations, per_user_relevant, k=10):
    precisions, recalls, ndcgs = [], [], []

    for user_id, recommended in per_user_recommendations.items():
        relevant = per_user_relevant.get(user_id, [])
        precisions.append(precision_at_k(recommended, relevant, k))
        recalls.append(recall_at_k(recommended, relevant, k))
        ndcgs.append(ndcg_at_k(recommended, relevant, k))

    n = len(precisions)
    return {
        "precision_at_k": sum(precisions) / n if n else 0.0,
        "recall_at_k": sum(recalls) / n if n else 0.0,
        "ndcg_at_k": sum(ndcgs) / n if n else 0.0,
        "n_users_evaluated": n,
    }


def compute_popularity_ranking(train):
    counts = train.groupby("product_id").size()
    return counts.sort_values(ascending=False).index.tolist()


def get_top_n_popularity(popularity_ranking, user_history, n=10):
    history_set = set(user_history)
    recommendations = []
    for product_id in popularity_ranking:
        if product_id in history_set:
            continue
        recommendations.append(product_id)
        if len(recommendations) == n:
            break
    return recommendations


SAMPLE_SIZE = 50
TOP_K = 10


if __name__ == "__main__":
    import cbf_model as cbf
    import cf_model as cf
    import hybrid as hy
    import preprocessing as pp

    interactions = pp.load_interactions(pp.EVENTS_PATH)
    metadata = pp.load_product_metadata(pp.ITEM_PROPERTIES_PATHS)
    interactions = pp.validate_data_contract(interactions, metadata)

    print("Splitting train/test...")
    train, test = train_test_split(interactions)
    print(f"Train: {len(train)} rows, Test: {len(test)} rows")

    print("Training CF model on train split...")
    cf_model_trained = cf.train_cf_model(train)

    print("Building CBF similarity data...")
    vectors, product_ids = pp.vectorize_product_text(metadata)
    similarity_matrix = cbf.build_similarity_matrix(vectors, product_ids)

    interaction_counts = train.groupby("user_id").size().to_dict()
    popularity_ranking = compute_popularity_ranking(train)

    test_users = test["user_id"].unique()[:SAMPLE_SIZE]
    per_user_recommendations = {}
    per_user_popularity = {}
    per_user_relevant = {}

    print(f"Scoring {len(test_users)} sample test users...")
    for user_id in test_users:
        user_train_history = train[train["user_id"] == user_id]["product_id"].tolist()
        if not user_train_history:
            continue  # nothing to base CBF on for this user

        cf_top = cf.get_top_n_cf(cf_model_trained, user_id, n=50)
        cf_scores = {pid: score for pid, score in cf_top}

        cbf_top = cbf.get_top_n_cbf(user_train_history, similarity_matrix, n=50)
        cbf_scores = {pid: score for pid, score in cbf_top}

        recommendations = hy.get_top_n_recommendations(
            user_id, cf_scores, cbf_scores, interaction_counts, n=TOP_K
        )
        per_user_recommendations[user_id] = recommendations
        per_user_popularity[user_id] = get_top_n_popularity(popularity_ranking, user_train_history, n=TOP_K)
        per_user_relevant[user_id] = test[test["user_id"] == user_id]["product_id"].tolist()

    hybrid_results = evaluate_all(per_user_recommendations, per_user_relevant, k=TOP_K)
    popularity_results = evaluate_all(per_user_popularity, per_user_relevant, k=TOP_K)

    print("\nHybrid model results:")
    for metric, value in hybrid_results.items():
        print(f"  {metric}: {value:.4f}" if isinstance(value, float) else f"  {metric}: {value}")

    print("\nPopularity baseline results:")
    for metric, value in popularity_results.items():
        print(f"  {metric}: {value:.4f}" if isinstance(value, float) else f"  {metric}: {value}")