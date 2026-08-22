

def normalize_scores(scores):
    if not scores:
        return {}

    values = list(scores.values())
    lo, hi = min(values), max(values)

    if hi == lo:
        return {pid: 1.0 for pid in scores}

    return {pid: (score - lo) / (hi - lo) for pid, score in scores.items()}


def compute_alpha(user_id, interaction_counts, warm_threshold=10):
    count = interaction_counts.get(user_id, 0)
    alpha = count / warm_threshold
    return max(0.1, min(alpha, 0.9))


def combine_scores(cf_scores, cbf_scores, alpha):
    cf_norm = normalize_scores(cf_scores)
    cbf_norm = normalize_scores(cbf_scores)

    all_ids = set(cf_norm) | set(cbf_norm)
    combined = {
        pid: alpha * cf_norm.get(pid, 0) + (1 - alpha) * cbf_norm.get(pid, 0)
        for pid in all_ids
    }
    return sorted(combined.items(), key=lambda x: x[1], reverse=True)


def get_top_n_recommendations(user_id, cf_scores, cbf_scores, interaction_counts, n=10):
    alpha = compute_alpha(user_id, interaction_counts)
    combined = combine_scores(cf_scores, cbf_scores, alpha)
    return [product_id for product_id, score in combined[:n]]


if __name__ == "__main__":
    import cbf_model as cbf
    import cf_model as cf
    import preprocessing as pp

    interactions = pp.load_interactions(pp.EVENTS_PATH)
    metadata = pp.load_product_metadata(pp.ITEM_PROPERTIES_PATHS)
    interactions = pp.validate_data_contract(interactions, metadata)

    print("Training CF model...")
    cf_model_trained = cf.train_cf_model(interactions)

    print("Building CBF similarity data...")
    vectors, product_ids = pp.vectorize_product_text(metadata)
    similarity_matrix = cbf.build_similarity_matrix(vectors, product_ids)

    interaction_counts = interactions.groupby("user_id").size().to_dict()

    sample_user = interactions["user_id"].iloc[0]
    user_history = interactions[interactions["user_id"] == sample_user]["product_id"].tolist()

    cf_top = cf.get_top_n_cf(cf_model_trained, sample_user, n=50)
    cf_scores = {pid: score for pid, score in cf_top}

    cbf_top = cbf.get_top_n_cbf(user_history, similarity_matrix, n=50)
    cbf_scores = {pid: score for pid, score in cbf_top}

    alpha = compute_alpha(sample_user, interaction_counts)
    print(f"\nUser {sample_user}: {interaction_counts.get(sample_user, 0)} interactions, alpha={alpha:.2f}")

    recommendations = get_top_n_recommendations(sample_user, cf_scores, cbf_scores, interaction_counts, n=10)
    print(f"Top 10 hybrid recommendations: {recommendations}")