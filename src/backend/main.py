try:
    from . import cbf_model as cbf
    from . import cf_model as cf
    from . import hybrid as hy
    from . import preprocessing as pp
except ImportError:
    import cbf_model as cbf
    import cf_model as cf
    import hybrid as hy
    import preprocessing as pp

TOP_K = 10

def build_pipeline():
    import time

    t0 = time.time()
    print("Loading interactions...")
    interactions = pp.load_interactions(pp.EVENTS_PATH)
    print(f"  done ({time.time() - t0:.1f}s)")

    t0 = time.time()
    print("Loading product metadata...")
    metadata = pp.load_product_metadata(pp.ITEM_PROPERTIES_PATHS)
    print(f"  done ({time.time() - t0:.1f}s)")

    t0 = time.time()
    print("Validating data contract...")
    interactions = pp.validate_data_contract(interactions, metadata)
    print(f"  done ({time.time() - t0:.1f}s)")

    t0 = time.time()
    print("Training CF model...")
    cf_model_trained = cf.train_cf_model(interactions)
    print(f"  done ({time.time() - t0:.1f}s)")

    t0 = time.time()
    print("Building CBF similarity data...")
    vectors, product_ids = pp.vectorize_product_text(metadata)
    similarity_matrix = cbf.build_similarity_matrix(vectors, product_ids)
    print(f"  done ({time.time() - t0:.1f}s)")

    interaction_counts = interactions.groupby("user_id").size().to_dict()

    return {
        "interactions": interactions,
        "cf_model": cf_model_trained,
        "similarity_matrix": similarity_matrix,
        "interaction_counts": interaction_counts,
    }


def get_recommendations_for_user(user_id, pipeline, n=TOP_K):
    interactions = pipeline["interactions"]
    user_history = interactions[interactions["user_id"] == user_id]["product_id"].tolist()

    cf_top = cf.get_top_n_cf(pipeline["cf_model"], user_id, n=50)
    cf_scores = {pid: score for pid, score in cf_top}

    cbf_top = cbf.get_top_n_cbf(user_history, pipeline["similarity_matrix"], n=50)
    cbf_scores = {pid: score for pid, score in cbf_top}

    return hy.get_top_n_recommendations(user_id, cf_scores, cbf_scores, pipeline["interaction_counts"], n=n)


if __name__ == "__main__":
    pipeline = build_pipeline()

    sample_user = pipeline["interactions"]["user_id"].iloc[0]
    recommendations = get_recommendations_for_user(sample_user, pipeline)

    print(f"\nTop {TOP_K} recommendations for user {sample_user}:")
    for product_id in recommendations:
        print(f"  {product_id}")