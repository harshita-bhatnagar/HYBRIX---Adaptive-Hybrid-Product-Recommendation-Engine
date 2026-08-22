from sklearn.metrics.pairwise import cosine_similarity


def build_similarity_matrix(vectorized_products, product_ids):
    product_id_to_idx = {pid: i for i, pid in enumerate(product_ids)}
    return vectorized_products, product_id_to_idx, product_ids


def get_similar_items(product_id, similarity_matrix, n=10):
    vectors, product_id_to_idx, product_ids = similarity_matrix

    if product_id not in product_id_to_idx:
        return []

    idx = product_id_to_idx[product_id]
    sims = cosine_similarity(vectors[idx], vectors).flatten()
    sims[idx] = -1  # exclude the item itself

    top_idx = sims.argsort()[::-1][:n]
    return [(product_ids[i], sims[i]) for i in top_idx]


def get_top_n_cbf(user_history, similarity_matrix, n=10):
    scores = {}
    for product_id in user_history:
        for similar_id, score in get_similar_items(product_id, similarity_matrix, n=n * 3):
            if similar_id in user_history:
                continue
            scores[similar_id] = max(scores.get(similar_id, 0), score)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:n]


if __name__ == "__main__":
    import preprocessing as pp

    metadata = pp.load_product_metadata(pp.ITEM_PROPERTIES_PATHS)
    vectors, product_ids = pp.vectorize_product_text(metadata)

    similarity_matrix = build_similarity_matrix(vectors, product_ids)

    sample_product = product_ids[0]
    print(f"Products similar to {sample_product}:")
    for pid, score in get_similar_items(sample_product, similarity_matrix, n=10):
        print(f"  {pid}: {score:.3f}")

    sample_history = product_ids[:3]
    print(f"\nCBF recommendations based on history {sample_history}:")
    for pid, score in get_top_n_cbf(sample_history, similarity_matrix, n=10):
        print(f"  {pid}: {score:.3f}")