import os
import pickle

from surprise import SVD, Dataset, Reader

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
CF_MODEL_CACHE_PATH = os.path.join(DATA_DIR, "cf_model_cache.pkl")


def train_cf_model(interactions, use_cache=True):
    if use_cache and os.path.exists(CF_MODEL_CACHE_PATH):
        with open(CF_MODEL_CACHE_PATH, "rb") as f:
            return pickle.load(f)

    reader = Reader(rating_scale=(1, 3))
    data = Dataset.load_from_df(interactions[["user_id", "product_id", "rating"]], reader)
    trainset = data.build_full_trainset()

    model = SVD()
    model.fit(trainset)

    if use_cache:
        with open(CF_MODEL_CACHE_PATH, "wb") as f:
            pickle.dump(model, f)

    return model


def predict_cf_score(model, user_id, product_id):
    return model.predict(user_id, product_id).est


def get_top_n_cf(model, user_id, n=10):
    all_product_ids = [model.trainset.to_raw_iid(iid) for iid in model.trainset.all_items()]
    scores = [(pid, predict_cf_score(model, user_id, pid)) for pid in all_product_ids]
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:n]


if __name__ == "__main__":
    import preprocessing as pp

    interactions = pp.load_interactions(pp.EVENTS_PATH)
    metadata = pp.load_product_metadata(pp.ITEM_PROPERTIES_PATHS)
    interactions = pp.validate_data_contract(interactions, metadata)

    print("Training CF model...")
    model = train_cf_model(interactions)
    print("Done training.")

    sample_user = interactions["user_id"].iloc[0]
    top_n = get_top_n_cf(model, sample_user, n=10)

    print(f"\nTop 10 CF recommendations for user {sample_user}:")
    for product_id, score in top_n:
        print(f"  {product_id}: {score:.3f}")