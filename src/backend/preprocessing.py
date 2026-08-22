import os
import pandas as pd
from scipy.sparse import csr_matrix, save_npz, load_npz
from sklearn.feature_extraction.text import TfidfVectorizer

EVENT_WEIGHTS = {"view": 1, "addtocart": 2, "transaction": 3}

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")

EVENTS_PATH = os.path.join(DATA_DIR, "events.csv")
ITEM_PROPERTIES_PATHS = [
    os.path.join(DATA_DIR, "item_properties_part1.csv"),
    os.path.join(DATA_DIR, "item_properties_part2.csv"),
]

METADATA_CACHE_PATH = os.path.join(DATA_DIR, "metadata_cache.parquet")
VECTORS_CACHE_PATH = os.path.join(DATA_DIR, "tfidf_vectors_cache.npz")
PRODUCT_IDS_CACHE_PATH = os.path.join(DATA_DIR, "tfidf_product_ids_cache.parquet")


def ensure_data_exists():
    if not os.path.exists(EVENTS_PATH):
        try:
            from .generate_sample_data import generate_sample_data
        except ImportError:
            from generate_sample_data import generate_sample_data
        generate_sample_data()


def load_interactions(path=None):
    if path is None:
        path = EVENTS_PATH
    ensure_data_exists()
    df = pd.read_csv(path, usecols=["visitorid", "itemid", "event"])
    df["rating"] = df["event"].map(EVENT_WEIGHTS)

    interactions = (
        df.groupby(["visitorid", "itemid"], as_index=False)["rating"]
        .max()
        .rename(columns={"visitorid": "user_id", "itemid": "product_id"})
    )
    interactions["user_id"] = interactions["user_id"].astype(str)
    interactions["product_id"] = interactions["product_id"].astype(str)
    return interactions


def load_product_metadata(item_properties_paths=None, use_cache=True):
    if item_properties_paths is None:
        item_properties_paths = ITEM_PROPERTIES_PATHS
    ensure_data_exists()
    if use_cache and os.path.exists(METADATA_CACHE_PATH):
        return pd.read_parquet(METADATA_CACHE_PATH)

    props = pd.concat([pd.read_csv(p) for p in item_properties_paths], ignore_index=True)
    props["itemid"] = props["itemid"].astype(str)

    latest = props.sort_values("timestamp").drop_duplicates(subset=["itemid", "property"], keep="last")

    categories = latest[latest["property"] == "categoryid"][["itemid", "value"]]
    categories = categories.rename(columns={"itemid": "product_id", "value": "categoryid"})

    other = latest[latest["property"] != "categoryid"].copy()
    other["token"] = other["property"] + "_" + other["value"]
    content = other.groupby("itemid")["token"].apply(" ".join).reset_index()
    content = content.rename(columns={"itemid": "product_id", "token": "content_doc"})

    metadata = categories.merge(content, on="product_id", how="outer")
    metadata["categoryid"] = metadata["categoryid"].fillna("unknown")
    metadata["content_doc"] = metadata["content_doc"].fillna("")
    metadata["content_doc"] = "cat_" + metadata["categoryid"] + " " + metadata["content_doc"]

    if use_cache:
        metadata.to_parquet(METADATA_CACHE_PATH)

    return metadata


def validate_data_contract(interactions, metadata):
    known_products = set(metadata["product_id"])
    mask = interactions["product_id"].isin(known_products)

    dropped = (~mask).sum()
    print(f"Dropping {dropped}/{len(interactions)} interactions with no matching product metadata")

    filtered = interactions[mask].reset_index(drop=True)
    if filtered.empty:
        raise ValueError("No interactions remain after removing unmatched products.")
    return filtered


def build_user_item_matrix(interactions):
    user_ids = interactions["user_id"].unique()
    product_ids = interactions["product_id"].unique()

    user_id_to_idx = {uid: i for i, uid in enumerate(user_ids)}
    product_id_to_idx = {pid: i for i, pid in enumerate(product_ids)}

    rows = interactions["user_id"].map(user_id_to_idx)
    cols = interactions["product_id"].map(product_id_to_idx)
    values = interactions["rating"]

    matrix = csr_matrix((values, (rows, cols)), shape=(len(user_ids), len(product_ids)))
    return matrix, user_id_to_idx, product_id_to_idx


def vectorize_product_text(metadata, min_df=20, max_features=20000, use_cache=True):
    if use_cache and os.path.exists(VECTORS_CACHE_PATH) and os.path.exists(PRODUCT_IDS_CACHE_PATH):
        vectors = load_npz(VECTORS_CACHE_PATH)
        product_ids = pd.read_parquet(PRODUCT_IDS_CACHE_PATH)["product_id"].tolist()
        return vectors, product_ids

    effective_min_df = min(min_df, max(1, len(metadata) // 10))
    vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)\b\S+\b",
        min_df=effective_min_df,
        max_features=max_features,
    )
    vectors = vectorizer.fit_transform(metadata["content_doc"])
    product_ids = metadata["product_id"].tolist()

    if use_cache:
        save_npz(VECTORS_CACHE_PATH, vectors)
        pd.DataFrame({"product_id": product_ids}).to_parquet(PRODUCT_IDS_CACHE_PATH)

    return vectors, product_ids


if __name__ == "__main__":
    import time

    interactions = load_interactions(EVENTS_PATH)
    print("Interactions:", interactions.shape)

    t0 = time.time()
    metadata = load_product_metadata(ITEM_PROPERTIES_PATHS)
    print(f"Metadata: {metadata.shape}  ({time.time() - t0:.1f}s)")

    doc_lengths = metadata["content_doc"].str.split().str.len()
    print(f"content_doc token counts -> mean: {doc_lengths.mean():.1f}, "
          f"median: {doc_lengths.median():.1f}, max: {doc_lengths.max()}, "
          f"total tokens: {doc_lengths.sum():,}")

    filtered = validate_data_contract(interactions, metadata)
    print("Filtered interactions:", filtered.shape)

    matrix, user_id_to_idx, product_id_to_idx = build_user_item_matrix(filtered)
    print("User-item matrix:", matrix.shape)

    t1 = time.time()
    vectors, product_ids = vectorize_product_text(metadata)
    print(f"TF-IDF vectors: {vectors.shape}  ({time.time() - t1:.1f}s)")