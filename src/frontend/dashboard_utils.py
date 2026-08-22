import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from backend import cbf_model as cbf
from backend import cf_model as cf
from backend import evaluate as ev
from backend import hybrid as hy
from backend import preprocessing as pp

WARM_THRESHOLD = 10  


def get_user_segment(interaction_count, warm_threshold=WARM_THRESHOLD):
    if interaction_count == 0:
        return "No history (pure cold-start)"
    if interaction_count < warm_threshold * 0.3:
        return "Sparse / cold-start"
    if interaction_count < warm_threshold:
        return "Warming up"
    return "Sufficient history (warm)"


def get_recommendation_breakdown(user_id, pipeline, n=10, custom_alpha=None):
    interactions = pipeline["interactions"]
    interaction_counts = pipeline["interaction_counts"]

    user_history = interactions[interactions["user_id"] == user_id]["product_id"].tolist()
    interaction_count = interaction_counts.get(user_id, 0)

    cf_top = cf.get_top_n_cf(pipeline["cf_model"], user_id, n=50)
    cf_scores = {pid: score for pid, score in cf_top}

    cbf_top = cbf.get_top_n_cbf(user_history, pipeline["similarity_matrix"], n=50)
    cbf_scores = {pid: score for pid, score in cbf_top}

    if custom_alpha is not None:
        alpha = custom_alpha
    else:
        alpha = hy.compute_alpha(user_id, interaction_counts, warm_threshold=WARM_THRESHOLD)

    cf_norm = hy.normalize_scores(cf_scores)
    cbf_norm = hy.normalize_scores(cbf_scores)

    combined = hy.combine_scores(cf_scores, cbf_scores, alpha)[:n]

    rows = []
    for rank, (product_id, hybrid_score) in enumerate(combined, start=1):
        rows.append({
            "rank": rank,
            "product_id": product_id,
            "cf_score": cf_norm.get(product_id, 0.0),
            "cbf_score": cbf_norm.get(product_id, 0.0),
            "hybrid_score": hybrid_score,
            "in_cf_candidates": product_id in cf_scores,
            "in_cbf_candidates": product_id in cbf_scores,
        })

    return {
        "user_id": user_id,
        "interaction_count": interaction_count,
        "user_history": user_history,
        "alpha": alpha,
        "cf_weight": alpha,
        "cbf_weight": 1 - alpha,
        "segment": get_user_segment(interaction_count),
        "recommendations": rows,
    }


def get_product_category(product_id, metadata):
    details = get_product_details(product_id, metadata)
    return details["category"]


REALISTIC_PRODUCT_CATALOG = {
    "692": {
        "domain": "Footwear & Shoes",
        "products": [
            {
                "title": "Nike Air Zoom Pegasus 40 Running Shoes",
                "image": "https://images.unsplash.com/photo-1542291026-7eec264c27ff?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "Adidas Ultraboost Light Sneakers",
                "image": "https://images.unsplash.com/photo-1595950653106-6c9ebd614d3a?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "Vans Old Skool Canvas Sneakers",
                "image": "https://images.unsplash.com/photo-1525966222134-fcfa99b8ae77?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "Puma Velocity Nitro 2 Trainers",
                "image": "https://images.unsplash.com/photo-1608231387042-66d1773070a5?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "Nike Revolution 6 Next Nature Running Shoes",
                "image": "https://images.unsplash.com/photo-1600185365483-26d7a4cc7519?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "New Balance 574 Core Sport Sneakers",
                "image": "https://images.unsplash.com/photo-1539185441755-769473a23570?w=600&auto=format&fit=crop&q=80"
            }
        ]
    },
    "791": {
        "domain": "Audio & Headphones",
        "products": [
            {
                "title": "Sony WH-1000XM5 Wireless Headphones",
                "image": "https://images.unsplash.com/photo-1505740420928-5e560c06d30e?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "Bose QuietComfort 45 Noise-Canceling Headphones",
                "image": "https://images.unsplash.com/photo-1583394838336-acd977736f90?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "Sennheiser Momentum 4 Wireless Studio Headphones",
                "image": "https://images.unsplash.com/photo-1484704849700-f032a568e944?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "Apple AirPods Pro Wireless Earbuds",
                "image": "https://images.unsplash.com/photo-1590658268037-6bf12165a8df?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "JBL Flip 6 Portable Bluetooth Speaker",
                "image": "https://images.unsplash.com/photo-1545454675-3531b543be5d?w=600&auto=format&fit=crop&q=80"
            }
        ]
    },
    "529": {
        "domain": "Apparel & Outerwear",
        "products": [
            {
                "title": "Patagonia Down Sweater Jacket",
                "image": "https://images.unsplash.com/photo-1551028719-00167b16eac5?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "Essential Heavyweight Cotton T-Shirt",
                "image": "https://images.unsplash.com/photo-1521572267360-ee0c2909d518?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "The North Face Fleece Pullover Hoodie",
                "image": "https://images.unsplash.com/photo-1578587018452-892bacefd3f2?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "Levi's Classic Trucker Denim Jacket",
                "image": "https://images.unsplash.com/photo-1544441893-675973e31985?w=600&auto=format&fit=crop&q=80"
            }
        ]
    },
    "708": {
        "domain": "Watches & Accessories",
        "products": [
            {
                "title": "Seiko 5 Sports Automatic Chronograph Watch",
                "image": "https://images.unsplash.com/photo-1523275335684-37898b6baf30?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "Apple Watch Series 9 GPS Smartwatch",
                "image": "https://images.unsplash.com/photo-1508685096489-7aacd43bd3b1?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "Ray-Ban Classic Polarized Sunglasses",
                "image": "https://images.unsplash.com/photo-1572635196237-14b3f281503f?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "Fossil Minimalist Leather Wristwatch",
                "image": "https://images.unsplash.com/photo-1522335789203-aabd1fc54bc9?w=600&auto=format&fit=crop&q=80"
            }
        ]
    },
    "513": {
        "domain": "Bags & Luggage",
        "products": [
            {
                "title": "Herschel Little America Backpack",
                "image": "https://images.unsplash.com/photo-1553062407-98eeb64c6a62?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "Samsonite Leather Travel Duffel Bag",
                "image": "https://images.unsplash.com/photo-1622560480605-d83c853bc5c3?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "The North Face Borealis Laptop Backpack",
                "image": "https://images.unsplash.com/photo-1547949003-9792a18a2601?w=600&auto=format&fit=crop&q=80"
            }
        ]
    },
    "340": {
        "domain": "Consumer Electronics",
        "products": [
            {
                "title": "Sony Alpha a7 IV Mirrorless Digital Camera",
                "image": "https://images.unsplash.com/photo-1526170375885-4d8ecf77b99f?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "Apple MacBook Pro 14-Inch M3 Laptop",
                "image": "https://images.unsplash.com/photo-1517336714731-489689fd1ca8?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "Dell XPS 15 Ultra HD Touchscreen Laptop",
                "image": "https://images.unsplash.com/photo-1588872657578-7efd1f1555ed?w=600&auto=format&fit=crop&q=80"
            }
        ]
    },
    "709": {
        "domain": "Smartphones & Mobile",
        "products": [
            {
                "title": "Apple iPhone 15 Pro Max 256GB",
                "image": "https://images.unsplash.com/photo-1511707171634-5f897ff02aa9?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "Samsung Galaxy S24 Ultra 5G",
                "image": "https://images.unsplash.com/photo-1598327105666-5b89351aff97?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "Google Pixel 8 Pro OLED Smartphone",
                "image": "https://images.unsplash.com/photo-1565849904461-04a58ad377e0?w=600&auto=format&fit=crop&q=80"
            }
        ]
    },
    "352": {
        "domain": "Home & Living",
        "products": [
            {
                "title": "Architectural LED Desk Lamp",
                "image": "https://images.unsplash.com/photo-1507473885765-e6ed057f782c?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "Stainless Steel Insulated Water Bottle",
                "image": "https://images.unsplash.com/photo-1602143407151-7111542de6e8?w=600&auto=format&fit=crop&q=80"
            },
            {
                "title": "IKEA Markus Ergonomic Office Chair",
                "image": "https://images.unsplash.com/photo-1586023492125-27b2c045efd7?w=600&auto=format&fit=crop&q=80"
            }
        ]
    }
}


def get_product_details(product_id, metadata):
    pid_str = str(product_id)
    row = metadata[metadata["product_id"] == pid_str]
    category_id = "unknown"
    if not row.empty:
        category_id = str(row.iloc[0]["categoryid"])

    cat_keys = list(REALISTIC_PRODUCT_CATALOG.keys())
    if category_id in REALISTIC_PRODUCT_CATALOG:
        cat_meta = REALISTIC_PRODUCT_CATALOG[category_id]
    else:
        pid_num = sum(ord(c) for c in pid_str)
        cat_key = cat_keys[pid_num % len(cat_keys)]
        cat_meta = REALISTIC_PRODUCT_CATALOG[cat_key]

    category_name = cat_meta["domain"]
    products_list = cat_meta["products"]
    
    pid_num = sum(ord(c) for c in pid_str)
    selected_prod = products_list[pid_num % len(products_list)]

    prices = [39.99, 59.50, 89.99, 129.00, 159.99, 199.50, 249.00, 329.99, 449.00]
    price = prices[pid_num % len(prices)]

    ratings = [4.5, 4.6, 4.7, 4.8, 4.9]
    rating = ratings[(pid_num * 3) % len(ratings)]
    reviews = 45 + (pid_num * 17) % 450

    return {
        "product_id": pid_str,
        "name": selected_prod["title"],
        "category": category_name,
        "category_id": category_id,
        "image_url": selected_prod["image"],
        "price": f"${price:.2f}",
        "price_val": price,
        "rating": rating,
        "reviews": reviews,
        "stock": "In Stock" if pid_num % 5 != 0 else "Only 3 Left"
    }


def get_user_profile_summary(user_id, pipeline, metadata):
    interactions = pipeline["interactions"]
    interaction_counts = pipeline["interaction_counts"]
    user_rows = interactions[interactions["user_id"] == str(user_id)]
    
    interaction_count = interaction_counts.get(str(user_id), len(user_rows))
    history_pids = user_rows["product_id"].unique().tolist()
    
    history_items = [get_product_details(pid, metadata) for pid in history_pids[:5]]
    segment = get_user_segment(interaction_count)
    alpha = hy.compute_alpha(str(user_id), interaction_counts, warm_threshold=WARM_THRESHOLD)
    
    return {
        "user_id": str(user_id),
        "interaction_count": interaction_count,
        "segment": segment,
        "alpha": alpha,
        "history_items": history_items
    }


def explain_recommendation(row, breakdown):
    reasons = []
    alpha = breakdown["alpha"]

    if alpha < 0.4:
        reasons.append(
            "This user has limited interaction history, so content similarity "
            "(CBF) is weighted more heavily than collaborative filtering."
        )
    elif alpha > 0.6:
        reasons.append(
            "This user has a substantial interaction history, so collaborative "
            "filtering (CF) is weighted more heavily than content similarity."
        )
    else:
        reasons.append(
            "This user has a moderate amount of history, so CF and CBF "
            "contribute close to equally."
        )

    if row["in_cbf_candidates"] and row["cbf_score"] > 0.5:
        reasons.append(
            "This product is highly similar (by TF-IDF / cosine similarity) "
            "to items the user previously interacted with."
        )
    elif row["in_cbf_candidates"]:
        reasons.append("This product has some content similarity to the user's past interactions.")
    else:
        reasons.append(
            "This product was not among the top content-based candidates; "
            "its ranking comes mainly from collaborative filtering."
        )

    if row["in_cf_candidates"] and row["cf_score"] > 0.5:
        reasons.append("The SVD collaborative filtering model also predicts a high affinity between this user and this product.")
    elif row["in_cf_candidates"]:
        reasons.append("Collaborative filtering contributes a moderate signal for this product.")
    else:
        reasons.append(
            "This product was not among the top CF candidates; its ranking "
            "comes mainly from content similarity."
        )

    return reasons


def get_dataset_stats(pipeline, metadata):
    interactions = pipeline["interactions"]

    n_events = len(interactions)
    n_users = interactions["user_id"].nunique()
    n_products = interactions["product_id"].nunique()
    n_products_with_metadata = metadata["product_id"].nunique()

    sparsity = 1 - (n_events / (n_users * n_products)) if n_users and n_products else 0.0

    per_user = interactions.groupby("user_id").size()

    return {
        "total_interactions": n_events,
        "unique_users": n_users,
        "unique_products": n_products,
        "products_with_metadata": n_products_with_metadata,
        "sparsity": sparsity,
        "median_interactions_per_user": per_user.median(),
        "mean_interactions_per_user": per_user.mean(),
        "max_interactions_per_user": per_user.max(),
        "per_user_counts": per_user,
    }


def get_raw_event_type_distribution(events_path=None):
    path = events_path or pp.EVENTS_PATH
    events = pd.read_csv(path, usecols=["event"])
    return events["event"].value_counts()


def get_raw_dataset_stats(events_path=None):
    path = events_path or pp.EVENTS_PATH
    events = pd.read_csv(path, usecols=["visitorid", "itemid"])

    n_events = len(events)
    n_users = events["visitorid"].nunique()
    n_items = events["itemid"].nunique()
    sparsity = 1 - (n_events / (n_users * n_items)) if n_users and n_items else 0.0
    median_per_user = events.groupby("visitorid").size().median()

    return {
        "total_events": n_events,
        "unique_users": n_users,
        "unique_items": n_items,
        "sparsity": sparsity,
        "median_interactions_per_user": median_per_user,
    }


def get_personalization_note(segment):
    notes = {
        "No history (pure cold-start)": "You're still new here — we're getting to know your taste.",
        "Sparse / cold-start": "You're still new here — we're getting to know your taste.",
        "Warming up": "We've got a little more to work with now.",
        "Sufficient history (warm)": "Okay, we're starting to see your pattern.",
    }
    return notes.get(segment, "")


def run_sample_evaluation(interactions, metadata, sample_size=50, k=10, seed=42):
    train, test = ev.train_test_split(interactions, seed=seed)
    cf_model_trained = cf.train_cf_model(train)

    vectors, product_ids = pp.vectorize_product_text(metadata)
    similarity_matrix = cbf.build_similarity_matrix(vectors, product_ids)

    interaction_counts = train.groupby("user_id").size().to_dict()
    popularity_ranking = ev.compute_popularity_ranking(train)

    test_users = test["user_id"].unique()[:sample_size]

    per_user_recommendations = {}
    per_user_popularity = {}
    per_user_relevant = {}

    for user_id in test_users:
        user_train_history = train[train["user_id"] == user_id]["product_id"].tolist()
        if not user_train_history:
            continue

        cf_top = cf.get_top_n_cf(cf_model_trained, user_id, n=50)
        cf_scores = {pid: score for pid, score in cf_top}

        cbf_top = cbf.get_top_n_cbf(user_train_history, similarity_matrix, n=50)
        cbf_scores = {pid: score for pid, score in cbf_top}

        recommendations = hy.get_top_n_recommendations(
            user_id, cf_scores, cbf_scores, interaction_counts, n=k
        )
        per_user_recommendations[user_id] = recommendations
        per_user_popularity[user_id] = ev.get_top_n_popularity(popularity_ranking, user_train_history, n=k)
        per_user_relevant[user_id] = test[test["user_id"] == user_id]["product_id"].tolist()

    hybrid_results = ev.evaluate_all(per_user_recommendations, per_user_relevant, k=k)
    popularity_results = ev.evaluate_all(per_user_popularity, per_user_relevant, k=k)

    return {
        "hybrid": hybrid_results,
        "popularity": popularity_results,
        "sample_size": len(test_users),
        "n_users_scored": len(per_user_recommendations),
        "k": k,
    }