import os
import random
import time
import pandas as pd
import numpy as np

def generate_sample_data():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    data_dir = os.path.join(base_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    events_path = os.path.join(data_dir, "events.csv")
    prop1_path = os.path.join(data_dir, "item_properties_part1.csv")
    prop2_path = os.path.join(data_dir, "item_properties_part2.csv")

    print(f"Generating realistic domain-aligned synthetic dataset in {data_dir}...")
    random.seed(42)
    np.random.seed(42)

    n_users = 250
    n_items = 180
    n_events = 3000

    user_ids = [random.randint(10000, 99999) for _ in range(n_users)]
    item_ids = [random.randint(100000, 999999) for _ in range(n_items)]

    # Defined domain categories with categoryid and matching properties
    domains = [
        {"cat_id": "692", "domain": "footwear", "brands": ["nike", "adidas", "puma", "newbalance", "asics"], "colors": ["black", "red", "white", "blue"], "materials": ["leather", "mesh", "canvas"], "styles": ["running", "casual", "sport"]},
        {"cat_id": "791", "domain": "audio", "brands": ["sony", "bose", "sennheiser", "apple", "jbl"], "colors": ["black", "silver", "white"], "materials": ["matte", "metal"], "features": ["wireless", "noisecanceling", "bluetooth"]},
        {"cat_id": "529", "domain": "apparel", "brands": ["patagonia", "northface", "levis", "zara", "nike"], "colors": ["black", "navy", "olive", "grey"], "materials": ["cotton", "fleece", "denim"], "styles": ["jacket", "hoodie", "tshirt"]},
        {"cat_id": "708", "domain": "watches", "brands": ["rolex", "fossil", "apple", "casio", "seiko"], "colors": ["silver", "gold", "black"], "materials": ["leather", "steel"], "features": ["automatic", "smartwatch", "waterproof"]},
        {"cat_id": "513", "domain": "bags", "brands": ["herschel", "samsonite", "northface", "fjallraven"], "colors": ["black", "tan", "navy", "grey"], "materials": ["canvas", "leather", "nylon"], "styles": ["backpack", "duffel", "tote"]},
        {"cat_id": "340", "domain": "electronics", "brands": ["apple", "sony", "samsung", "lg", "dell"], "colors": ["black", "spacegrey", "silver"], "materials": ["aluminum", "glass"], "features": ["4k", "pro", "smart"]},
        {"cat_id": "709", "domain": "smartphones", "brands": ["apple", "samsung", "google", "oneplus"], "colors": ["black", "white", "blue", "gold"], "materials": ["glass", "ceramic"], "features": ["5g", "oled", "pro"]},
        {"cat_id": "352", "domain": "home", "brands": ["dyson", "philips", "ikea", "nest"], "colors": ["white", "black", "wood"], "materials": ["metal", "bamboo", "plastic"], "features": ["smart", "eco", "ergonomic"]}
    ]

    item_domain_map = {}
    for item_id in item_ids:
        item_domain_map[item_id] = random.choice(domains)

    # Generate events
    events_data = []
    base_time = int(time.time() * 1000) - 1000000
    event_types = ["view", "addtocart", "transaction"]
    event_weights = [0.84, 0.11, 0.05]

    for i in range(n_events):
        visitor_id = random.choice(user_ids)
        item_id = random.choice(item_ids)
        event = np.random.choice(event_types, p=event_weights)
        ts = base_time + i * 500
        trans_id = random.randint(1000, 9999) if event == "transaction" else np.nan
        events_data.append({
            "timestamp": ts,
            "visitorid": visitor_id,
            "event": event,
            "itemid": item_id,
            "transactionid": trans_id
        })

    events_df = pd.DataFrame(events_data)
    events_df.to_csv(events_path, index=False)

    # Generate item properties part 1 (categoryid + category-matching brand/color/material)
    props_1_data = []
    for item_id in item_ids:
        dom = item_domain_map[item_id]
        ts = base_time
        # categoryid property
        props_1_data.append({"timestamp": ts, "itemid": item_id, "property": "categoryid", "value": dom["cat_id"]})
        # brand
        props_1_data.append({"timestamp": ts, "itemid": item_id, "property": "brand", "value": random.choice(dom["brands"])})
        # color
        props_1_data.append({"timestamp": ts, "itemid": item_id, "property": "color", "value": random.choice(dom["colors"])})
        # material
        props_1_data.append({"timestamp": ts, "itemid": item_id, "property": "material", "value": random.choice(dom["materials"])})

    props_1_df = pd.DataFrame(props_1_data)
    props_1_df.to_csv(prop1_path, index=False)

    # Generate item properties part 2 (styles, features)
    props_2_data = []
    for item_id in item_ids:
        dom = item_domain_map[item_id]
        ts = base_time
        if "styles" in dom:
            props_2_data.append({"timestamp": ts, "itemid": item_id, "property": "style", "value": random.choice(dom["styles"])})
        if "features" in dom:
            props_2_data.append({"timestamp": ts, "itemid": item_id, "property": "feature", "value": random.choice(dom["features"])})

    props_2_df = pd.DataFrame(props_2_data)
    props_2_df.to_csv(prop2_path, index=False)
    print("Synthetic dataset regenerated successfully!")

if __name__ == "__main__":
    generate_sample_data()
