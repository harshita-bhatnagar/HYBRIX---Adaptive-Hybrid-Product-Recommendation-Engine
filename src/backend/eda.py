import os
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

EVENTS_PATH = os.path.join(DATA_DIR, "events.csv")
ITEM_PROPERTIES_PATHS = [
    os.path.join(DATA_DIR, "item_properties_part1.csv"),
    os.path.join(DATA_DIR, "item_properties_part2.csv"),
]
OUTPUT_DIR = PLOTS_DIR


def summarize_events(events):
    print("EVENTS SUMMARY")

    print(f"Total events: {len(events):,}")
    print(f"Missing values per column:\n{events.isna().sum()}\n")

    print(f"Unique users: {events['visitorid'].nunique():,}")
    print(f"Unique items: {events['itemid'].nunique():,}")

    print("\nEvent type counts:")
    counts = events["event"].value_counts()
    percentages = events["event"].value_counts(normalize=True) * 100
    for event_type in counts.index:
        print(f"  {event_type:<12} {counts[event_type]:>10,}  ({percentages[event_type]:.2f}%)")

    per_user = events.groupby("visitorid").size()
    print("\nEvents per user:")
    print(f"  min={per_user.min()}  max={per_user.max()}  mean={per_user.mean():.2f}  median={per_user.median()}")

    n_users = events["visitorid"].nunique()
    n_items = events["itemid"].nunique()
    sparsity = 1 - (len(events) / (n_users * n_items))
    print(f"\nUser-item matrix sparsity: {sparsity:.4%}")

    return counts, per_user


def summarize_metadata(props):
    print("\nITEM PROPERTIES SUMMARY")
    print(f"Total property rows: {len(props):,}")
    print(f"Missing values per column:\n{props.isna().sum()}\n")
    print(f"Unique items with metadata: {props['itemid'].nunique():,}")

    categories = props[props["property"] == "categoryid"]
    print(f"Items with a categoryid: {categories['itemid'].nunique():,}")
    print("\nTop 10 categories by item count:")
    print(categories["value"].value_counts().head(10))


def plot_event_distribution(counts):
    plt.figure(figsize=(6, 4))
    counts.plot(kind="bar", color=["#4C72B0", "#DD8452", "#55A868"])
    plt.title("Event Type Distribution")
    plt.ylabel("Count")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "event_distribution.png"))
    plt.close()
    print(f"\nSaved: {os.path.join(OUTPUT_DIR, 'event_distribution.png')}")


def plot_events_per_user(per_user):
    plt.figure(figsize=(6, 4))
    per_user.clip(upper=per_user.quantile(0.99)).hist(bins=30)
    plt.title("Events per User (99th percentile clipped)")
    plt.xlabel("Number of events")
    plt.ylabel("Number of users")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "events_per_user.png"))
    plt.close()
    print(f"Saved: {os.path.join(OUTPUT_DIR, 'events_per_user.png')}")


def main():
    try:
        from preprocessing import ensure_data_exists
        ensure_data_exists()
    except Exception:
        pass
    events = pd.read_csv(EVENTS_PATH)
    counts, per_user = summarize_events(events)
    plot_event_distribution(counts)
    plot_events_per_user(per_user)

    props = pd.concat([pd.read_csv(p) for p in ITEM_PROPERTIES_PATHS], ignore_index=True)
    summarize_metadata(props)


if __name__ == "__main__":
    main()