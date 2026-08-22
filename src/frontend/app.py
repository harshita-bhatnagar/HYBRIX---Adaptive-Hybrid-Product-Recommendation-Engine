import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

_original_markdown = st.markdown

def _dedented_markdown(body, *args, **kwargs):
    if kwargs.get("unsafe_allow_html") and isinstance(body, str):
        body = "\n".join(line.lstrip() for line in body.strip("\n").splitlines())
    return _original_markdown(body, *args, **kwargs)


st.markdown = _dedented_markdown

import dashboard_utils as du
from backend import main
from backend import preprocessing as pp


st.set_page_config(
    page_title="HYBRIX · Adaptive Recommendation Engine",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --ink: #293020;
        --muted: #6E7761;
        --line: #E6E8DF;
        --paper: #F7F8F3;
        --card: #FFFFFF;
        --olive: #65743A;
        --olive-deep: #55632F;
        --olive-soft: #EEF1E6;
        --mint: #DDEFE5;
        --mint-soft: #EAF5EF;
        --mint-line: #CDE6D8;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        background: var(--paper);
    }

    .stApp { background: var(--paper); }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 3rem;
        max-width: 1360px;
    }

    h1, h2, h3, h4 {
        font-family: 'Space Grotesk', sans-serif;
        color: var(--ink);
        letter-spacing: -0.03em;
    }

    #MainMenu, footer { visibility: hidden; }
    header { background: transparent !important; }

    section[data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid var(--line);
    }

    section[data-testid="stSidebar"] > div {
        padding-top: 1.4rem;
    }

    .brand {
        padding: 0.2rem 0.35rem 1.2rem 0.35rem;
    }

    .brand-mark {
        display: inline-flex;
        min-width: 40px;
        height: 36px;
        padding: 0 6px;
        border-radius: 10px;
        align-items: center;
        justify-content: center;
        background: var(--ink);
        color: var(--mint-soft);
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.92rem;
        letter-spacing: -0.02em;
        font-weight: 700;
        margin-bottom: 0.6rem;
    }

    .brand-name {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.22rem;
        font-weight: 700;
        color: var(--ink);
        letter-spacing: -0.03em;
    }

    .brand-tag {
        color: var(--muted);
        font-size: 0.76rem;
        margin-top: 0.15rem;
        line-height: 1.35;
    }

    .eyebrow {
        color: var(--olive);
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 0.45rem;
    }

    .hero-title {
        font-family: 'Space Grotesk', sans-serif;
        color: var(--ink);
        font-size: clamp(2.1rem, 3.6vw, 3.6rem);
        line-height: 1.02;
        letter-spacing: -0.04em;
        font-weight: 700;
        margin: 0;
        max-width: 880px;
    }

    .hero-title span { color: var(--olive); }

    .hero-copy {
        color: var(--muted);
        font-size: 1rem;
        line-height: 1.55;
        max-width: 680px;
        margin-top: 0.9rem;
    }

    .hero-pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        background: var(--mint-soft);
        border: 1px solid var(--mint-line);
        border-radius: 999px;
        color: var(--olive-deep);
        font-size: 0.76rem;
        font-weight: 600;
        padding: 6px 12px;
        margin-top: 0.85rem;
    }

    .surface {
        background: var(--card);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 20px;
    }

    /* Recommendation tiles */
    .rec {
        position: relative;
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 16px;
        margin-bottom: 12px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.03);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }

    .rec:hover {
        border-color: var(--olive);
        transform: translateY(-3px);
    }

    .rec-img-container {
        position: relative;
        width: 100%;
        height: 180px;
        border-radius: 10px;
        overflow: hidden;
        margin-bottom: 12px;
        background: #F3F5EE;
    }

    .rec-img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        transition: transform 0.3s ease;
    }

    .rec:hover .rec-img {
        transform: scale(1.06);
    }

    .rec-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.3rem;
    }

    .rec-rank {
        font-family: 'Space Grotesk', sans-serif;
        color: var(--olive-deep);
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.03em;
    }

    .rec-id-badge {
        color: #8E9780;
        font-size: 0.72rem;
        font-family: monospace;
    }

    .rec-product {
        font-family: 'Space Grotesk', sans-serif;
        color: var(--ink);
        font-size: 1.05rem;
        font-weight: 700;
        line-height: 1.25;
        margin-top: 0.2rem;
    }

    .rec-category {
        color: var(--muted);
        font-size: 0.78rem;
        margin-top: 0.2rem;
        font-weight: 500;
    }

    .price-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-top: 0.6rem;
    }

    .price-tag {
        font-family: 'Space Grotesk', sans-serif;
        color: var(--olive-deep);
        font-weight: 700;
        font-size: 1.15rem;
    }

    .rating-badge {
        display: inline-flex;
        align-items: center;
        gap: 3px;
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        color: #D97706;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 2px 7px;
        border-radius: 6px;
    }

    .stock-badge {
        font-size: 0.7rem;
        color: #059669;
        font-weight: 600;
    }

    .relevance-label {
        color: var(--muted);
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 0.75rem;
    }

    .relevance-row {
        display: flex;
        align-items: center;
        gap: 8px;
        margin-top: 0.3rem;
    }

    .relevance-track {
        flex: 1;
        height: 6px;
        border-radius: 3px;
        background: var(--olive-soft);
        overflow: hidden;
    }

    .relevance-fill {
        height: 100%;
        background: var(--olive);
        border-radius: 3px;
    }

    .relevance-pct {
        font-family: 'Space Grotesk', sans-serif;
        color: var(--olive-deep);
        font-size: 0.82rem;
        font-weight: 700;
        min-width: 34px;
        text-align: right;
    }

    .section-kicker {
        color: var(--olive);
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.11em;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }

    .section-title {
        font-family: 'Space Grotesk', sans-serif;
        color: var(--ink);
        font-size: 1.5rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        margin-bottom: 0.15rem;
    }

    .section-copy {
        color: var(--muted);
        font-size: 0.85rem;
        margin-bottom: 1rem;
    }

    .why-quote {
        border-left: 2px solid var(--olive);
        padding: 4px 0 4px 14px;
        margin: 0.6rem 0 1rem 0;
        color: var(--ink);
        font-size: 0.9rem;
        font-style: italic;
        line-height: 1.5;
        background: var(--paper);
        border-radius: 0 8px 8px 0;
    }

    .signal-mix .row {
        display: flex;
        justify-content: space-between;
        font-size: 0.82rem;
        color: var(--muted);
        margin-bottom: 4px;
    }

    .signal-mix .row b { color: var(--ink); font-family: 'Space Grotesk', sans-serif; }

    .raw-scores {
        font-family: 'Space Grotesk', sans-serif;
        color: var(--muted);
        font-size: 0.76rem;
        margin-top: 0.8rem;
    }

    .footer-note {
        color: #9AA391;
        font-size: 0.72rem;
        text-align: center;
        padding: 1.5rem 0 0.5rem;
    }

    div[data-baseweb="select"] > div {
        border-radius: 10px;
        border-color: var(--line);
        background-color: #FFFFFF !important;
    }

    div[data-baseweb="select"] * {
        color: var(--ink) !important;
    }

    .stButton > button {
        border-radius: 10px;
        min-height: 42px;
        font-weight: 700;
        border-color: var(--line);
    }

    button[kind="primary"] {
        background: var(--ink) !important;
        border-color: var(--ink) !important;
        color: #FFFFFF !important;
    }

    button[kind="primary"]:hover {
        background: var(--olive) !important;
        border-color: var(--olive) !important;
        color: #FFFFFF !important;
    }

    /* Sidebar Radio Navigation High-Contrast Styling Fix */
    section[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 6px !important;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        background: #F4F6EE !important;
        border: 1px solid var(--line) !important;
        border-radius: 10px !important;
        padding: 10px 14px !important;
        margin-bottom: 4px !important;
        cursor: pointer !important;
        transition: all 0.2s ease !important;
        display: flex !important;
        align-items: center !important;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] label * {
        color: #293020 !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.94rem !important;
        opacity: 1 !important;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: var(--mint-soft) !important;
        border-color: var(--olive) !important;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] label[aria-checked="true"],
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: var(--ink) !important;
        border-color: var(--ink) !important;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] label[aria-checked="true"] *,
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) * {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }

    /* General Selectbox, Slider, Expander Label Color Fix */
    label[data-testid="stWidgetLabel"], label[data-testid="stWidgetLabel"] * {
        color: var(--ink) !important;
        font-weight: 600 !important;
        opacity: 1 !important;
    }

    .stSelectbox label, .stSlider label {
        color: var(--ink) !important;
    }

    div[data-testid="stExpander"] {
        background: #FFFFFF !important;
        border: 1px solid var(--line) !important;
        border-radius: 12px !important;
    }

    div[data-testid="stExpander"] * {
        color: var(--ink) !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource(show_spinner=False)
def load_pipeline():
    return main.build_pipeline()


@st.cache_resource(show_spinner=False)
def load_metadata():
    return pp.load_product_metadata(pp.ITEM_PROPERTIES_PATHS)


@st.cache_data(show_spinner=False)
def load_event_distribution():
    return du.get_raw_event_type_distribution()


@st.cache_data(show_spinner=False)
def load_raw_stats():
    return du.get_raw_dataset_stats()


@st.cache_resource(show_spinner="Running evaluation…")
def run_evaluation(_interactions, _metadata, sample_size, k):
    return du.run_sample_evaluation(_interactions, _metadata, sample_size=sample_size, k=k)


def ensure_ready():
    if st.session_state.get("hybrix_ready"):
        return load_pipeline(), load_metadata()

    with st.status("Getting HYBRIX ready — initializing engine models…", expanded=True) as status:
        st.write("Training SVD collaborative-filtering model.")
        pipeline = load_pipeline()
        st.write("Building TF-IDF content similarity matrix.")
        metadata = load_metadata()
        status.update(label="HYBRIX is ready.", state="complete", expanded=False)

    st.session_state["hybrix_ready"] = True
    return pipeline, metadata


def relevance_bar(pct_0_to_1):
    pct = max(0, min(100, round(pct_0_to_1 * 100)))
    return f"""
        <div class="relevance-row">
            <div class="relevance-track"><div class="relevance-fill" style="width:{pct}%;"></div></div>
            <div class="relevance-pct">{pct}%</div>
        </div>
    """


with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-mark">HX</div>
            <div class="brand-name">HYBRIX</div>
            <div class="brand-tag">Adaptive Hybrid Recommendation Engine</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        ["Discover", "Under the hood", "Comparison"],
        label_visibility="collapsed",
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="brand-tag">
            Retailrocket Dataset · Adaptive Hybrid
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.session_state.setdefault("show_dev", False)
    dev_label = "Developer ▴" if st.session_state["show_dev"] else "Developer ▾"
    if st.button(dev_label, key="dev_toggle", use_container_width=True):
        st.session_state["show_dev"] = not st.session_state["show_dev"]

    if st.session_state["show_dev"]:
        st.caption("Local debugging controls")
        if st.button("Rebuild pipeline (clear cache)"):
            st.cache_resource.clear()
            st.cache_data.clear()
            st.session_state.pop("last_breakdown", None)
            st.session_state.pop("last_eval", None)
            st.rerun()


if page == "Discover":
    st.markdown('<div class="eyebrow">HYBRIX · adaptive discovery</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="hero-title">You browse.<br><span>We connect the dots.</span></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero-copy">
            HYBRIX blends what you like with what people like you tend to
            discover — then adjusts the balance as it learns more about you.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    pipeline, metadata = ensure_ready()
    all_users = pipeline["interactions"]["user_id"].unique()

    st.markdown('<div class="section-kicker">Interactive Sandbox</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Select User & Adjust Parameters</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns([2.5, 2.5, 2.0])
    with c1:
        user_id = st.selectbox(
            "Select User Profile",
            options=list(all_users[:2000]),
            label_visibility="visible",
        )
    with c2:
        category_filter = st.selectbox(
            "Filter Category",
            options=["All Categories", "Footwear & Shoes", "Audio & Headphones", "Apparel & Outerwear", "Watches & Accessories", "Bags & Luggage", "Consumer Electronics", "Smartphones & Mobile", "Home & Living"],
        )
    with c3:
        sort_by = st.selectbox(
            "Sort By",
            options=["HYBRIX Relevance", "Price: Low to High", "Price: High to Low", "Highest Rated"],
        )

    with st.expander("⚙️ Advanced Signal Tuning (Alpha Override)", expanded=False):
        use_custom_alpha = st.checkbox("Manual Alpha Override (Bypass Adaptive Weighting)", value=False)
        custom_alpha_val = st.slider("Alpha (CF Weight vs CBF Weight)", min_value=0.0, max_value=1.0, value=0.5, step=0.05, help="0.0 = Pure Content-Based Filtering, 1.0 = Pure Collaborative Filtering") if use_custom_alpha else None

    # Load User Profile Summary
    profile = du.get_user_profile_summary(user_id, pipeline, metadata)

    st.write("")
    st.markdown(
        f"""
        <div class="surface" style="margin-bottom: 20px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <span style="font-size: 0.75rem; text-transform: uppercase; color: var(--olive); font-weight: 700;">Active User Profile</span>
                    <h3 style="margin: 2px 0 0 0; font-size: 1.3rem;">User #{profile['user_id']}</h3>
                </div>
                <div style="text-align: right;">
                    <span class="hero-pill" style="margin:0;">{profile['segment']}</span>
                    <div style="font-size: 0.78rem; color: var(--muted); margin-top: 4px;">
                        <b>{profile['interaction_count']}</b> interactions recorded · Alpha Weight: <b>{profile['alpha']:.2f}</b>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    alpha_param = custom_alpha_val if use_custom_alpha else None
    breakdown = du.get_recommendation_breakdown(user_id, pipeline, n=15, custom_alpha=alpha_param)
    recommendations = breakdown["recommendations"]

    # Map product details & filter
    filtered_recs = []
    for row in recommendations:
        details = du.get_product_details(row["product_id"], metadata)
        if category_filter != "All Categories" and details["category"] != category_filter:
            continue
        row_copy = dict(row)
        row_copy["details"] = details
        filtered_recs.append(row_copy)

    # Sort if requested
    if sort_by == "Price: Low to High":
        filtered_recs.sort(key=lambda x: x["details"]["price_val"])
    elif sort_by == "Price: High to Low":
        filtered_recs.sort(key=lambda x: x["details"]["price_val"], reverse=True)
    elif sort_by == "Highest Rated":
        filtered_recs.sort(key=lambda x: x["details"]["rating"], reverse=True)

    st.markdown('<div class="section-kicker">Recommended Items</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Personalized product recommendations generated by HYBRIX hybrid engine.</div>',
        unsafe_allow_html=True,
    )

    if not filtered_recs:
        st.warning(f"No products found in category '{category_filter}' for this user. Try selecting 'All Categories'.")
    else:
        for start in range(0, len(filtered_recs[:12]), 3):
            triple = filtered_recs[start:start + 3]
            cols = st.columns(3)

            for col, item in zip(cols, triple):
                details = item["details"]

                with col:
                    st.markdown(
                        f"""
                        <div class="rec">
                            <div class="rec-img-container">
                                <img src="{details['image_url']}" alt="{details['name']}" class="rec-img" />
                            </div>
                            <div class="rec-header">
                                <span class="rec-rank">#{item['rank']:02d}</span>
                                <span class="stock-badge">{details['stock']}</span>
                            </div>
                            <div class="rec-product">{details['name']}</div>
                            <div class="rec-category">{details['category']} · <span class="rec-id-badge">#{details['product_id']}</span></div>
                            
                            <div class="price-row">
                                <div class="price-tag">{details['price']}</div>
                                <div class="rating-badge">★ {details['rating']} <span style="color:#9CA3AF; font-size:0.68rem;">({details['reviews']})</span></div>
                            </div>
                            
                            <div class="relevance-label">HYBRIX relevance</div>
                            {relevance_bar(item['hybrid_score'])}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    why_key = f"why_{item['product_id']}_{item['rank']}"
                    st.session_state.setdefault(why_key, False)
                    why_label = "Hide details ↑" if st.session_state[why_key] else "Why this recommendation? →"
                    if st.button(why_label, key=f"btn_{why_key}", use_container_width=True):
                        st.session_state[why_key] = not st.session_state[why_key]

                    if st.session_state[why_key]:
                        reasons = du.explain_recommendation(item, breakdown)
                        st.markdown(f'<div class="why-quote">{reasons[0]}</div>', unsafe_allow_html=True)

                        st.markdown(
                            f"""
                            <div class="signal-mix">
                                <div class="row"><span>Content similarity (CBF)</span><b>{breakdown['cbf_weight']:.0%}</b></div>
                                <div class="row"><span>Collaborative signal (CF)</span><b>{breakdown['cf_weight']:.0%}</b></div>
                            </div>
                            <div class="raw-scores">
                                CF {item['cf_score']:.2f} · CBF {item['cbf_score']:.2f} · HYBRIX Score {item['hybrid_score']:.2f}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

    st.markdown(
        '<div class="footer-note">HYBRIX recommendation pipeline · Real-time hybrid SVD + TF-IDF scoring</div>',
        unsafe_allow_html=True,
    )


elif page == "Under the hood":
    st.markdown('<div class="eyebrow">Inside HYBRIX</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-title">A little less magic.<br><span>A little more math.</span></div>',
        unsafe_allow_html=True,
    )

    st.write("")

    tabs = st.tabs(["How it works", "Data reality"])

    with tabs[0]:
        st.markdown(
            """
            <div class="surface">
                <div class="section-kicker">01 · User Interactions</div>
                <div class="section-title">Implicit Feedback Weighting</div>
                <div class="section-copy">
                    Views (1x), Cart-Adds (2x), and Transactions (3x) are converted into weighted intent signals.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown(
            """
            <div class="surface">
                <div class="section-kicker">02 · Content-Based Filtering</div>
                <div class="section-title">TF-IDF Vectorization & Cosine Similarity</div>
                <div class="section-copy">
                    Item properties and categories are converted into TF-IDF document vectors to measure item-to-item similarity.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown(
            """
            <div class="surface">
                <div class="section-kicker">03 · Collaborative Filtering</div>
                <div class="section-title">SVD Matrix Factorization</div>
                <div class="section-copy">
                    SVD factorizes the user-item rating matrix to capture latent behavioral preferences across all shoppers.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tabs[1]:
        pipeline, metadata = ensure_ready()
        stats = du.get_dataset_stats(pipeline, metadata)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Events", f"{stats['total_interactions']:,}")
        m2.metric("Unique Users", f"{stats['unique_users']:,}")
        m3.metric("Unique Items", f"{stats['unique_products']:,}")
        m4.metric("Sparsity", f"{stats['sparsity']:.2%}")


elif page == "Comparison":
    st.markdown('<div class="eyebrow">Model Benchmarking</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">HYBRIX vs. Popularity Baseline</div>', unsafe_allow_html=True)

    st.write("")

    pipeline, metadata = ensure_ready()

    sample_size = st.slider("Evaluation Sample Size (Users)", min_value=10, max_value=100, value=30, step=10)
    k = st.slider("Top-K Recommendations", min_value=5, max_value=20, value=10, step=5)

    if st.button("Run Model Evaluation", type="primary"):
        with st.spinner("Scoring test split..."):
            results = run_evaluation(pipeline["interactions"], metadata, sample_size, k)

        h_p = results["hybrid"]["precision_at_k"]
        h_r = results["hybrid"]["recall_at_k"]
        h_n = results["hybrid"]["ndcg_at_k"]

        p_p = results["popularity"]["precision_at_k"]
        p_r = results["popularity"]["recall_at_k"]
        p_n = results["popularity"]["ndcg_at_k"]

        c1, c2, c3 = st.columns(3)
        c1.metric(f"Precision@{k}", f"{h_p:.4f}", delta=f"{(h_p-p_p):+.4f} vs Pop")
        c2.metric(f"Recall@{k}", f"{h_r:.4f}", delta=f"{(h_r-p_r):+.4f} vs Pop")
        c3.metric(f"NDCG@{k}", f"{h_n:.4f}", delta=f"{(h_n-p_n):+.4f} vs Pop")

        fig = go.Figure(data=[
            go.Bar(name='HYBRIX Hybrid', x=['Precision@K', 'Recall@K', 'NDCG@K'], y=[h_p, h_r, h_n], marker_color='#65743A'),
            go.Bar(name='Popularity Baseline', x=['Precision@K', 'Recall@K', 'NDCG@K'], y=[p_p, p_r, p_n], marker_color='#CBD5E1')
        ])
        fig.update_layout(barmode='group', title=f"Ranking Performance (Top-{k})", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)