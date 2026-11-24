"""Streamlit interface for the MovieLens recommendation engine."""

import logging
from zipfile import BadZipFile

import pandas as pd
import streamlit as st

from evaluate import CHARTS, RANKING_FILE, RERANKING_FILE, ensure_evaluation
from src.hybrid_model import METHODS
from src.utils import MIN_ITEM_RATINGS, RELEVANCE
from train import MODEL_FILE, load_or_train

TITLE = "Movie Recommendation Engine (Advanced Version)"
PAGES = ("Home", "Existing user", "New user quiz", "Similar movies", "Model evaluation")


@st.cache_resource(show_spinner=False)
def get_run():
    return load_or_train()


@st.cache_data(show_spinner=False)
def get_evaluation(signature, _run):
    report = ensure_evaluation(_run)
    return report, pd.read_csv(RANKING_FILE), pd.read_csv(RERANKING_FILE)


def navigate(page):
    st.session_state["page"] = page


def home():
    st.title(TITLE)
    st.markdown(
        "Discover movies through your tastes and the views of MovieLens raters. "
        "The hybrid model combines genre and tag similarity with ratings predicted by SVD."
    )
    existing, new = st.columns(2)
    with existing:
        with st.container(border=True):
            st.subheader("Try a MovieLens profile")
            st.write("Compare all three models using a MovieLens profile.")
            st.button("Explore existing users", type="primary", on_click=navigate, args=(PAGES[1],))
    with new:
        with st.container(border=True):
            st.subheader("Find movies for your taste")
            st.write("Choose genres and rate movies you have seen.")
            st.button("Take the preference quiz", on_click=navigate, args=(PAGES[2],))


def display_movie(movie, title, score, reasons, *, score_label="Recommendation score"):
    metadata = []
    if pd.notna(movie["year"]):
        metadata.append(str(movie["year"]))
    metadata.extend(movie["genres"])
    with st.container(border=True):
        st.markdown("**" + title + "**")
        st.caption(" · ".join(metadata) if metadata else "Catalog metadata unavailable")
        st.markdown(f"`{score:.3f}`  {score_label}")
        with st.expander("Why recommended?"):
            for reason in reasons:
                st.write(reason)


def render_recommendations(engine, results, comparison, diversify):
    st.subheader("Personalized recommendations")
    if not results:
        st.info("There are no eligible movies for these preferences.")
        return
    if diversify:
        with st.expander("Compare before and after re-ranking"):
            frame = pd.DataFrame.from_dict(comparison, orient="index").rename(columns={
                "mean_score": "Mean model score",
                "diversity": "Diversity",
                "genre_coverage": "Genres",
                "novelty_bits": "Novelty (bits)",
            })
            st.dataframe(frame.style.format({"Genres": "{:d}"}, precision=3), width="stretch")
    for result in results:
        movie = engine.catalog.loc[result["movie_id"]]
        display_movie(movie, movie["title"], result["score"], result["explanations"])


def existing_user(engine):
    st.title("Existing user")
    st.write("Select a MovieLens test user to explore recommendations based on their training ratings.")
    user_id = st.selectbox("MovieLens user ID", sorted(engine.validation_history), index=None)
    left, right = st.columns([2, 1])
    method = left.selectbox("Recommendation model", METHODS, index=METHODS.index("Hybrid"))
    limit = right.slider("Number of movies", 5, 30, 10)
    diversify = st.toggle("Diversify the list", key="existing_diversity")
    if user_id is None:
        return
    ratings = engine.history[user_id]
    liked = sum(value >= RELEVANCE for value in ratings.values())
    st.caption(f"{len(ratings):,} training ratings · {liked:,} liked movies")
    results, comparison = engine.recommend(
        user_id=user_id, method=method, limit=limit, diversify=diversify
    )
    render_recommendations(engine, results, comparison, diversify)


def new_user(engine):
    st.title("New user preference quiz")
    st.write("Choose favorite genres, rate movies you know, or combine both.")
    genres = st.multiselect("Favorite genres", engine.content.genres.classes_.tolist())
    titles = engine.catalog["title"].to_dict()
    selected = st.multiselect(
        "Movies you have seen", list(titles), format_func=titles.__getitem__, max_selections=5
    )
    ratings = {
        movie_id: st.slider(
            f"Your rating for {titles[movie_id]}", 0.5, 5.0, 4.0, 0.5, key=f"rating_{movie_id}"
        )
        for movie_id in selected
    }
    left, right = st.columns(2)
    limit = left.slider("Number of movies", 5, 30, 10, key="quiz_limit")
    diversify = right.toggle("Diversify the list", key="quiz_diversity")
    submitted = st.button("Generate recommendations", type="primary")
    if submitted or st.session_state.get("quiz_submitted", False):
        st.session_state["quiz_submitted"] = True
        results, comparison = engine.recommend(
            genres=genres, ratings=ratings, method="Quiz", limit=limit, diversify=diversify
        )
        render_recommendations(engine, results, comparison, diversify)


def similar_movies(engine):
    st.title("Similar movies")
    st.write("Search the catalog for a movie to find titles with similar genres or tags.")
    titles = engine.catalog["title"].to_dict()
    movie_id = st.selectbox(
        "Search movie titles", list(titles), index=None, format_func=titles.__getitem__
    )
    limit = st.slider("Number of similar movies", 5, 30, 10)
    if movie_id is None:
        return
    source = engine.catalog.loc[movie_id]
    count = engine.popularity.counts[engine.content.indices[movie_id]]
    if count < MIN_ITEM_RATINGS:
        st.caption(f"This movie has {count} training ratings. Similarity uses catalog features.")
    results = engine.content.similar(movie_id, limit)
    if not results:
        st.info("This movie has no usable genre or tag matches in the catalog.")
    for similar_id, score in results:
        movie = engine.catalog.loc[similar_id]
        genres = sorted(set(movie["genres"]) & set(source["genres"]))
        tags = engine.content.matching_tags(movie["tags"], source["tags"])
        reasons = [f"Cosine similarity between the two feature vectors is {score:.3f}."]
        if genres:
            reasons.append(f"Shared genres ({', '.join(genres)}).")
        if tags:
            reasons.append(f"Shared tags ({', '.join(tags[:4])}).")
        display_movie(movie, movie["title"], score, reasons, score_label="Cosine similarity")


def evaluation_dashboard(run):
    st.title("Model evaluation")
    with st.spinner("Loading held-out results…"):
        report, ranking, reranking = get_evaluation(run.signature, run)
    columns = st.columns(3)
    columns[0].metric("Test users", report["evaluation_users"])
    columns[1].metric("Minimum relevant rating", f"{report['relevance_threshold']:g} / 5")
    columns[2].metric("Collaborative weight", f"{report['hybrid_alpha']:.0%}")
    st.caption(
        "All models use the same users and full-catalog candidates after excluding training and validation movies."
    )
    st.subheader("Ranking metrics")
    st.dataframe(ranking.style.format({metric: "{:.4f}" for metric in CHARTS}), hide_index=True)
    tabs = st.tabs(list(CHARTS))
    for tab, metric in zip(tabs, CHARTS):
        with tab:
            st.image(str(CHARTS[metric]), width="stretch")
    with st.expander("What the metrics measure"):
        st.markdown(
            "- **Precision@K** measures the fraction of the first K movies that were relevant.\n"
            "- **Recall@K** measures the fraction of a user's relevant test movies found in the first K.\n"
            "- **nDCG@K** gives more credit for relevant movies that appear earlier.\n"
            "- **MAP@K** averages precision at the ranks where relevant movies appear across users."
        )
    st.subheader(f"Hybrid re-ranking at {report['reranking_k']}")
    st.dataframe(reranking.style.format(precision=4), hide_index=True)
    st.caption(
        "Diversity is mean pairwise cosine distance. Genre coverage counts distinct genres per list. "
        "Novelty is mean training-based self-information in bits. Mean score uses the original hybrid scores."
    )


def main():
    st.set_page_config(page_title=TITLE, page_icon="🎬", layout="wide")
    st.html("""
        <style>
            button[data-testid="stBaseButton-primary"] { color: #10131B; }
            @media (max-width: 640px) {
                [data-testid="stMainBlockContainer"] { padding-top: 4.5rem; }
                [data-testid="stMainBlockContainer"] h1 { font-size: 2rem; }
            }
        </style>
    """)
    with st.sidebar:
        st.markdown("### MovieLens Explorer")
        page = st.radio("Explore", PAGES, key="page", label_visibility="collapsed")
        st.divider()
        st.caption("MovieLens Latest Small · GroupLens")
    if page == "Home":
        home()
        return
    try:
        message = "Loading the recommendation engine…" if MODEL_FILE.exists() else (
            "Downloading MovieLens and tuning models on first run. This can take a few minutes."
        )
        with st.spinner(message):
            run = get_run()
        if page == "Model evaluation":
            evaluation_dashboard(run)
        else:
            render = {
                "Existing user": existing_user,
                "New user quiz": new_user,
                "Similar movies": similar_movies,
            }
            render[page](run.engine)
    except (OSError, ValueError, BadZipFile):
        logging.exception("MovieLens application initialization failed")
        st.error("MovieLens initialization failed. Check the server logs and retry.")
        if st.button("Retry initialization"):
            st.rerun()


if __name__ == "__main__":
    main()
