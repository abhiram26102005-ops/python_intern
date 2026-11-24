"""Evaluate the frozen model on held-out test ratings and export charts."""

import json
from threading import Lock

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from src.data_preprocessing import load_dataset, split_ratings
from src.hybrid_model import METHODS
from src.metrics import K_VALUES, METRICS, ranking_metrics
from src.reranking import list_statistics, rank, rerank
from src.utils import RELEVANCE, RESULTS, SEED, atomic_path, write_json
from train import eligible_users, load_or_train

RANKING_FILE = RESULTS / "ranking_metrics.csv"
RERANKING_FILE = RESULTS / "reranking_metrics.csv"
REPORT_FILE = RESULTS / "evaluation.json"
CHARTS = {metric: RESULTS / f"{metric.lower()}_comparison.png" for metric in METRICS}
RERANK_K = 10
REPORT_VERSION = 1
REPORT_LOCK = Lock()
PALETTE = ("#6F9EDC", "#5DBDA6", "#F5BB65")


def evaluate(engine, test):
    relevance = eligible_users(test)
    if not relevance:
        raise ValueError("Evaluation requires users with relevant held-out movies.")
    ranking_rows, reranking_rows = [], []
    features = engine.content.features
    popularity = engine.popularity
    movie_ids = engine.content.movie_ids
    for user_id, relevant in relevance.items():
        preference = engine.preference(user_id)
        eligible = engine.unseen_candidates(user_id, preference.rated)
        for method in METHODS:
            scores = engine.scores(preference, method)
            ordered = rank(scores, eligible, max(K_VALUES))
            for k in K_VALUES:
                metrics = ranking_metrics(movie_ids[ordered], relevant, k)
                ranking_rows.append({"model": method, "k": k, **metrics})
            if method == "Hybrid":
                diversified = rerank(scores, eligible, features, popularity.normalized_novelty, RERANK_K)
                for label, rows in (("Original", ordered[:RERANK_K]), ("Re-ranked", diversified)):
                    metrics = ranking_metrics(movie_ids[rows], relevant, RERANK_K)
                    statistics = list_statistics(
                        rows, scores, features, popularity.novelty, engine.content.text_width
                    )
                    reranking_rows.append({"variant": label, **metrics, **statistics})
    ranking = pd.DataFrame(ranking_rows).groupby(["model", "k"], sort=False).mean().reset_index()
    reranking = pd.DataFrame(reranking_rows).groupby("variant", sort=False).mean().reset_index()
    return ranking, reranking, len(relevance)


def comparison_figure(ranking, metric):
    figure = Figure(figsize=(7.2, 3.8), layout="constrained", facecolor="#10131B")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.set_facecolor("#191F2B")
    positions = np.arange(len(K_VALUES))
    width = 0.24
    for index, (method, color) in enumerate(zip(METHODS, PALETTE)):
        values = ranking.loc[ranking["model"].eq(method)].set_index("k")[metric].reindex(K_VALUES)
        axis.bar(positions + width * (index - 1), values, width, label=method, color=color)
    axis.set_xticks(positions, [f"Top {k}" for k in K_VALUES])
    axis.set_ylabel(metric, color="#F4F1EB")
    axis.set_title(f"{metric} on held-out MovieLens ratings", loc="left", color="#F4F1EB", pad=12)
    axis.tick_params(colors="#F4F1EB", length=0)
    axis.grid(axis="y", alpha=0.16)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.legend(loc="upper right", ncols=3, frameon=False, labelcolor="#F4F1EB", fontsize=8)
    axis.margins(y=0.22)
    return figure


def export_evaluation(run):
    _, ratings, _ = load_dataset()
    training, validation, test = split_ratings(ratings)
    ranking, reranking, users = evaluate(run.engine, test)
    for frame, path in ((ranking, RANKING_FILE), (reranking, RERANKING_FILE)):
        with atomic_path(path) as temporary:
            frame.to_csv(temporary, index=False, float_format="%.8f")
    for metric, path in CHARTS.items():
        with atomic_path(path) as temporary:
            comparison_figure(ranking, metric).savefig(temporary, format="png", dpi=150)
    report = {
        "version": REPORT_VERSION,
        "model_signature": run.signature,
        "seed": SEED,
        "relevance_threshold": RELEVANCE,
        "evaluation_users": users,
        "split_sizes": {"train": len(training), "validation": len(validation), "test": len(test)},
        "hybrid_alpha": run.engine.alpha,
        "reranking_k": RERANK_K,
    }
    write_json(REPORT_FILE, report)
    return report


def ensure_evaluation(run):
    with REPORT_LOCK:
        if all(path.is_file() for path in (RANKING_FILE, RERANKING_FILE, REPORT_FILE, *CHARTS.values())):
            try:
                report = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
                if report.get("version") == REPORT_VERSION and report.get("model_signature") == run.signature:
                    return report
            except (ValueError, AttributeError):
                pass
        return export_evaluation(run)


def main():
    report = export_evaluation(load_or_train())
    print(f"Evaluated {report['evaluation_users']} users.")
    print(pd.read_csv(RANKING_FILE).to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(pd.read_csv(RERANKING_FILE).to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Saved CSV, JSON and four charts to {RESULTS}")


if __name__ == "__main__":
    main()
