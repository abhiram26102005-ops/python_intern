# Movie Recommendation Engine (Advanced Version)

A hybrid recommender that uses real MovieLens ratings, genres, and tags. Explore recommendations for a MovieLens user, take the preference quiz, find similar movies, or inspect the held-out evaluation in a FastAPI web app.

## Features

- Three ranking methods for existing users, with original relevance scores and explanations tied to model signals.
- A new-user quiz with favorite genres and optional movie ratings.
- Cosine search and content-based recommendations for movies with little or no rating history.
- Optional Maximal Marginal Relevance (MMR) re-ranking with before-and-after comparisons.
- An evaluation dashboard and an executed Jupyter notebook with data exploration, tuning, and measured results.

## Stack and data

Python 3.12, FastAPI, HTML, CSS, JavaScript, Pandas, NumPy, Scikit-learn, Scikit-Surprise, and SciPy. Matplotlib, Jupyter, and pytest are available in the development environment.

The [MovieLens Latest Small release](https://grouplens.org/datasets/movielens/latest/) from GroupLens Research at the University of Minnesota contains 100,836 ratings and 3,683 tag events across 9,742 movies and 610 users. The offline training and evaluation tools download the official archive into `data/` as needed. They load titles, genres, tags, ratings, and available IMDb and TMDB IDs. The IDs are catalog metadata and require no third-party requests. Release years come from the title suffix when available. This release has no plot overviews. Cite F. Maxwell Harper and Joseph A. Konstan, *The MovieLens Datasets: History and Context* (2015). The bundled model includes MovieLens-derived data and is distributed under the [MovieLens terms](models/MOVIELENS-LICENSE.txt), which require GroupLens permission for commercial or revenue-bearing use.

## Architecture

```mermaid
flowchart LR
    ML[Official MovieLens archive] --> PREP[Clean and split interactions]
    PREP --> C[Genre and tag features]
    PREP --> S[Surprise SVD]
    PREP --> P[Training popularity]
    C --> A[Bundled trained model]
    S --> A
    P --> A
    A --> H[Hybrid scoring]
    H --> R[Optional MMR re-ranking]
    R --> UI[FastAPI and browser interface]
    A --> UI
    H --> E[Held-out evaluation]
    R --> E
    E --> D[Dashboard and notebook]
```

### Algorithms

1. **Prepare.** Clean free-text tags, preserve the latest rating per user/movie pair, fill missing genres, and join metadata by movie ID. Shuffle ratings independently within each user with seed 42. Give users with fewer than three ratings a training-only history and use approximately 70/15/15 for the other users. Drop tag events from held-out author/movie pairs before fitting TF-IDF.
2. **Content.** Normalize tag TF-IDF over unigrams and bigrams and multi-hot genres, then combine them into one normalized sparse feature matrix. Use cosine similarity for item search. Weight positive training ratings by `rating − 4 + 1` to build preference vectors.
3. **Collaborative.** Fit biased Surprise SVD. Try 16 combinations of latent factors, epochs, learning rate, and regularization. Select by validation RMSE. Transform clipped predicted ratings from [0.5, 5] into [0, 1] for ranking.
4. **Hybrid.** Compute `α × collaborative + (1 − α) × content` where both scores exist. Tune α from 0.1 to 0.9 in steps of 0.1 on validation nDCG@10 so both models contribute to warm-item scores. Use the available signal where only one model scores an item, or training popularity if neither is available. Validation rankings exclude training movies. The final artifact retains training-only ratings and profiles.
5. **Re-rank.** Start with the highest-scoring item from the Top 100. At each subsequent pick, maximize `0.70 × score − 0.25 × max cosine to selected items + 0.05 × normalized novelty`. Novelty is the negative log base two of the Laplace-smoothed probability based on training rating counts. Display original scores even when the re-ranker changes the order.

### Cold start

The quiz combines the movie and genre preference vectors when both are available. It blends 85% content similarity and 15% log-scaled training popularity. An empty quiz uses training popularity, and the recommendations exclude movies the quiz user rated. For catalog items with fewer than five training ratings, the hybrid uses content where available. The collaborative-only comparison uses popularity where SVD has no usable estimate. The notebook and tests reproduce both a new-user quiz and an actual MovieLens movie with zero training ratings.

### Held-out evaluation

Every model ranks the same full catalog for the same users, excluding each user's training and validation movies. Test ratings of at least 4 are relevant. Evaluation includes users with at least one relevant test item and macro-averages their results. Precision@K is hits divided by K. Recall@K is hits divided by the number of relevant test movies. nDCG@K discounts hits by log rank and divides by the best possible DCG. MAP@K averages per-user precision at the hit ranks with denominator `min(K, relevant count)`. Re-ranking is evaluated at K = 10 with the same held-out users and adds average original score, pairwise cosine distance, distinct genres per list, and novelty in bits.

### Measured results

The seed-42 split contains 70,614 training ratings, 15,111 validation ratings, and 15,111 test ratings. The selected SVD configuration uses 48 factors, 35 epochs, a learning rate of 0.01, and regularization of 0.075. It reached validation RMSE of **0.8696** on the 0.5–5 rating scale. The selected hybrid weight is **0.9** on the collaborative score, with validation nDCG@10 of **0.0221**.

Test results for 595 users with at least one relevant rating:

| Model | K | Precision | Recall | nDCG | MAP |
|---|---:|---:|---:|---:|---:|
| Content-based | 5 | 0.0040 | 0.0019 | 0.0054 | 0.0030 |
| Content-based | 10 | 0.0032 | 0.0028 | 0.0049 | 0.0021 |
| Content-based | 20 | 0.0031 | 0.0068 | 0.0060 | 0.0020 |
| Collaborative | 5 | 0.0319 | 0.0169 | 0.0345 | 0.0186 |
| Collaborative | 10 | 0.0257 | 0.0259 | 0.0345 | 0.0148 |
| Collaborative | 20 | 0.0205 | 0.0401 | 0.0370 | 0.0131 |
| Hybrid | 5 | 0.0171 | 0.0069 | 0.0178 | 0.0094 |
| Hybrid | 10 | 0.0151 | 0.0152 | 0.0190 | 0.0073 |
| Hybrid | 20 | 0.0123 | 0.0246 | 0.0208 | 0.0063 |

Collaborative SVD led on all four held-out metrics at each K. The hybrid provides a content-based route for items with limited rating history.

| Hybrid at K=10 | nDCG | Mean model score | Diversity | Genres per list | Novelty (bits) |
|---|---:|---:|---:|---:|---:|
| Original | 0.0190 | 0.8705 | 0.4013 | 7.30 | 13.2642 |
| Re-ranked | 0.0177 | 0.8500 | 0.6698 | 11.12 | 13.1298 |

Re-ranking broadens each list's genre coverage. In this run it also lowers held-out nDCG and measured novelty.

See [all ranking metrics](results/ranking_metrics.csv), [the re-ranking comparison](results/reranking_metrics.csv), and [split and evaluation metadata](results/evaluation.json). Charts cover [Precision](results/precision_comparison.png), [Recall](results/recall_comparison.png), [nDCG](results/ndcg_comparison.png), and [MAP](results/map_comparison.png).

## Project layout

```text
app.py                  FastAPI routes and cached artifact loading
public/                 HTML, CSS, and JavaScript
train.py                Feature fitting, SVD grid search and hybrid tuning
evaluate.py             Held-out ranking evaluation and charts
requirements.txt        Pinned Vercel runtime dependencies
requirements-dev.txt    Local server, tests, and notebook tools
.python-version         Python 3.12 runtime pin
vercel.json              Function bundle and duration settings
data/                   Downloaded archive and extracted MovieLens files
models/                 Bundled engine.pkl and MovieLens terms
results/                Validation grids, test metrics, charts, and run metadata
notebooks/evaluation.ipynb
src/                    Data preparation, models, ranking, and metrics
tests/                  Real-data and formula checks
```

## Run locally

Create a Python 3.12 environment. Use the pinned NumPy 1.26.4 and Surprise 1.1.5 Linux wheels to match the serialized model and Vercel runtime.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

On macOS or Linux, create it with `python3.12 -m venv .venv` and activate it with `source .venv/bin/activate`.

```bash
pip install -r requirements-dev.txt
python -m pytest tests/
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000`. API documentation is available at `/docs`. The Existing user page is a demonstration with MovieLens IDs and no account or password. The server reads the bundled model on its first inference request and reuses it within the process. If Windows Application Control blocks the Surprise extension, use Python 3.12 under WSL 2. [WSL installation guide](https://learn.microsoft.com/windows/wsl/install)

## Refresh the model and evaluation offline

The repository includes the previously trained artifact, evaluation data, and charts. Run training and evaluation together to refresh them. Use only artifacts generated by this project in a trusted environment. The serving API accepts quiz data and uses the bundled pickle file as its model source.

```bash
python train.py
python evaluate.py
```

Open the notebook with `jupyter notebook notebooks/evaluation.ipynb`, or execute it in place from the project root.

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks/evaluation.ipynb
```

## Deploy to Vercel from GitHub

1. Commit the project, including `models/engine.pkl`, `models/MOVIELENS-LICENSE.txt`, `public/`, and `results/`, and push the branch to GitHub. Keep the downloaded `data/` folder local.
2. Import the repository into Vercel. Use the repository root and the **FastAPI** framework preset. Keep the default install and build settings so the builder detects `app.py`, `requirements.txt`, and the Python 3.12 pin. The project requires no environment variables or external asset storage. [FastAPI on Vercel](https://vercel.com/docs/frameworks/backend/fastapi)
3. Check a Preview deployment. Open the home page, submit an existing-user recommendation request, and verify that the model evaluation page loads its tables and charts.

The Python function uses a 60-second request limit and serves the packaged model. Raw ratings files, notebooks, tests, and chart-generation dependencies stay out of the function bundle. The standard Vercel limits are 500 MB uncompressed per Python function and 2 GB of memory on Hobby with Fluid compute. The verified builder uses a smaller optimized bundle and fetches some locked Python wheels when a new worker starts. This startup step depends on package registry availability. Check hosted cold-start latency in the Preview deployment. [Vercel Functions limits](https://vercel.com/docs/functions/limitations)

Vercel's Python builder produced a function of about **236 MB uncompressed** in local verification. Its deferred wheels installed in **33.6 seconds** in a separate cold-start test. With dependencies available, a 30-result re-ranked request took **0.52 seconds** on first use and **0.08 seconds** at the warm median. The server peaked at about **207 MiB RSS** during the inference benchmark. Hosted timings will vary.

## Limitations and conclusion

MovieLens Latest Small is a historical snapshot of volunteer activity. A random within-user split estimates offline performance under this protocol. Unrated movies lack observed test relevance, tag coverage is sparse, and the quiz relies on self-reported preferences. The measured comparison is specific to this dataset and candidate policy. Use the ranking and re-ranking tables together to compare held-out relevance, variety, and novelty.
