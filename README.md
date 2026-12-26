# AniRank · AID 411 Big Data Project

An anime recommendation system built with Apache Spark. Four recommenders run on the 7.8M-row [CooperUnion Anime Recommendations Database](https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database), use the same train/test split, and are evaluated with the same metrics. A Streamlit dashboard shows the results.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YoussefWael18/AniRank/blob/main/AniRank.ipynb)

## What is in the repo

| Path | Purpose |
|---|---|
| `AniRank.ipynb` | The whole pipeline in one notebook: setup, Parquet, EDA, benchmark, split, four models, evaluation, export, dashboard launch |
| `dashboard/app.py` | Streamlit app that shows `dashboard/results.json` |
| `dashboard/src/` | React source of the dashboard UI (`bundle.js` is the built file) |
| `requirements.txt` | Python packages for running locally |

## Run on Google Colab

1. Click **Open in Colab** above.
2. `Runtime → Run all`. The notebook installs Spark, clones this repo, and downloads the dataset with `kagglehub`. If Kaggle asks for credentials, add `KAGGLE_USERNAME` and `KAGGLE_KEY` under Colab **Secrets**, or upload `anime.csv` and `rating.csv` to `/content/Dataset/`.
3. The last cell opens the dashboard through Colab's port proxy: a link for a new tab, and the dashboard inline under the cell.

A full run takes about 10–15 minutes on the free runtime. Set `QUICK_RUN = True` in the settings cell for a short rehearsal.

## Run locally

```bash
pip install -r requirements.txt          # Java 8, 11 or 17 is required by Spark 3.5
mkdir Dataset                            # put anime.csv and rating.csv here
jupyter lab AniRank.ipynb                # Run all
streamlit run dashboard/app.py
```

The dashboard reads `dashboard/results.json`. The committed copy comes from a full local run, so `streamlit run dashboard/app.py` works without running the notebook first.

## Pipeline

1. **Clean:** drop `-1` (watched, not rated), keep ratings 1–10 for known titles, average duplicate pairs. Store as Parquet.
2. **Explore:** rating distribution, ratings per user and title, genres, most-rated titles, matrix density.
3. **Benchmark:** aggregation and ALS fit time on 10%, 25%, 50% and 100% of the data.
4. **Split:** a hash of `(user_id, anime_id, seed)` sends about 20% of pairs to test. Every model uses this split.
5. **Models:**
   - **Popularity:** training rating count (baseline).
   - **Item CF:** cosine similarity between titles from co-likes. Also predicts ratings for RMSE/MAE.
   - **ALS:** explicit ALS tuned by validation RMSE (RMSE/MAE), implicit ALS for ranking with `alpha` tuned by validation NDCG. Tuning uses training data only.
   - **Content:** TF-IDF on genres and type (`CountVectorizer` + `IDF`), cosine to the viewer's liked-title profile.
6. **Evaluate:** each viewer is ranked over the **full catalog** of rated titles minus their training history. A test rating of 8+ is relevant. Metrics: Precision@10, Recall@10, NDCG@10, RMSE and MAE.

## Author

Youssef Wael · AID 411 · Fall 2026
