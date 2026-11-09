# Project 16 - Personalized Product Recommendations for an E-commerce Marketplace

A marketplace wants recommendation rails that lift engagement and average order value. This project builds and evaluates the full recommender toolkit — collaborative filtering, content-based filtering, matrix estimation, and a hybrid blend — on a sparse synthetic marketplace, and tests the claims recommenders usually make (hybrid is best; content solves cold start; personalization raises order value) instead of assuming them.

## What this project answers
- Does personalization actually beat a popularity rail on sparse purchase data?
- Does blending content + collaborative filtering improve retrieval, or does the text just add noise?
- Can low-rank matrix estimation predict explicit ratings better than a user-mean baseline?
- Which strategy can show customers **brand-new listings** (zero interactions)?
- What do recommended baskets look like in dollars, versus what users actually spend?

## Assumptions
- Offline top-N evaluation with a per-user chronological 20% holdout is a fair proxy for production quality (candidate set excludes already-purchased items).
- Purchases imply preference; no negative feedback signal is available.
- Ratings exist only on purchased items (selection bias), so rating-RMSE is measured on that population only.
- Text = title + category + description; with only 6 coarse categories, content features are expected to be thin.
- Hit-rate differences smaller than ~0.02 are treated as noise given 1-16 test purchases per user.

## Folder structure
```
project_16_hybrid_recommender/
├── data/
│   ├── products.csv            # 150 listings (20 with zero interactions)
│   ├── users.csv               # 300 customers
│   ├── interactions.csv        # 12,652 purchases
│   ├── ratings.csv             # 5,035 explicit ratings
│   └── DATA_DOCUMENTATION.md
├── src/
│   ├── generate_data.py        # synthetic generator (seed 42)
│   ├── recommender.py          # CF, content, SVD, hybrid, evaluation
│   └── main.py
├── notebook/
│   └── hybrid_recommender.ipynb
└── outputs/                    # charts (PNG)
```

## Install prerequisites
Python 3.11 with:
```
numpy, pandas, matplotlib, scikit-learn
```
See `requirements.txt`.

## Run the Python program
```
cd project_16_hybrid_recommender
python src/main.py
```
It builds the user x product matrix, scores five strategies, tunes the hybrid weight grid, evaluates hit@5/hit@10/coverage, runs matrix-estimation rating RMSE across component counts, audits cold-start visibility, prints the AOV proxy, and writes charts to `outputs/`.

## Run the notebook
```
cd notebook
jupyter notebook hybrid_recommender.ipynb
```
The notebook reads `../data/` and reproduces the analysis interactively.

## Optional: recreate the data
```
python src/generate_data.py
```
Deterministic with seed 42.

## Key observations (what the output means)
- **Personalization clearly beats the popularity default**: item-CF hit@5 0.080 vs popularity 0.037 on a 12.6%-density matrix, with coverage 87 vs 5 products. Hit-rates look small in absolute terms — that is normal when each user has only a handful of future purchases and ~150 candidates.
- **The tuned hybrid (w_cf=0.75) does NOT beat pure CF** (0.077 vs 0.080): with 6 coarse categories, TF-IDF text adds noise to retrieval. A hybrid is not automatically better than its best component — the grid search is what proved it here.
- **Cold start is where content earns its keep**: it is the only strategy that surfaces the 20 new listings for anyone (mean percentile 0.50, 238/300 users see a new item in their top-20; popularity/CF/SVD/hybrid: 0/300). The hit-rate-tuned hybrid buries every new listing — tuning on hit@5 alone silently kills new-product discovery, so keep a separate content-scored rail.
- **Matrix estimation follows the textbook curve**: held-out rating RMSE drops from 0.757 (user-mean) to a minimum 0.701 at k=10 low-rank components, then climbs to 0.713 at k=25 — low rank regularizes, extra components overfit sparse rating cells.
- **AOV proxy, stated honestly**: popularity rails basket $44.82 of top-5 price versus $61.04 actually purchased; personalized rails sit at $53.73-58.99. Personalization closes most of the gap between what is recommended and what users buy — that is an offline proxy for AOV lift, not causal proof.

## Improvements / next steps
- Richer product text (specs, reviews) plus learned embeddings to make content retrieval competitive.
- Explicit negative signal (impressions without clicks) to replace the absent-=-zero assumption.
- Two-rail deployment with an explicit new-listing quota, measured by new-item sales share.
- Learning-to-rank or neural CF (implicit-feedback ALS/BPR) with proper negative sampling.
- Online A/B test (CTR, AOV, new-item discovery rate) — the only way to turn the proxy into a business claim.
