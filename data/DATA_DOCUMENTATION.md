# Data Documentation

## 1. What data is being used?
Four synthetic marketplace tables (`data/`):

- **products.csv** — 150 listings across 6 categories (electronics, home, kitchen, beauty, fitness, books): title, brand, category, price, review_rating, description. 20 listings are flagged `is_new` and deliberately have **zero interactions** (cold-start test set).
- **users.csv** — 300 customers with signup dates.
- **interactions.csv** — 12,652 purchases: user, product, quantity, unit_price, date (2024, chronological).
- **ratings.csv** — 5,035 explicit 1-5 ratings attached to ~40% of purchases.

## 2. Why was this data selected?
A hybrid recommender needs exactly three things to be testable: an interaction matrix for collaborative filtering, item text/attributes for content-based filtering, and explicit ratings for matrix estimation. The marketplace shape (many products, sparse purchases, coarse categories) reproduces the real failure modes: cold-start for new listings, popularity dominance on sparse data, and thin text that inflates confidence in content features. The `is_new` products make the cold-start claim falsifiable instead of assumed.

## 3. How was the data obtained?
Generated entirely by `src/generate_data.py` (seed 42). Each user draws Dirichlet category affinities and a personal budget; purchase propensity is affinity x budget-price-fit x hidden product quality x a popularity prior (zero for new listings). Ratings are quality- and affinity-driven with noise. No external or real customer data was used.

## 4. Where is the data located and how often is it refreshed?
`data/products.csv`, `data/users.csv`, `data/interactions.csv`, `data/ratings.csv`. Static snapshot; regenerate with `python src/generate_data.py`. In production, interactions and ratings would stream in per session, and new listings would enter the `is_new` cohort daily until they accumulate interactions.

## 5. What does the data look like? (schema / data dictionary)
| File | Key columns | Notes |
|---|---|---|
| products.csv | product_id, title, category, brand, price, review_rating, description, is_new | 150 rows; `is_new=1` => 20 zero-interaction listings |
| users.csv | user_id, signup_date | 300 rows |
| interactions.csv | interaction_id, user_id, product_id, quantity, unit_price, date | unit_price equals the product price at purchase |
| ratings.csv | rating_id, user_id, product_id, rating | 1-5 integers, subset of purchases |

Hidden generator state (category affinities, budgets, quality) is NOT in the files — models see only observable behavior, as in production.

## 6. What are the known issues in the data?
- Matrix is sparse: 12.6% of user-product cells have purchases; each user leaves only 1-16 test purchases for evaluation, so hit-rate differences below ~0.02 are noise.
- Text is templated (category-flavored descriptions), so TF-IDF content features are coarse; content retrieval scores (hit@5 0.039) underestimate real catalogs with rich text and underestimate content's noise too.
- `unit_price` equals list price (no promotions/discounts observed), so the AOV proxy ignores markdown behavior.
- Purchase-only interactions conflate interest with affordability; budget-fit preference is baked in by the generator and cannot be separated from price sensitivity.
- Ratings only exist on purchased items (self-selection bias), the classic MNAR problem in recommender datasets.

## 7. How was the data altered for analysis?
Per-user chronological holdout: the last 20% of each user's purchases (minimum 1, users with >=5 interactions enter evaluation) becomes the test set and is REMOVED from the interaction matrix before every model — no future leakage. Interactions become a weighted count matrix (quantity); products become a TF-IDF matrix over title+category+description; ratings become a centered user x item matrix (user means subtracted) for low-rank SVD estimation. No imputation of missing cells: absent interactions are treated as "unknown," not zero-preference, except where the matrix methods inherently require zeros.

## 8. Privacy / compliance
Fully synthetic: no real users, purchases, or ratings. Safe to publish. In a real marketplace, purchase histories are personal data; the same pipeline would need consent, retention limits, and user-level opt-out.
