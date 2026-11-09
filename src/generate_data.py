"""Generate synthetic marketplace data for the hybrid recommender.

Seed 42. Files written to data/:
  products.csv     150 listings (6 categories; 20 of them are brand-new
                   listings with zero interactions on purpose - cold-start test)
  users.csv        300 customers
  interactions.csv ~14k purchases (user, product, quantity, unit_price, date)
  ratings.csv      explicit 1-5 ratings on a subset of purchases

Generation logic (hidden, never exposed to models):
  - each user has Dirichlet category affinities and a personal budget;
    purchase propensity = category affinity x budget fit x product quality
  - the 20 "new" products have zero popularity weight, so collaborative
    signals cannot rank them at all; only content can.
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

CATEGORIES = {
    "electronics": dict(base_price=180.0, sigma=0.45,
                        brands=("Voltio", "NexGear", "CoreTech"),
                        nouns=("earbuds", "speaker", "charger", "hub", "camera"),
                        adjectives=("wireless", "compact", "fast-charging")),
    "home": dict(base_price=60.0, sigma=0.5,
                 brands=("CozyNest", "UrbanLoft", "HarborLane"),
                 nouns=("lamp", "rug", "organizer", "mirror", "cushion"),
                 adjectives=("minimalist", "woven", "scandinavian")),
    "kitchen": dict(base_price=45.0, sigma=0.5,
                    brands=("ChefEdge", "PurePrep", "IronKettle"),
                    nouns=("knife", "pan", "kettle", "blender", "scale"),
                    adjectives=("stainless", "nonstick", "precision")),
    "beauty": dict(base_price=28.0, sigma=0.55,
                   brands=("GlowLab", "Pure Ritual", "AuraDay"),
                   nouns=("serum", "cleanser", "mask", "oil", "brush"),
                   adjectives=("hydrating", "brightening", "gentle")),
    "fitness": dict(base_price=40.0, sigma=0.6,
                    brands=("FlexCore", "TrailPeak", "ZenMotion"),
                    nouns=("band", "mat", "dumbbell", "bottle", "watch"),
                    adjectives=("resistance", "foldable", "ergonomic")),
    "books": dict(base_price=18.0, sigma=0.5,
                  brands=("PageTurn", "Inkwell", "MarginPress"),
                  nouns=("cookbook", "biography", "manual", "novel", "atlas"),
                  adjectives=("illustrated", "annotated", "revised")),
}
N_PRODUCTS = 150
N_USERS = 300
N_NEW_PRODUCTS = 20


def generate_dataset():
    rng = np.random.default_rng(SEED)

    products = []
    for i in range(N_PRODUCTS):
        cat = CATEGORIES[list(CATEGORIES)[i % len(CATEGORIES)]]
        name = list(CATEGORIES)[i % len(CATEGORIES)]
        brand = cat["brands"][i % len(cat["brands"])]
        noun = cat["nouns"][rng.integers(0, len(cat["nouns"]))]
        adj = cat["adjectives"][rng.integers(0, len(cat["adjectives"]))]
        price = round(float(np.exp(np.log(cat["base_price"])
                                   + rng.normal(0, cat["sigma"]))), 2)
        quality = float(rng.beta(5, 2))
        review_rating = round(float(np.clip(3.2 + 2.2 * quality
                                            + rng.normal(0, 0.15), 1, 5)), 1)
        description = (f"{adj} {noun} by {brand} - {name} essential for "
                       f"everyday use, durable build, easy setup")
        products.append(dict(
            product_id=f"P{i:03d}", title=f"{brand} {adj} {noun}",
            category=name, brand=brand, price=price,
            review_rating=review_rating, description=description,
            is_new=0))
    products = pd.DataFrame(products)
    new_ids = products["product_id"].sample(N_NEW_PRODUCTS, random_state=SEED)
    products.loc[products["product_id"].isin(new_ids), "is_new"] = 1

    users = pd.DataFrame(dict(
        user_id=[f"U{i:03d}" for i in range(N_USERS)],
        signup_date=pd.date_range("2023-06-01", periods=N_USERS, freq="2D")
        .strftime("%Y-%m-%d")))

    cat_names = list(CATEGORIES)
    cat_idx = {c: i for i, c in enumerate(cat_names)}
    price_arr = products["price"].to_numpy()
    cat_arr = np.array([cat_idx[c] for c in products["category"]])

    qualities = np.array([
        float(rng.beta(5, 2)) for _ in range(N_PRODUCTS)])
    popularity = rng.lognormal(0, 0.9, N_PRODUCTS)
    popularity[products["is_new"].to_numpy() == 1] = 0.0

    rows = []
    rating_rows = []
    dates = pd.date_range("2024-01-01", "2024-12-31")
    for u in range(N_USERS):
        alpha = np.full(len(cat_names), 0.6)
        favorite = rng.choice(len(cat_names), size=rng.integers(2, 4),
                              replace=False)
        alpha[favorite] = rng.uniform(4.0, 9.0)
        affinity = rng.dirichlet(alpha)
        budget = float(np.exp(
            affinity @ np.log([p["base_price"]
                               for p in CATEGORIES.values()])
            + rng.normal(0, 0.35)))
        n_purch = int(rng.integers(8, 80))
        weights = affinity[cat_arr] * popularity * qualities
        log_fit = (np.log(price_arr) - np.log(budget)) / 0.65
        weights *= np.exp(-0.5 * log_fit ** 2)
        if weights.sum() <= 0:
            continue
        weights /= weights.sum()
        picks = rng.choice(N_PRODUCTS, size=n_purch, p=weights)
        order_dates = np.sort(rng.choice(len(dates), size=n_purch))
        for k, p in enumerate(picks):
            qty = 1 + (price_arr[p] < 40) * int(rng.poisson(0.8))
            rows.append(dict(
                user_id=f"U{u:03d}", product_id=products["product_id"][p],
                quantity=int(qty), unit_price=round(float(price_arr[p]), 2),
                date=dates[order_dates[k]].strftime("%Y-%m-%d")))
            if rng.random() < 0.4:
                cat_aff = affinity[cat_arr[p]] / affinity.max()
                r = 1 + 4 * (0.6 * qualities[p] + 0.4 * cat_aff) \
                    + rng.normal(0, 0.35)
                rating_rows.append(dict(
                    user_id=f"U{u:03d}", product_id=products["product_id"][p],
                    rating=int(np.clip(round(r), 1, 5))))

    interactions = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    interactions.insert(0, "interaction_id",
                        [f"I{i:05d}" for i in range(len(interactions))])
    ratings = pd.DataFrame(rating_rows)
    ratings.insert(0, "rating_id", [f"R{i:05d}" for i in range(len(ratings))])

    DATA_DIR.mkdir(exist_ok=True)
    products.to_csv(DATA_DIR / "products.csv", index=False)
    users.to_csv(DATA_DIR / "users.csv", index=False)
    interactions.to_csv(DATA_DIR / "interactions.csv", index=False)
    ratings.to_csv(DATA_DIR / "ratings.csv", index=False)
    return products, users, interactions, ratings


if __name__ == "__main__":
    products, users, interactions, ratings = generate_dataset()
    touched = interactions["product_id"].nunique()
    print(f"products {len(products)} (new/cold {int(products['is_new'].sum())}), "
          f"users {len(users)}, interactions {len(interactions)}, "
          f"ratings {len(ratings)}")
    print(f"products with >=1 interaction: {touched}")
