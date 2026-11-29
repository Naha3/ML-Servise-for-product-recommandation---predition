import pandas as pd

from app.evaluation import evaluate
from app.recommender import HybridRecommender


def _model(df):
    return HybridRecommender().fit(df)


def test_recommends_from_the_users_own_taste_cluster(clustered_interactions):
    df = clustered_interactions
    # a new user in cluster A who has only ever bought a1 and a2
    extra = pd.DataFrame(
        [("newA", "a1", "cat_A", 1.0, pd.Timestamp("2025-07-01")),
         ("newA", "a2", "cat_A", 1.0, pd.Timestamp("2025-07-02"))],
        columns=df.columns,
    )
    model = _model(pd.concat([df, extra]))
    recs = model.recommend("newA", k=6, exclude={"a1", "a2"})
    ids = [r.product_id for r in recs]
    assert ids[0] == "a3"  # the item people-like-them buy
    assert ids.index("a3") < min(ids.index(b) for b in ("b1", "b2", "b3"))


def test_cold_start_user_gets_popular_items_not_an_empty_list(clustered_interactions):
    model = _model(clustered_interactions)
    recs = model.recommend("someone-new", k=5)
    assert len(recs) == 5
    assert {r.reason for r in recs} == {"popular"}


def test_recently_bought_items_are_demoted(clustered_interactions):
    df = clustered_interactions
    fresh = pd.DataFrame(
        [("A0", "a1", "cat_A", 5.0, df["ts"].max())], columns=df.columns
    )
    base = _model(df).recommend("A0", k=6)
    after = _model(pd.concat([df, fresh])).recommend("A0", k=6)
    rank = lambda recs, pid: [r.product_id for r in recs].index(pid)  # noqa: E731
    assert rank(after, "a1") >= rank(base, "a1")


def test_similar_items_come_from_the_same_cluster(clustered_interactions):
    model = _model(clustered_interactions)
    sims = [r.product_id for r in model.similar("a1", k=2)]
    assert sims and all(s.startswith("a") for s in sims)
    assert model.similar("does-not-exist") == []


def test_exclude_and_k_are_respected(clustered_interactions):
    model = _model(clustered_interactions)
    recs = model.recommend("A1", k=3, exclude={"a1"})
    assert len(recs) == 3 and "a1" not in [r.product_id for r in recs]


def test_collaborative_signal_beats_popularity_on_a_temporal_holdout(clustered_interactions):
    report = evaluate(clustered_interactions, k=3, test_days=40)
    assert report["Item-item CF"]["precision@3"] >= report["Popularity"]["precision@3"]
    assert report["Hybrid (proposed)"]["ndcg@3"] >= report["Popularity"]["ndcg@3"]
    assert report["Hybrid (proposed)"]["users"] > 0
