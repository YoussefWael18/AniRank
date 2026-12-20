import pytest
from pyspark.sql import functions as F

from anirank.evaluation import errors, metrics, ranked
from anirank.models import MODELS
from anirank.models.als import build_als, implicit_feedback, implicit_scores, predict
from anirank.models.collaborative import cf_predictions, collaborative, similarities
from anirank.models.content import content
from anirank.preparation import clean
from anirank.sampling import candidates, history, split
from anirank.settings import PAIR
from anirank.spark import session


@pytest.fixture(scope="module")
def spark():
    s = session()
    yield s
    s.stop()


def test_clean(spark):
    raw = spark.createDataFrame(
        [(1, 1, 8), (1, 1, 10), (2, 1, -1), (2, 1, None), (2, 3, 9), (3, 1, 11)],
        "user_id int, anime_id int, rating int",
    )
    assert clean(raw, spark.range(1, 2).toDF("anime_id")).collect() == [(1, 1, 9.0)]


def test_models(spark):
    rows = [(u, i, 8 + (u + i) % 3) for u in range(1, 11) for i in range(1, 21)]
    ratings = spark.createDataFrame(rows, "user_id int, anime_id int, rating int")
    catalog = spark.range(1, 31).selectExpr(
        "cast(id as int) anime_id", "'Action, Drama' genre, 'TV' type"
    )
    train, test = split(ratings)
    assert train.join(test, PAIR).count() == 0
    items = candidates(train, test, catalog).cache()
    assert not items.join(train, PAIR).take(1)
    likes = history(train)
    users = items.select("user_id").distinct()
    explicit = build_als(10, 0.1).fit(train)
    predictions = predict(
        explicit.transform(items), train.agg(F.avg("rating")).first()[0]
    )
    assert predictions.filter("ALS < 1 or ALS > 10").count() == 0
    model = build_als(10, 0.1, 1.0).fit(implicit_feedback(train))
    weights = similarities(likes).cache()
    popularity = train.groupBy("anime_id").agg(F.count("*").alias("Popularity"))
    frames = {
        "Popularity": items.join(popularity, "anime_id", "left").fillna(
            0, ["Popularity"]
        ),
        "CF": collaborative(weights, likes, items),
        "ALS": implicit_scores(model, items),
        "Content": content(likes, items, catalog),
    }
    assert set(frames) == set(MODELS)
    expected = {(r.user_id, r.anime_id) for r in items.collect()}
    assert {u for u, i in expected} == {r.user_id for r in users.collect()}
    for name, frame in frames.items():
        rows = frame.collect()
        assert len(rows) == len(expected)
        assert {(r.user_id, r.anime_id) for r in rows} == expected
        assert all(r[name] is not None for r in rows)
    assert (
        errors(
            cf_predictions(weights, train, items.filter("rating is not null")),
            "CF_rating",
        )["rmse"]
        <= 9
    )
    assert (
        ranked(
            catalog.withColumn("user_id", F.lit(1)).withColumn("Popularity", F.lit(1)),
            "Popularity",
        )
        .filter("pos=1")
        .first()
        .anime_id
        == 1
    )


def test_metrics(spark):
    frame = spark.createDataFrame(
        [(1, 1, 8.0, 6.0), (1, 2, 3.0, 3.0)],
        "user_id int, anime_id int, rating double, ALS double",
    )
    assert metrics(frame, ranked(frame, "ALS")) == {
        "precision": 0.1,
        "recall": 1,
        "ndcg": 1,
    }
    assert metrics(frame, ranked(frame.filter("anime_id=2"), "ALS")) == {
        "precision": 0,
        "recall": 0,
        "ndcg": 0,
    }
    assert errors(frame) == pytest.approx({"rmse": 2**0.5, "mae": 1})


def test_full_catalog(spark):
    schema = "user_id int, anime_id int, rating double"
    train = spark.createDataFrame([(1, 1, 9.0), (2, 2, 8.0), (3, 3, 4.0)], schema)
    test = spark.createDataFrame([(1, 2, 8.0), (2, 4, 9.0), (3, 5, 9.0)], schema)
    catalog = spark.range(1, 7).toDF("anime_id")
    pool = candidates(train, test, catalog)
    # Title 5 only occurs in an ineligible viewer's test set. Title 6 is unrated.
    assert {(r.user_id, r.anime_id) for r in pool.collect()} == {
        (u, i) for u in (1, 2) for i in range(1, 6) if i != u
    }
    assert not pool.join(train, PAIR).take(1)
    assert pool.filter("rating is not null").count() == 2


def test_history_growth(spark):
    from anirank.sampling import pair_counts

    train = spark.range(60).selectExpr("1 user_id", "id anime_id", "9 rating")
    assert pair_counts(train) == {"12": 132, "50": 2450}
    assert history(train).count() == 50
    assert not history(train).exceptAll(history(train.repartition(2))).take(1)


def test_training_only_validation(spark):
    from anirank.models.als import implicit_feedback, validation_split

    ratings = spark.range(1, 501).selectExpr(
        "1 user_id", "id anime_id", "1 + id % 10 rating"
    )
    train, test = split(ratings)
    fit, val = validation_split(train)
    assert 0 < val.count() < train.count()
    assert fit.count() + val.count() == train.count()
    assert not fit.join(val, PAIR).take(1)
    assert not fit.union(val).join(test, PAIR).take(1)
    assert implicit_feedback(train).count() == train.count()
    assert {
        r.rating for r in implicit_feedback(train).select("rating").distinct().collect()
    } == {-1.0, 1.0}
    assert build_als(10, 0.1, 10.0).getImplicitPrefs()
    assert not build_als(10, 0.1).getImplicitPrefs()


def test_tfidf_profile_and_cosine(spark):
    from anirank.models.content import title_vectors, user_vectors

    catalog = spark.createDataFrame(
        [
            (1, "Slice of Life, Comedy", "TV"),
            (2, "Comedy", "Movie"),
            (3, "Drama", "TV"),
            (4, "Drama", "Movie"),
            (5, "Slice of Life, Comedy", "TV"),
        ],
        "anime_id int, genre string, type string",
    )
    likes = spark.createDataFrame([(1, 1), (1, 2), (2, 1)], "user_id int, anime_id int")
    vectors = title_vectors(catalog).cache()
    profiles = {r.user_id: r.profile for r in user_vectors(likes, vectors).collect()}
    assert all(v.size == 5 for v in profiles.values())
    a, b = [r.tfidf for r in vectors.orderBy("anime_id").take(2)]
    assert list(profiles[1]) == pytest.approx([(x + y) / 2 for x, y in zip(a, b)])
    candidates_df = spark.createDataFrame([(2, 5), (2, 4)], "user_id int, anime_id int")
    scores = {
        r.anime_id: r.Content for r in content(likes, candidates_df, catalog).collect()
    }
    assert scores == pytest.approx({5: 1.0, 4: 0.0})


def test_weighted_cf_and_fallback(spark):
    schema = "user_id int, anime_id int, rating double"
    train = spark.createDataFrame([(1, 1, 10.0), (1, 2, 2.0)], schema)
    judged = spark.createDataFrame([(1, 3, 7.0), (1, 4, 8.0)], schema)
    weights = spark.createDataFrame(
        [(1, 3, 0.75), (2, 3, 0.25)], "seed int, anime_id int, sim double"
    )
    predictions = cf_predictions(weights, train, judged)
    assert {r.anime_id: r.CF_rating for r in predictions.collect()} == {3: 8.0, 4: 6.0}
    assert errors(predictions, "CF_rating") == pytest.approx(
        {"mae": 1.5, "rmse": 2.5**0.5}
    )
