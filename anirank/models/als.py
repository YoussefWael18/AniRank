"""Tune on the outer training partition only. Refit both objectives on all of it."""

from itertools import product

from pyspark.ml.recommendation import ALS
from pyspark.sql import functions as F

from ..sampling import candidates
from ..settings import ALS_OPTIONS, EXPERIMENT, PAIR


def validation_split(train):
    bucket = F.pmod(
        F.xxhash64(*PAIR, F.lit(EXPERIMENT["seed"] + 1)),
        F.lit(ALS_OPTIONS["validation_modulus"]),
    )
    return train.filter(bucket != 0), train.filter(bucket == 0)


def build_als(rank, reg, alpha=None):
    return ALS(
        userCol="user_id",
        itemCol="anime_id",
        ratingCol="rating",
        rank=rank,
        regParam=reg,
        maxIter=ALS_OPTIONS["maxIter"],
        numUserBlocks=ALS_OPTIONS["numUserBlocks"],
        numItemBlocks=ALS_OPTIONS["numItemBlocks"],
        implicitPrefs=alpha is not None,
        alpha=alpha if alpha is not None else 1.0,
        coldStartStrategy="nan",
        seed=EXPERIMENT["seed"],
    )


def implicit_feedback(train):
    # Signed unit events preserve every pair. Negative events encode preference 0.
    liked = F.col("rating") >= EXPERIMENT["like_threshold"]
    return train.withColumn("rating", F.when(liked, 1.0).otherwise(-1.0))


def predict(frame, mean):
    prediction = F.col("prediction")
    return frame.withColumn(
        "ALS",
        F.when(prediction.isNull() | F.isnan(prediction), mean).otherwise(
            F.least(F.lit(10.0), F.greatest(F.lit(1.0), prediction))
        ),
    )


def implicit_scores(model, items):
    return (
        model.transform(items)
        .select(*PAIR, "rating", F.col("prediction").alias("ALS"))
        .fillna(0.0, ["ALS"])
    )


def tune(train):
    """Minimize validation RMSE, then maximize validation NDCG at fixed rank/reg."""
    from ..evaluation import errors, metrics, ranked

    fit, validation = validation_split(train)
    fit, validation = fit.cache(), validation.cache()
    mean = fit.agg(F.avg("rating")).first()[0]
    trials = {
        "fit_rows": fit.count(),
        "validation_rows": validation.count(),
        "explicit": [],
        "implicit": [],
    }
    for rank, reg in product(ALS_OPTIONS["ranks"], ALS_OPTIONS["regularization"]):
        model = build_als(rank, reg).fit(fit)
        trial = dict(
            rank=rank, reg=reg, **errors(predict(model.transform(validation), mean))
        )
        trials["explicit"].append(trial)
        print("Validation", trial, flush=True)
        del model

    best = min(trials["explicit"], key=lambda r: r["rmse"])
    catalog = train.select("anime_id").distinct()
    items = candidates(
        fit, validation, catalog, limit=ALS_OPTIONS["validation_users"]
    ).cache()
    trials["validation_users"] = items.select("user_id").distinct().count()
    feedback = implicit_feedback(fit)
    for alpha in ALS_OPTIONS["alphas"]:
        model = build_als(best["rank"], best["reg"], alpha).fit(feedback)
        scores = implicit_scores(model, items)
        trial = dict(alpha=alpha, **metrics(items, ranked(scores, "ALS")))
        trials["implicit"].append(trial)
        print("Validation", trial, flush=True)
        del model
    for frame in (items, fit, validation):
        frame.unpersist(blocking=True)
    trials["selected"] = {
        "rank": best["rank"],
        "reg": best["reg"],
        "alpha": max(trials["implicit"], key=lambda r: r["ndcg"])["alpha"],
    }
    return trials
