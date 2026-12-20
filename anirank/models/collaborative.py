"""Shared co-like cosine weights for recommendation and rating prediction."""

from pyspark.sql import functions as F

from ..settings import PAIR


def similarities(likes):
    support = likes.groupBy("anime_id").count()
    src = likes.withColumnRenamed("anime_id", "seed")
    # Count each unordered pair once, then expose both directions for scoring.
    pairs = (
        src.join(likes, "user_id")
        .filter("seed < anime_id")
        .groupBy("seed", "anime_id")
        .agg(F.count("*").alias("common"))
    )
    weights = (
        pairs.join(F.broadcast(support), "anime_id")
        .join(F.broadcast(support.toDF("seed", "freq")), "seed")
        .select(
            "seed",
            "anime_id",
            (F.col("common") / F.sqrt(F.col("freq") * F.col("count"))).alias("sim"),
        )
    )
    # Explode in place to avoid recomputing the expensive pair join.
    return weights.select(
        F.explode(
            F.array(
                F.struct("seed", "anime_id"),
                F.struct(
                    F.col("anime_id").alias("seed"), F.col("seed").alias("anime_id")
                ),
            )
        ).alias("edge"),
        "sim",
    ).select("edge.*", "sim")


def collaborative(weights, profiles, items):
    seeds = profiles.select("user_id", F.col("anime_id").alias("seed"))
    scores = (
        weights.join(F.broadcast(seeds), "seed")
        .groupBy(*PAIR)
        .agg(F.sum("sim").alias("CF"))
    )
    return items.join(scores, PAIR, "left").fillna(0.0, ["CF"])


def cf_predictions(weights, train, judged):
    """Estimate ratings only on judged pairs. Test labels never enter the average."""
    users = judged.select("user_id").distinct()
    known = train.join(F.broadcast(users), "user_id").select(
        "user_id", F.col("anime_id").alias("seed"), F.col("rating").alias("known")
    )
    means = known.groupBy("user_id").agg(F.avg("known").alias("user_mean"))
    predictions = (
        known.join(F.broadcast(judged.select(*PAIR)), "user_id")
        .join(weights, ["seed", "anime_id"])
        .groupBy(*PAIR)
        .agg((F.sum(F.col("sim") * F.col("known")) / F.sum("sim")).alias("estimate"))
    )
    return (
        judged.join(predictions, PAIR, "left")
        .join(means, "user_id")
        .select(*PAIR, "rating", F.coalesce("estimate", "user_mean").alias("CF_rating"))
    )
