"""Create one shared train/test split, evaluation pool and bounded like history."""

from pyspark.sql import Window
from pyspark.sql import functions as F

from .settings import EXPERIMENT, PAIR, SPARK


def split(ratings):
    held = (
        F.pmod(
            F.xxhash64(*PAIR, F.lit(EXPERIMENT["seed"])),
            F.lit(EXPERIMENT["test_modulus"]),
        )
        == 0
    )
    return ratings.filter(~held), ratings.filter(held)


def sample_order(col):
    return [F.xxhash64(col, F.lit(EXPERIMENT["seed"])), F.col(col)]


def eligible_users(train, test, limit):
    liked = F.col("rating") >= EXPERIMENT["like_threshold"]
    return (
        train.filter(liked)
        .select("user_id")
        .distinct()
        .join(test.filter(liked).select("user_id").distinct(), "user_id")
        .orderBy(*sample_order("user_id"))
        .limit(limit)
    )


def rated_catalog(train, test, catalog):
    rated = train.select("anime_id").union(test.select("anime_id")).distinct()
    return catalog.join(rated, "anime_id", "left_semi")


def candidates(train, test, catalog, *, limit=None):
    """Rank every rated title except the viewer's own training history."""
    users = eligible_users(train, test, limit or EXPERIMENT["max_users"])
    titles = rated_catalog(train, test, catalog).select("anime_id").distinct()
    # Filter both sides before broadcasting. The viewer × title matrix stays distributed.
    seen = train.select(*PAIR).join(F.broadcast(users), "user_id")
    judged = test.join(F.broadcast(users), "user_id")
    return (
        users.repartition(SPARK["partitions"], "user_id")
        .crossJoin(F.broadcast(titles))
        .join(F.broadcast(seen), PAIR, "left_anti")
        .join(F.broadcast(judged), PAIR, "left")
    )


def history(train):
    w = Window.partitionBy("user_id").orderBy(*sample_order("anime_id"))
    return (
        train.filter(F.col("rating") >= EXPERIMENT["like_threshold"])
        .withColumn("n", F.row_number().over(w))
        .filter(F.col("n") <= EXPERIMENT["history_limit"])
        .select(*PAIR)
    )


def pair_counts(train):
    """Count directed co-like pairs before aggregation without materializing them."""
    counts = (
        train.filter(F.col("rating") >= EXPERIMENT["like_threshold"])
        .groupBy("user_id")
        .count()
    )
    totals = []
    for limit in (12, EXPERIMENT["history_limit"]):
        n = F.least(F.col("count"), F.lit(limit))
        totals.append(F.sum(n * (n - 1)).alias(str(limit)))
    return counts.agg(*totals).first().asDict()
