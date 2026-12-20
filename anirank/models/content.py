"""Cosine similarity between a title and the mean TF-IDF vector of liked titles."""

from pyspark.ml.feature import IDF, CountVectorizer, Normalizer
from pyspark.ml.functions import vector_to_array
from pyspark.ml.stat import Summarizer
from pyspark.sql import functions as F


def title_vectors(catalog):
    # Split on commas to keep multi-word genres such as "Slice of Life" intact.
    genres = F.transform(
        F.split(F.coalesce("genre", F.lit("")), ","),
        lambda tag: F.lower(F.trim(tag)),
    )
    tokens = F.filter(genres, lambda tag: ~tag.isin("", "unknown"))
    kind = F.concat(F.lit("type:"), F.lower(F.coalesce("type", F.lit("unknown"))))
    docs = catalog.select(
        "anime_id", F.array_union(tokens, F.array(kind)).alias("tokens")
    )
    vectorizer = CountVectorizer(inputCol="tokens", outputCol="tf", binary=True)
    counts = vectorizer.fit(docs).transform(docs)
    idf = IDF(inputCol="tf", outputCol="tfidf").fit(counts)
    return idf.transform(counts).select("anime_id", "tfidf")


def user_vectors(likes, vectors):
    # Normalize after taking the mean, so IDF magnitudes survive pooling.
    return (
        likes.join(F.broadcast(vectors), "anime_id")
        .groupBy("user_id")
        .agg(Summarizer.mean(F.col("tfidf")).alias("profile"))
    )


def content(likes, items, catalog):
    vectors = title_vectors(catalog)
    profiles = user_vectors(likes, vectors)
    unit_users = Normalizer(inputCol="profile", outputCol="unit").transform(profiles)
    unit_items = Normalizer(inputCol="tfidf", outputCol="unit").transform(vectors)

    # Expand only the small catalog. Each candidate dot product touches just
    # the title's nonzero weights instead of scanning the vocabulary.
    sparse = (
        unit_items.select(
            "anime_id", F.posexplode(vector_to_array("unit")).alias("idx", "weight")
        )
        .filter("weight != 0")
        .groupBy("anime_id")
        .agg(F.collect_list(F.struct("idx", "weight")).alias("terms"))
    )
    dense = unit_users.select("user_id", vector_to_array("unit").alias("viewer"))
    cosine = F.aggregate(
        "terms",
        F.lit(0.0),
        lambda total, term: total + term.weight * F.col("viewer")[term.idx],
    )
    return (
        items.join(F.broadcast(sparse), "anime_id", "left")
        .join(F.broadcast(dense), "user_id", "left")
        .select(*items.columns, F.coalesce(cosine, F.lit(0.0)).alias("Content"))
    )
