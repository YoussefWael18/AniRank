export const {
  picks,
  metrics,
  profile,
  benchmark,
  seconds,
  source,
  explanation,
  liked = {},
} = window.snapshot;
export const models = {
  Popularity: ["Popularity", "Most rated titles in the training set."],
  CF: ["Item CF", "Titles liked by fans of your favorites."],
  ALS: ["ALS", "Hidden taste factors learned by implicit ALS."],
  Content: ["Genres", "TF-IDF genre match with your favorite titles."],
};
export const users = Object.keys(picks);
export const format = (n) => n.toLocaleString("en-US");
export const leader = Object.keys(metrics).sort(
  (a, b) => metrics[b].ndcg - metrics[a].ndcg,
)[0];
