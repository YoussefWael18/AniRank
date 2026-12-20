import React from "react";
import {
  users,
  metrics,
  models,
  leader,
  benchmark,
  format,
  seconds,
  explanation,
  profile,
} from "./snapshot";

export default function ModelLab() {
  return (
    <section>
      <h2>Model comparison</h2>
      <p>
        Top 10 · {format(profile.evaluated_users)} fans ×{" "}
        {format(profile.candidate_titles)} titles · ratings of 8 and up count
        as likes
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              {[
                "Model",
                "Precision@10",
                "Recall@10",
                "NDCG@10",
                "RMSE",
                "MAE",
              ].map((t) => (
                <th key={t}>{t}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {Object.keys(models).map((m) => (
              <tr key={m} className={m === leader ? "best" : ""}>
                <th>{m}</th>
                {["precision", "recall", "ndcg", "rmse", "mae"].map((k) => (
                  <td key={k}>{metrics[m][k]?.toFixed(4) ?? "—"}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        <b>Result.</b> {explanation} Each fan is ranked over
        every rated title, minus their training history. CF and explicit ALS
        predict numeric ratings.
      </p>
      <h2>Processing time</h2>
      <p>
        Mean rating per title and an ALS fit on growing samples · full run{" "}
        {Math.round(seconds / 60)} min
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              {["Rows", "Aggregation", "ALS fit"].map((t) => (
                <th key={t}>{t}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {benchmark.map((b) => (
              <tr key={b.rows}>
                <th>{format(b.rows)}</th>
                <td>{b.aggregation} s</td>
                <td>{b.als} s</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
