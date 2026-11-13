"""Implements the RankHistogramEvaluation class."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm

from motif.eval.abstract_evaluation_metric import AbstractMultisourceEvaluationMetric
from motif.eval.plot_style import PANEL_HEIGHT, SINGLE_COL_WIDTH, apply_paper_style


class RankHistogramEvaluation(AbstractMultisourceEvaluationMetric):
    """Evaluation class that computes rank histograms (Talagrand diagrams) of the
    ensemble predictions of generative models.

    For each masked source, channel and valid pixel, the rank of the observation within the
    M ensemble members is computed (0 to M, ties broken uniformly at random). A calibrated
    ensemble yields a flat histogram; a U-shape indicates under-dispersion, a dome shape
    over-dispersion, and a slope a systematic bias.

    The rank counts are accumulated per (model, sample, source, channel) and saved to disk, so
    that the histograms can be aggregated over samples. Confidence intervals are obtained by
    bootstrapping over samples rather than pixels, as neighbouring pixels are strongly
    correlated. Models with a single realization (deterministic) are skipped.
    """

    def __init__(
        self,
        model_data: dict[str, dict],
        parent_results_dir: str | Path,
        n_bootstrap: int = 1000,
        seed: int = 0,
        **kwargs,
    ):
        """
        Args:
            model_data (dict): Dictionary mapping model_ids to model specifications.
            parent_results_dir (str or Path): Parent directory for all results.
            n_bootstrap (int): Number of bootstrap resamples (over samples) used to compute
                the 95% confidence intervals of the histogram bins. 0 disables them.
            seed (int): Seed for the random tie-breaking and the bootstrap.
            **kwargs: Additional keyword arguments passed to the AbstractMultisourceEvaluationMetric.
        """
        super().__init__(
            id_name="rank_histogram",
            full_name="Rank Histogram Evaluation",
            model_data=model_data,
            parent_results_dir=parent_results_dir,
            **kwargs,
        )
        self.n_bootstrap = n_bootstrap
        self.rng = np.random.default_rng(seed)
        self.per_source_dir = self.metric_results_dir / "per_source"
        self.per_source_dir.mkdir(parents=True, exist_ok=True)

    def evaluate(self, **kwargs) -> None:
        """Main evaluation method that processes the data for all models."""
        results = self._evaluate_models()
        if results.empty:
            print("No model with multiple realizations found; skipping rank histograms.")
            return
        results_file = self.metric_results_dir / "full_results.json"
        results.to_json(results_file, orient="records", lines=True)
        print(f"Full results saved to: {results_file}")

        summary = self._compute_summary(results)
        summary_file = self.metric_results_dir / "summary.json"
        summary.to_json(summary_file, orient="records", lines=True)
        print(f"Summary saved to: {summary_file}")

        self._plot_results(results)

    def _evaluate_models(self) -> pd.DataFrame:
        """Computes the rank counts of every (model, sample, masked source, channel).
        Returns:
            results (pd.DataFrame): DataFrame with the columns 'model_id', 'sample_index',
                'source_name', 'source_index', 'channel', 'n_members', 'n_pixels' and
                'counts' (list of M + 1 rank counts).
        """
        results = []
        skipped_models = set()
        for sample_df, true_obs, preds in tqdm(
            self.samples_iterator(), desc="Computing ranks", total=self.n_samples
        ):
            sample_index = sample_df["sample_index"].iloc[0]
            for model_id, model_true_obs in true_obs.items():
                for src, true_obs_data in model_true_obs.items():
                    # Only evaluate the masked sources (avail == 0).
                    if sample_df.loc[(model_id, src.name, src.index), "avail"] != 0:
                        continue
                    pred_data = preds[model_id][src]
                    for channel in true_obs_data.data_vars:
                        target = true_obs_data[channel].values
                        pred = pred_data[channel].values
                        # Deterministic predictions have no realization dimension.
                        if pred.ndim == target.ndim or pred.shape[0] < 2:
                            skipped_models.add(model_id)
                            continue
                        counts = self._compute_rank_counts(pred, target, self.rng)
                        results.append(
                            {
                                "model_id": model_id,
                                "sample_index": sample_index,
                                "source_name": src.name,
                                "source_index": src.index,
                                "channel": channel,
                                "n_members": pred.shape[0],
                                "n_pixels": int(counts.sum()),
                                "counts": counts.tolist(),
                            }
                        )
        for model_id in skipped_models:
            print(f"Model '{model_id}' has a single realization; skipped for rank histograms.")

        results = pd.DataFrame(results)
        if not results.empty:
            # Histograms can only be aggregated across the same ensemble size.
            n_members = results.groupby("model_id")["n_members"].nunique()
            if (n_members > 1).any():
                raise ValueError(
                    "Found models with varying numbers of realizations across samples: "
                    f"{list(n_members[n_members > 1].index)}."
                )
            results = results[results["n_pixels"] > 0].reset_index(drop=True)
        return results

    @staticmethod
    def _compute_rank_counts(
        pred_data: np.ndarray, target_data: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Computes the histogram of the ranks of the target within the ensemble.

        Args:
            pred_data (ndarray): Predicted data, of shape (M, ...) where M is the number of
                realizations.
            target_data (ndarray): Target data, of shape (...) matching each realization.
            rng (np.random.Generator): Random generator used to break ties.
        Returns:
            counts (ndarray): Array of shape (M + 1,) where counts[k] is the number of valid
                pixels for which exactly k members are below the target.
        """
        n_members = pred_data.shape[0]
        valid = ~np.isnan(target_data) & ~np.isnan(pred_data).any(axis=0)
        pred = pred_data[:, valid]  # (M, N)
        target = target_data[valid]  # (N,)
        n_below = (pred < target).sum(axis=0)
        n_ties = (pred == target).sum(axis=0)
        # Ties are rare for continuous fields but occur with clipped/quantized values;
        # breaking them uniformly at random keeps a calibrated ensemble flat.
        ranks = n_below + rng.integers(0, n_ties + 1)
        return np.bincount(ranks, minlength=n_members + 1)

    def _iter_groups(self, results: pd.DataFrame):
        """Yields (model_id, source, channel, group_df) for every histogram to aggregate,
        where source is either "All sources" or a display source name."""
        for (model_id, channel), group in results.groupby(["model_id", "channel"], sort=False):
            yield model_id, "All sources", channel, group
        display_names = results["source_name"].map(self._display_src_name)
        for (model_id, source, channel), group in results.groupby(
            ["model_id", display_names, "channel"], sort=False
        ):
            yield model_id, source, channel, group

    def _compute_summary(self, results: pd.DataFrame) -> pd.DataFrame:
        """Computes calibration statistics for every histogram:
        - reliability_index: sum_k |f_k - 1 / (M + 1)|, 0 for a flat histogram.
        - outlier_fraction: frequency of the extreme ranks (0 and M), to be compared with
            expected_outlier_fraction = 2 / (M + 1). Larger means under-dispersion.
        - rank_bias: mean of rank / M minus 0.5. Positive means the target tends to lie above
            the ensemble (the model under-estimates), negative means over-estimation.
        """
        rows = []
        for model_id, source, channel, group in self._iter_groups(results):
            counts = np.stack(group["counts"].to_list()).sum(axis=0)
            n_members = len(counts) - 1
            freq = counts / counts.sum()
            rows.append(
                {
                    "model_id": model_id,
                    "source": source,
                    "channel": channel,
                    "n_members": n_members,
                    "n_samples": group["sample_index"].nunique(),
                    "n_pixels": int(counts.sum()),
                    "reliability_index": float(np.abs(freq - 1 / (n_members + 1)).sum()),
                    "outlier_fraction": float(freq[0] + freq[-1]),
                    "expected_outlier_fraction": 2 / (n_members + 1),
                    "rank_bias": float((freq * np.arange(n_members + 1)).sum() / n_members - 0.5),
                    "frequencies": freq.tolist(),
                }
            )
        return pd.DataFrame(rows)

    def _bootstrap_ci(self, sample_counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Computes the 95% bootstrap CI of the normalized histogram, resampling samples.
        Args:
            sample_counts (ndarray): Rank counts of shape (n_samples, M + 1).
        Returns:
            lower, upper (ndarray): Bounds of shape (M + 1,) of the normalized frequencies.
        """
        n = sample_counts.shape[0]
        idx = self.rng.integers(0, n, size=(self.n_bootstrap, n))
        boot_counts = sample_counts[idx].sum(axis=1)  # (B, M + 1)
        boot_freq = boot_counts / boot_counts.sum(axis=1, keepdims=True)
        return np.percentile(boot_freq, 2.5, axis=0), np.percentile(boot_freq, 97.5, axis=0)

    def _plot_histogram(self, ax, group: pd.DataFrame, title: str) -> None:
        """Plots a single rank histogram, normalized so that a flat histogram equals 1."""
        # Sum over sources first so that the bootstrap resamples whole samples.
        sample_counts = np.stack(
            group.groupby("sample_index")["counts"]
            .apply(lambda c: np.stack(c.to_list()).sum(axis=0))
            .to_list()
        )
        counts = sample_counts.sum(axis=0)
        n_bins = len(counts)
        scale = n_bins  # frequency * (M + 1): expected value 1 for a flat histogram
        freq = counts / counts.sum()
        ranks = np.arange(n_bins)
        yerr = None
        if self.n_bootstrap > 0 and sample_counts.shape[0] > 1:
            lower, upper = self._bootstrap_ci(sample_counts)
            yerr = np.stack([freq - lower, upper - freq]) * scale
        ax.bar(ranks, freq * scale, width=0.85, color="C0", yerr=yerr, error_kw={"lw": 0.8})
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_title(title)
        ax.set_xticks(ranks if n_bins <= 12 else ranks[:: max(1, n_bins // 8)])
        ax.set_xlabel("Rank of observation")

    def _plot_grid(self, results: pd.DataFrame, row_key: str, path: Path) -> None:
        """Plots a grid of rank histograms with one row per value of row_key and one
        column per channel, and saves it to path (PNG and PDF)."""
        row_values = list(dict.fromkeys(results[row_key]))
        channels = list(dict.fromkeys(results["channel"]))
        fig, axes = plt.subplots(
            len(row_values),
            len(channels),
            figsize=(SINGLE_COL_WIDTH * len(channels), PANEL_HEIGHT * len(row_values)),
            squeeze=False,
            sharey="row",
        )
        for i, row_value in enumerate(row_values):
            for j, channel in enumerate(channels):
                ax = axes[i, j]
                group = results[(results[row_key] == row_value) & (results["channel"] == channel)]
                if group.empty:
                    ax.set_axis_off()
                    continue
                self._plot_histogram(ax, group, f"{row_value} - {channel}")
                if j == 0:
                    ax.set_ylabel("Normalized frequency")
        sns.despine(fig=fig)
        plt.tight_layout()
        fig.savefig(path.with_suffix(".png"), dpi=300)
        fig.savefig(path.with_suffix(".pdf"))
        plt.close(fig)
        print(f"Plot saved to: {path.with_suffix('.png')}")

    def _plot_results(self, results: pd.DataFrame) -> None:
        """Plots the rank histograms:
        - rank_histograms.png: one row per model, one column per channel, all sources merged.
        - per_source/<model>.png: for each model, one row per source, one column per channel.
        """
        apply_paper_style()
        self._plot_grid(results, "model_id", self.metric_results_dir / "rank_histograms.png")

        results = results.assign(source=results["source_name"].map(self._display_src_name))
        for model_id, model_results in results.groupby("model_id", sort=False):
            file_name = str(model_id).replace("\n", "_").replace(" ", "_")
            self._plot_grid(model_results, "source", self.per_source_dir / f"{file_name}.png")
