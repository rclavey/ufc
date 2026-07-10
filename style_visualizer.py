"""
Style Visualizer
================

Quick usage (from repo root):

- Default plots (distributions, win rates, matchup heatmap, stance mix, feature profiles):
    python advanced_stats/ensemble/style_visualizer.py \
        --input advanced_stats/ensemble/cumulative_style.csv \
        --output-dir advanced_stats/ensemble/style_plots

- Show the same plots interactively after saving:
    python advanced_stats/ensemble/style_visualizer.py \
        --input advanced_stats/ensemble/cumulative_style.csv \
        --output-dir advanced_stats/ensemble/style_plots \
        --show

- 2D feature scatter (color-coded by style) with decision regions in background:
    python advanced_stats/ensemble/style_visualizer.py \
        --input advanced_stats/ensemble/cumulative_style.csv \
        --output-dir advanced_stats/ensemble/style_plots \
        --scatter-x significant_strikes_landed_per_sec \
        --scatter-y takedown_attempted_per_sec \
        --decision-boundary

- 3D feature scatter (color-coded by style):
    python advanced_stats/ensemble/style_visualizer.py \
        --input advanced_stats/ensemble/cumulative_style.csv \
        --output-dir advanced_stats/ensemble/style_plots \
        --scatter-x significant_strikes_landed_per_sec \
        --scatter-y takedown_attempted_per_sec \
        --scatter-z submission_attempt_per_sec

Notes:
- Decision regions require scikit-learn; if unavailable, that plot is skipped with a warning.
- Generated images are written to the folder passed via --output-dir.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np
from typing import List, Optional
import pickle
import webbrowser


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize fighter styles")
    parser.add_argument(
        "--input",
        default="cumulative_style.csv",
        help="Path to cumulative style dataset (default: cumulative_style.csv)",
    )
    parser.add_argument(
        "--output-dir",
        default="style_plots",
        help="Directory where plots will be saved (default: style_plots)",
    )
    # Always show interactively by default
    parser.add_argument(
        "--show",
        action="store_true",
        default=True,
        help="Display plots interactively in addition to saving them (default: True)",
    )
    # Feature-space scatter/decision-boundary options with sensible defaults
    parser.add_argument(
        "--scatter-x",
        default="significant_strikes_landed_per_sec",
        help="Feature for X axis (default: significant_strikes_landed_per_sec)",
    )
    parser.add_argument(
        "--scatter-y",
        default="takedown_landed_per_sec",
        help="Feature for Y axis (default: takedown_landed_per_sec)",
    )
    parser.add_argument(
        "--scatter-z",
        default="submission_attempt_per_sec",
        help="Feature for 3D Z axis (default: submission_attempt_per_sec)",
    )
    parser.add_argument(
        "--decision-boundary",
        action="store_true",
        default=True,
        help="Render 2D decision regions in background for X/Y (default: True)",
    )
    parser.add_argument("--scatter-sample", type=int, default=5000, help="Max points to plot for scatter (subsample for speed)")
    parser.add_argument("--max-classes", type=int, default=12, help="Max number of styles to render in decision boundary (most frequent)")
    return parser.parse_args()


def clean_winner(series: pd.Series) -> pd.Series:
    def _convert(value):
        if pd.isna(value):
            return 0
        sval = str(value).strip().lower()
        if sval in {"true", "1", "win", "winner"}:
            return 1
        if sval in {"false", "0", "loss", "loser"}:
            return 0
        try:
            return 1 if float(sval) > 0 else 0
        except ValueError:
            return 0

    return series.apply(_convert).astype(int)


def ensure_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def plot_style_distribution(df: pd.DataFrame, out_dir: Path, keep_open: bool = False) -> Path:
    style_counts = df["style"].value_counts().rename_axis("style").reset_index(name="count")
    plt.figure(figsize=(10, 6))
    sns.barplot(data=style_counts, x="count", y="style", hue="style", palette="viridis", dodge=False, legend=False)
    plt.title("Style Distribution (All Fights)")
    plt.xlabel("Fight count")
    plt.ylabel("Style")
    output = out_dir / "style_distribution.png"
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    if not keep_open:
        plt.close()
    return output


def plot_style_win_rates(df: pd.DataFrame, out_dir: Path, keep_open: bool = False) -> Path:
    style_stats = (
        df.groupby("style")
        .agg(fights=("winner", "size"), win_rate=("winner", "mean"))
        .reset_index()
        .sort_values("win_rate", ascending=False)
        .reset_index(drop=True)
    )
    plt.figure(figsize=(10, 6))
    sns.barplot(data=style_stats, x="win_rate", y="style", hue="style", palette="crest", dodge=False, legend=False)
    plt.title("Average Win Rate by Style")
    plt.xlabel("Win rate")
    plt.ylabel("Style")
    plt.xlim(0, 1)
    for index, row in style_stats.iterrows():
        plt.text(row["win_rate"] + 0.01, index, f"{row['win_rate']*100:.1f}%", va="center")
    output = out_dir / "style_win_rates.png"
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    if not keep_open:
        plt.close()
    return output


def plot_style_matchup_heatmap(df: pd.DataFrame, out_dir: Path, keep_open: bool = False) -> Path:
    matchup_matrix = (
        df.pivot_table(
            index="style",
            columns="opponent_style",
            values="winner",
            aggfunc="mean",
        )
        .fillna(0.0)
    )
    plt.figure(figsize=(12, 8))
    sns.heatmap(matchup_matrix, annot=True, fmt=".2f", cmap="rocket", cbar_kws={"label": "Win rate"})
    plt.title("Win Rate by Style Matchup")
    plt.xlabel("Opponent style")
    plt.ylabel("Fighter style")
    output = out_dir / "style_matchup_heatmap.png"
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    if not keep_open:
        plt.close()
    return output


def plot_style_by_stance(df: pd.DataFrame, out_dir: Path, keep_open: bool = False) -> Path:
    stance_counts = (
        df.groupby(["style", "fighter_stance"])
        .size()
        .reset_index(name="count")
    )
    plt.figure(figsize=(12, 6))
    sns.barplot(data=stance_counts, x="style", y="count", hue="fighter_stance", palette="Spectral")
    plt.title("Stance distribution within each style")
    plt.xlabel("Style")
    plt.ylabel("Fight count")
    plt.legend(title="Stance", bbox_to_anchor=(1.05, 1), loc="upper left")
    output = out_dir / "style_by_stance.png"
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    if not keep_open:
        plt.close()
    return output


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    ensure_output_dir(output_dir)
    sns.set_theme(style="whitegrid")

    df = pd.read_csv(input_path)
    if "style" not in df.columns:
        raise ValueError("Input data must contain a 'style' column")

    df["winner"] = clean_winner(df.get("winner"))

    generated = []
    # Save static plots only (do not open figures)
    generated.append(plot_style_distribution(df, output_dir, keep_open=False))
    generated.append(plot_style_win_rates(df, output_dir, keep_open=False))
    generated.append(plot_style_matchup_heatmap(df, output_dir, keep_open=False))
    generated.append(plot_style_by_stance(df, output_dir, keep_open=False))

    # New: feature-profile visualizations to explain styles
    try:
        generated.extend(run_feature_profile_visuals(df, output_dir, keep_open=False))
    except Exception as exc:
        print(f"[WARN] Skipping feature-profile visuals: {exc}")

    # New: feature-space scatter plots (2D/3D) and optional decision regions
    try:
        generated.extend(run_scatter_visuals(df, output_dir, args))
    except Exception as exc:
        print(f"[WARN] Skipping scatter/decision visuals: {exc}")

    # Do not open matplotlib windows; only the interactive 3D HTML is opened by the browser.

    print("Generated plots:")
    for path in generated:
        print(f" - {path}")


# ----------------------
# Feature profile visuals
# ----------------------

# Candidate interpretable feature columns (rates per second)
FEATURE_CANDIDATES = [
    # Exactly the three classifier features for clarity and triangle radar
    "significant_strikes_landed_per_sec",
    "takedown_landed_per_sec",
    "submission_attempt_per_sec",
]


def available_features(df: pd.DataFrame) -> list[str]:
    feats = [c for c in FEATURE_CANDIDATES if c in df.columns]
    if not feats:
        raise ValueError("No expected feature columns found in input data.")
    return feats


def load_training_columns(columns_pkl: Path = Path("models/columns.pkl")) -> Optional[List[str]]:
    try:
        if columns_pkl.exists():
            with open(columns_pkl, "rb") as f:
                cols = pickle.load(f)
            # Ensure list of strings
            return [c for c in cols if isinstance(c, str)]
    except Exception as e:
        print(f"[WARN] Could not load training columns from {columns_pkl}: {e}")
    return None


def style_centroids(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    # Median is more robust than mean for skewed rates
    centroids = df.groupby("style")[feats].median().reset_index()
    return centroids


def minmax_normalize(df_feat: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df_feat.copy()
    for c in cols:
        col = out[c].astype(float)
        lo, hi = col.min(), col.max()
        if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
            out[c] = (col - lo) / (hi - lo)
        else:
            out[c] = 0.0
    return out


def safe_filename(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in s)


def plot_style_feature_heatmap(centroids_norm: pd.DataFrame, feats: list[str], out_dir: Path, keep_open: bool = False) -> Path:
    mat = centroids_norm.set_index("style")[feats]
    plt.figure(figsize=(max(8, len(feats) * 0.9), max(6, len(mat) * 0.5)))
    sns.heatmap(mat, annot=True, fmt=".2f", cmap="mako", cbar_kws={"label": "Normalized"})
    plt.title("Style feature profile (normalized medians)")
    plt.xlabel("Feature")
    plt.ylabel("Style")
    output = out_dir / "style_feature_heatmap.png"
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    if not keep_open:
        plt.close()
    return output


def plot_radar_per_style(centroids_norm: pd.DataFrame, feats: list[str], out_dir: Path, keep_open: bool = False) -> list[Path]:
    outputs: list[Path] = []
    # Radar needs angles around the circle
    labels = feats
    N = len(labels)
    if N < 3:
        return outputs
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # close loop

    for _, row in centroids_norm.iterrows():
        style = row["style"]
        values = row[labels].astype(float).tolist()
        values += values[:1]

        fig = plt.figure(figsize=(7, 7))
        ax = plt.subplot(111, polar=True)
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_thetagrids(np.degrees(angles[:-1]), labels)
        ax.plot(angles, values, linewidth=2)
        ax.fill(angles, values, alpha=0.25)
        ax.set_title(f"Style profile — {style}")
        ax.set_ylim(0, 1)
        out = out_dir / f"radar_style_{safe_filename(str(style))}.png"
        plt.tight_layout()
        plt.savefig(out, dpi=150)
        if not keep_open:
            plt.close(fig)
        outputs.append(out)
    return outputs


def plot_top_features_per_style(centroids: pd.DataFrame, feats: list[str], out_dir: Path, k: int = 5, keep_open: bool = False) -> list[Path]:
    outputs: list[Path] = []
    global_median = centroids[feats].median()
    for _, row in centroids.iterrows():
        style = row["style"]
        diffs = (row[feats] - global_median).sort_values(ascending=False)
        topk = diffs.head(k)
        plt.figure(figsize=(8, max(4, 0.5 * k)))
        sns.barplot(x=topk.values, y=topk.index, orient="h", palette="flare")
        plt.title(f"Top differentiating features — {style}")
        plt.xlabel("Above global median (raw scale)")
        plt.ylabel("Feature")
        out = out_dir / f"top_features_{safe_filename(str(style))}.png"
        plt.tight_layout()
        plt.savefig(out, dpi=150)
        if not keep_open:
            plt.close()
        outputs.append(out)
    return outputs


def run_feature_profile_visuals(df: pd.DataFrame, out_dir: Path, keep_open: bool = False) -> list[Path]:
    feats = available_features(df)
    # Drop rows with all-NaN features
    work = df[["style"] + feats].copy()
    work = work.dropna(how="all", subset=feats)
    if work.empty:
        raise ValueError("No rows with any of the expected feature columns present.")

    cents = style_centroids(work, feats)
    cents_norm = minmax_normalize(cents, feats)

    outputs: list[Path] = []
    outputs.append(plot_style_feature_heatmap(cents_norm, feats, out_dir, keep_open=keep_open))
    outputs.extend(plot_radar_per_style(cents_norm, feats, out_dir, keep_open=keep_open))
    outputs.extend(plot_top_features_per_style(cents, feats, out_dir, k=5, keep_open=keep_open))
    return outputs


# ----------------------
# Scatter + decision regions
# ----------------------
def choose_scatter_features(df: pd.DataFrame, x_opt: Optional[str], y_opt: Optional[str], z_opt: Optional[str]) -> List[str]:
    feats = available_features(df)
    pick = []
    for name in (x_opt, y_opt, z_opt):
        if name and name in feats:
            pick.append(name)
    # Autoselect remaining features; prefer 3D if possible
    needed = 3
    if len(pick) < needed:
        for f in feats:
            if f not in pick:
                pick.append(f)
                if len(pick) == needed:
                    break
    if len(pick) < 2:
        raise ValueError("Not enough features available to plot scatter")
    return pick


def top_separating_features(df: pd.DataFrame, candidate_cols: List[str], k: int = 3) -> List[str]:
    # Calculate per-style medians and take variance across styles per feature
    med = df.groupby("style")[candidate_cols].median().dropna(axis=1, how="all")
    if med.shape[1] == 0:
        return []
    sep = med.var(axis=0).sort_values(ascending=False)
    return sep.head(k).index.tolist()


def prepare_scatter_df(df: pd.DataFrame, cols: List[str], sample: int) -> pd.DataFrame:
    work = df[["style"] + cols].copy()
    work = work.dropna()
    if sample and len(work) > sample:
        work = work.sample(n=sample, random_state=42)
    return work


def style_palette(styles: List[str]) -> List:
    uniq = list(dict.fromkeys(styles))
    palette = sns.color_palette("tab20", n_colors=max(6, len(uniq)))
    return {s: palette[i % len(palette)] for i, s in enumerate(uniq)}


def plot_2d_scatter(df2d: pd.DataFrame, x: str, y: str, out_dir: Path, keep_open: bool = False) -> Path:
    plt.figure(figsize=(8, 6))
    pal = style_palette(df2d["style"].tolist())
    sns.scatterplot(data=df2d, x=x, y=y, hue="style", palette=pal, alpha=0.6, edgecolor=None)
    plt.title(f"Style scatter: {x} vs {y}")
    plt.xlabel(x)
    plt.ylabel(y)
    plt.legend(title="Style", bbox_to_anchor=(1.05, 1), loc="upper left")
    out = out_dir / f"scatter_{safe_filename(x)}_vs_{safe_filename(y)}.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    if not keep_open:
        plt.close()
    return out


def plot_2d_decision_regions(df2d: pd.DataFrame, x: str, y: str, out_dir: Path, max_classes: int = 12, keep_open: bool = False) -> Optional[Path]:
    try:
        from sklearn.preprocessing import LabelEncoder, StandardScaler
        from sklearn.neighbors import KNeighborsClassifier
    except Exception as e:
        print(f"[WARN] scikit-learn not available, skipping decision regions: {e}")
        return None

    # Limit to top-N most frequent styles for clearer regions
    top_styles = df2d["style"].value_counts().head(max_classes).index
    sub = df2d[df2d["style"].isin(top_styles)].copy()
    if sub.empty:
        return None

    X = sub[[x, y]].values.astype(float)
    le = LabelEncoder()
    y_lab = le.fit_transform(sub["style"].values)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    clf = KNeighborsClassifier(n_neighbors=15)
    clf.fit(Xs, y_lab)

    # Grid for decision regions
    x_min, x_max = df2d[x].min(), df2d[x].max()
    y_min, y_max = df2d[y].min(), df2d[y].max()
    dx = (x_max - x_min) * 0.05 or 1e-6
    dy = (y_max - y_min) * 0.05 or 1e-6
    xx, yy = np.meshgrid(
        np.linspace(x_min - dx, x_max + dx, 300),
        np.linspace(y_min - dy, y_max + dy, 300),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = clf.predict(scaler.transform(grid))
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    pal = style_palette(sub["style"].tolist())
    # Build a colormap for classes
    colors = [pal[s] for s in le.classes_]
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(colors)
    plt.contourf(xx, yy, Z, alpha=0.25, cmap=cmap)
    sns.scatterplot(data=df2d, x=x, y=y, hue="style", palette=pal, alpha=0.7, edgecolor=None)
    plt.title(f"Decision regions (KNN): {x} vs {y}")
    plt.xlabel(x)
    plt.ylabel(y)
    plt.legend(title="Style", bbox_to_anchor=(1.05, 1), loc="upper left")
    out = out_dir / f"decision_regions_{safe_filename(x)}_vs_{safe_filename(y)}.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    if not keep_open:
        plt.close()
    return out


def plot_3d_scatter(df3d: pd.DataFrame, x: str, y: str, z: str, out_dir: Path, keep_open: bool = False) -> Path:
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    pal = style_palette(df3d["style"].tolist())
    for style, grp in df3d.groupby("style"):
        c = pal[style]
        ax.scatter(grp[x].values, grp[y].values, grp[z].values, label=style, c=[c], alpha=0.7, s=18)
    ax.set_title(f"3D style scatter: {x}, {y}, {z}")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_zlabel(z)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    out = out_dir / f"scatter3d_{safe_filename(x)}_{safe_filename(y)}_{safe_filename(z)}.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    if not keep_open:
        plt.close(fig)
    return out


def run_scatter_visuals(df: pd.DataFrame, out_dir: Path, args: argparse.Namespace) -> list[Path]:
    outputs: list[Path] = []
    # Prefer training columns used by the style classifier, if available
    train_cols = load_training_columns()
    if train_cols:
        numeric_cols = [c for c in train_cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        # Pick top 3 separating features across styles
        auto_cols = top_separating_features(df, numeric_cols, k=3)
    else:
        auto_cols = []

    # User/default override but ensure they exist
    if args.scatter_x and args.scatter_y and args.scatter_z:
        requested = [args.scatter_x, args.scatter_y, args.scatter_z]
        cols = [c for c in requested if c in df.columns]
        if len(cols) < 2:
            cols = auto_cols or choose_scatter_features(df, None, None, None)
    else:
        cols = auto_cols or choose_scatter_features(df, args.scatter_x, args.scatter_y, args.scatter_z)

    work = prepare_scatter_df(df, cols, sample=args.scatter_sample)

    # Build a visualization-friendly space: convert to per-minute and standardize (z-score)
    def build_viz_data(work_df: pd.DataFrame, base_cols: List[str]):
        w = work_df.copy()
        # Convert per-second rates to per-minute for better spread
        for c in base_cols:
            w[c] = w[c] * 60.0
        viz_cols = [f"{c}_zpm" for c in base_cols]
        try:
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            X = scaler.fit_transform(w[base_cols].values.astype(float))
            for i, vc in enumerate(viz_cols):
                w[vc] = X[:, i]
        except Exception:
            # Fallback: min-max scaling if sklearn is not available
            for c, vc in zip(base_cols, viz_cols):
                col = w[c].astype(float)
                lo, hi = col.min(), col.max()
                w[vc] = (col - lo) / (hi - lo) if hi > lo else 0.0
        # Keep only style + viz columns
        keep = ["style"] + viz_cols
        w = w[keep]
        axis_titles = [f"{c.replace('_', ' ')} (per min, z)" for c in base_cols]
        return w, viz_cols, axis_titles

    work_viz, viz_cols, axis_titles = build_viz_data(work, cols)

    x, y = viz_cols[0], viz_cols[1]
    outputs.append(plot_2d_scatter(work_viz, x, y, out_dir, keep_open=False))
    if args.decision_boundary:
        dec = plot_2d_decision_regions(work_viz, x, y, out_dir, max_classes=args.max_classes, keep_open=False)
        if dec:
            outputs.append(dec)

    if len(viz_cols) >= 3:
        outputs.append(plot_3d_scatter(work_viz, viz_cols[0], viz_cols[1], viz_cols[2], out_dir, keep_open=False))
        # Also generate an interactive 3D HTML using plotly (if available) and open it
        try:
            import plotly.express as px
            fig = px.scatter_3d(
                work_viz, x=viz_cols[0], y=viz_cols[1], z=viz_cols[2], color="style",
                opacity=0.8, title=f"Interactive 3D style scatter (standardized per-minute): {axis_titles[0]}, {axis_titles[1]}, {axis_titles[2]}",
                height=800
            )
            # Improve readability: set axis titles and ranges to percentiles
            def pr(ct):
                v = work_viz[ct].astype(float)
                return float(v.quantile(0.02)), float(v.quantile(0.98))
            xlo, xhi = pr(viz_cols[0])
            ylo, yhi = pr(viz_cols[1])
            zlo, zhi = pr(viz_cols[2])
            fig.update_layout(
                scene=dict(
                    xaxis_title=axis_titles[0], yaxis_title=axis_titles[1], zaxis_title=axis_titles[2],
                    xaxis=dict(range=[xlo, xhi]), yaxis=dict(range=[ylo, yhi]), zaxis=dict(range=[zlo, zhi]),
                    bgcolor="rgba(240,240,255,0.6)"
                )
            )
            html_path = (out_dir / f"interactive_scatter3d_{safe_filename(cols[0])}_{safe_filename(cols[1])}_{safe_filename(cols[2])}.html").resolve()
            fig.write_html(str(html_path), auto_open=False, include_plotlyjs="cdn")
            outputs.append(html_path)
            # Open in browser for true interactivity
            try:
                webbrowser.open(str(html_path), new=2)
            except Exception:
                pass
        except Exception as e:
            print(f"[WARN] plotly not available for interactive 3D: {e}")
    return outputs


# Call main only after all functions are defined
if __name__ == "__main__":
    main()
