"""Generate all unified IEEEtran Times-serif vector PDF figures for the FLIDS manuscript.

Regenerates:
  - manuscript/figs/protocol_pipeline.pdf      (Fig. 1)
  - manuscript/figs/tuned_operating.pdf        (Fig. 2)
  - manuscript/figs/threshold_transfer.pdf     (Fig. 3)
  - manuscript/figs/unsupervised_calibration.pdf (Fig. 5)
  - manuscript/figs/day2_extensions.pdf        (Fig. 6)
  - manuscript/figs/day3_temporal_ablation.pdf (Fig. 7)

Usage from repository root:
    python analysis/manuscript/plot_extensions.py
"""
import csv
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "analysis" / "manuscript" / "tables"
REF = ROOT / "reference"
FIGS = ROOT / "manuscript" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

# Match IEEEtran Times Roman typography
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#1b6ca8"
C_ORANGE = "#c85a17"
C_GREEN = "#2e7d32"
C_RED = "#b71c1c"
C_SLATE = "#455a64"
C_GREY = "#78909c"


def make_pipeline_figure():
    """Fig. 1: Ultra-compact, tight-fit pipeline diagram matching Times typography."""
    fig, ax = plt.subplots(figsize=(7.0, 1.12))
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 1.50)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor=fc, edgecolor=ec, linewidth=0.9
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.11, title, ha="center", va="top",
                fontsize=7.9, fontweight="bold", color="#1a252f")
        ax.text(x + w / 2, y + (h - 0.28) / 2 + 0.02, body, ha="center", va="center",
                fontsize=7.0, color="#263238", linespacing=1.18)

    def arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#37474f", lw=1.0, mutation_scale=9.0)
        )

    box(0.06, 0.24, 2.02, 1.02,
        "1. Source Split",
        "3 source datasets\nFit 70% · Stop 10%\nCal 10% · Test 10%",
        fc="#eef5fb", ec=C_BLUE)

    box(2.50, 0.24, 2.04, 1.02,
        "2. Model Selection",
        "19 learners · 4 trials\nInner LOSO pAUC@5%\nNo target labels",
        fc="#f3effa", ec="#5e4b8b")

    box(4.98, 0.84, 2.38, 0.58,
        "3a. Source Thresholds",
        "Empirical · Conformal · FedRAT",
        fc="#fef4e8", ec=C_ORANGE)

    box(4.98, 0.08, 2.38, 0.58,
        "3b. Unlabeled Target",
        "UT-Quantile · UT-RAT · AdaBN",
        fc="#ebf7ee", ec=C_GREEN)

    box(7.80, 0.24, 2.12, 1.02,
        "4. Target Evaluation",
        "Held-out dataset or\nfuture time block\nFPR · Cov. · Tail Rec.",
        fc="#fdeeee", ec=C_RED)

    arrow(2.12, 0.75, 2.46, 0.75)
    arrow(4.58, 0.96, 4.94, 1.13)
    arrow(4.58, 0.54, 4.94, 0.37)
    arrow(7.40, 1.13, 7.76, 0.96)
    arrow(7.40, 0.37, 7.76, 0.54)

    fig.tight_layout(pad=0.04)
    fig.savefig(FIGS / "protocol_pipeline.pdf", bbox_inches="tight")
    plt.close(fig)


def make_tuned_operating_figure():
    """Fig. 2: Redesigned, centered operating-point scatter with clean direct labels."""
    d = pd.read_csv(TABLES / "native_domains.csv").groupby("method").mean(numeric_only=True)
    styles = {
        "Federated": ("o", C_BLUE),
        "Centralized": ("s", C_ORANGE),
        "Local": ("D", C_GREEN),
    }
    short_names = {
        "CORAL": "CORAL",
        "DANN_Source": "DANN",
        "FedAdam": "FedAdam",
        "FedAvg": "FedAvg",
        "FedBN_SourceEnsemble": "FedBN",
        "FedNova": "FedNova",
        "FedProx": "FedProx",
        "FedYogi": "FedYogi",
        "GroupDRO": "GroupDRO",
        "LightGBM": "LightGBM",
        "LocalMLP": "LocalMLP",
        "LogisticRegression": "LogReg",
        "PooledMLP": "PooledMLP",
        "RandomForest": "RandomForest",
        "SCAFFOLD": "SCAFFOLD",
    }
    # Hand-tuned (dx, dy, ha) offsets in points for zero overlap
    offsets = {
        "RandomForest": (-6, -11, "right"),
        "LogisticRegression": (6, 4, "left"),
        "DANN_Source": (6, 5, "left"),
        "FedAvg": (-6, 5, "right"),
        "LightGBM": (6, -4, "left"),
        "FedBN_SourceEnsemble": (6, 4, "left"),
        "FedProx": (-6, 4, "right"),
        "CORAL": (6, 3, "left"),
        "FedAdam": (-6, 3, "right"),
        "FedYogi": (6, -9, "left"),
        "PooledMLP": (6, -2, "left"),
        "GroupDRO": (-6, -9, "right"),
        "SCAFFOLD": (6, -2, "left"),
        "FedNova": (-6, -10, "right"),
        "LocalMLP": (6, -9, "left"),
    }

    fig, ax = plt.subplots(figsize=(6.4, 2.85))
    ax.axvspan(0, 1.0, color="#e8f5e9", alpha=0.85, zorder=0)
    ax.axvline(1.0, color=C_GREEN, ls="--", lw=1.0, zorder=1)
    ax.text(1.35, 59.5, "1% nominal\nbudget", fontsize=7.3, color=C_GREEN, va="top", linespacing=1.15)

    for method, row in d.iterrows():
        group = (
            "Federated" if (method.startswith("Fed") or method == "SCAFFOLD")
            else "Local" if method == "LocalMLP"
            else "Centralized"
        )
        mk, col = styles[group]
        x = 100.0 * row.target_fpr_mean
        y = 100.0 * row.recall_mean
        ax.scatter(x, y, marker=mk, color=col, edgecolor="white", linewidth=0.5, s=38, zorder=3)
        dx, dy, ha = offsets[method]
        ax.annotate(
            short_names[method],
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            color="#1a252f",
            ha=ha,
            va="center",
            arrowprops=dict(arrowstyle="-", color="#b0bec5", lw=0.55) if abs(dx) >= 6 or abs(dy) >= 8 else None,
            zorder=4,
        )

    for name, (mk, col) in styles.items():
        ax.scatter([], [], marker=mk, color=col, edgecolor="white", linewidth=0.5, s=36, label=name)

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), frameon=False, ncol=3, handletextpad=0.35, columnspacing=1.2)
    ax.set_xlabel("Target false-positive rate (%)")
    ax.set_ylabel("Attack recall (%)")
    ax.set_xlim(0, 31.5)
    ax.set_ylim(20, 64)
    ax.grid(True, linestyle=":", alpha=0.32, zorder=0)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGS / "tuned_operating.pdf", bbox_inches="tight")
    plt.close(fig)


def make_threshold_transfer_figure():
    """Fig. 3: Redesigned, centered FedAvg threshold-transfer scatter with range bars."""
    with (REF / "transfer_runs.csv").open() as stream:
        runs = [r for r in csv.DictReader(stream) if r["method"] == "FedAvg"]
    domains = sorted({r["target"] for r in runs})
    labels = ["BoT-IoT", "CSE-CIC-2018", "ToN-IoT", "UNSW-NB15"]

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.35), sharey=True)
    panel_tags = ["(a)", "(b)"]
    metrics = [("target_fpr", "Target false-positive rate (%)"), ("target_recall", "Attack recall (%)")]

    for ax, tag, (metric, xlabel) in zip(axes, panel_tags, metrics):
        if metric == "target_fpr":
            ax.axvspan(0, 1.0, color="#e8f5e9", alpha=0.8, zorder=0)
            ax.axvline(1.0, ls="--", lw=1.0, color=C_RED, zorder=1)
        for y, dom in enumerate(domains):
            rates = sorted([100.0 * float(r[metric]) for r in runs if r["target"] == dom])
            ax.plot([min(rates), max(rates)], [y, y], color="#b0bec5", lw=1.8, zorder=2)
            jitter = np.linspace(-0.14, 0.14, len(rates))
            ax.scatter(rates, y + jitter, s=26, color=C_BLUE, edgecolor="white", linewidth=0.5, zorder=3,
                       label="Seed run" if (y == 0 and metric == "target_fpr") else None)
            ax.scatter([np.mean(rates)], [y], marker="D", s=44, facecolor="#fff8e1",
                       edgecolor="#1a252f", linewidth=0.95, zorder=4,
                       label="5-seed mean" if (y == 0 and metric == "target_fpr") else None)
        ax.set_xlabel(xlabel)
        ax.set_title(tag, fontsize=9.0, pad=4)
        ax.set_xlim(left=-1.2)
        ax.grid(axis="x", linestyle=":", alpha=0.35, zorder=0)

    axes[0].set_yticks(range(4))
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    axes[0].set_xlim(-1.2, 33)
    axes[1].set_xlim(-2, 85)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.54, 1.04),
               ncol=2, frameon=False, columnspacing=1.4)
    fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=1.2)
    fig.savefig(FIGS / "threshold_transfer.pdf", bbox_inches="tight")
    plt.close(fig)


def make_unsupervised_calibration_figure():
    """Fig. 5: Clean (a), (b), (c) panels with zero text collisions."""
    df = pd.read_csv(TABLES / "unsupervised_calibration_summary.csv")
    df["pi_pct"] = df["pi"] * 100.0

    policies = [
        ("source_emp", "Source Emp.", C_RED, "o", "--"),
        ("fedrat", "FedRAT", C_ORANGE, "s", "-."),
        ("ut_quantile", "UT-Quantile", C_BLUE, "^", "-"),
        ("ut_rat", "UT-RAT", C_GREEN, "D", "-"),
        ("labeled_target_2000", "Labeled-2000", C_SLATE, "x", ":"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.35), sharex=True)

    ax = axes[0]
    for key, label, col, mk, ls in policies:
        sub = df[df["policy"] == key].sort_values("pi_pct")
        ax.plot(sub["pi_pct"], sub["fpr"] * 100.0, color=col, marker=mk, linestyle=ls,
                markersize=3.8, linewidth=1.3, label=label)
    ax.axhline(1.0, color="#263238", linestyle=":", linewidth=0.9)
    ax.set_yscale("log")
    ax.set_ylim(0.3, 30)
    ax.set_ylabel("Target FPR (%)")
    ax.set_xlabel("Prevalence $\\pi$ (%)")
    ax.set_title("(a)", pad=4)
    ax.grid(True, which="major", linestyle=":", alpha=0.35)

    ax = axes[1]
    for key, label, col, mk, ls in policies:
        sub = df[df["policy"] == key].sort_values("pi_pct")
        ax.plot(sub["pi_pct"], sub["coverage"] * 100.0, color=col, marker=mk, linestyle=ls,
                markersize=3.8, linewidth=1.3)
    ax.axhline(95.0, color=C_GREEN, linestyle=":", linewidth=0.8, alpha=0.7)
    ax.set_ylim(0, 106)
    ax.set_ylabel("Coverage $\\leq 1\\%$ (%)")
    ax.set_xlabel("Prevalence $\\pi$ (%)")
    ax.set_title("(b)", pad=4)
    ax.grid(True, linestyle=":", alpha=0.35)

    ax = axes[2]
    for key, label, col, mk, ls in policies[1:]:
        sub = df[df["policy"] == key].sort_values("pi_pct")
        ax.plot(sub["pi_pct"], sub["recall"] * 100.0, color=col, marker=mk, linestyle=ls,
                markersize=3.8, linewidth=1.3)
    ax.axvline(1.0, color=C_GREY, linestyle="--", linewidth=0.85)
    ax.text(1.18, 12.6, "$\\pi=\\alpha$", fontsize=7.5, color=C_SLATE)
    ax.set_ylim(0, 17.0)
    ax.set_ylabel("Attack recall (%)")
    ax.set_xlabel("Prevalence $\\pi$ (%)")
    ax.set_title("(c)", pad=4)
    ax.grid(True, linestyle=":", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.51, 1.06),
               ncol=5, frameon=False, columnspacing=1.0, handlelength=2.0, handletextpad=0.4)
    fig.tight_layout(rect=[0, 0, 1, 0.93], w_pad=1.0)
    fig.savefig(FIGS / "unsupervised_calibration.pdf", bbox_inches="tight")
    plt.close(fig)


def make_day2_extensions_figure():
    """Fig. 6: Clean (a), (b) panels with short readable labels and zero overlap."""
    df_tta = pd.read_csv(TABLES / "day2_fedbn_tta_paired.csv")
    df_feat = pd.read_csv(TABLES / "bot_top1pct_feature_attribution.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.45), gridspec_kw={"width_ratios": [1.05, 1.0]})

    ax = axes[0]
    g = df_tta.groupby("held")[["pre_oracle_recall", "post_oracle_recall"]].mean() * 100.0
    order = ["NF-BoT-IoT", "NF-CSE-CIC-IDS2018", "NF-ToN-IoT", "NF-UNSW-NB15"]
    short = ["BoT-IoT", "CSE-CIC-18", "ToN-IoT", "UNSW-NB15"]
    g = g.reindex(order)
    x = np.arange(len(order))
    w = 0.36
    b1 = ax.bar(x - w / 2, g["pre_oracle_recall"], width=w, label="Source BN", color=C_GREY, edgecolor="#263238", lw=0.55)
    b2 = ax.bar(x + w / 2, g["post_oracle_recall"], width=w, label="Unlabeled AdaBN", color=C_BLUE, edgecolor="#1a252f", lw=0.55)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.45, f"{h:.1f}", ha="center", va="bottom", fontsize=7.1)
    ax.set_xticks(x)
    ax.set_xticklabels(short)
    ax.set_ylim(0, 22.5)
    ax.set_ylabel("1%-FPR recall (%)")
    ax.set_title("(a)", pad=4)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(True, axis="y", linestyle=":", alpha=0.35)

    ax = axes[1]
    top8 = df_feat.head(8).iloc[::-1]
    rename_map = {
        "SHORTEST_FLOW_PKT": "Shortest pkt",
        "NUM_PKTS_1024_TO_1514_BYTES": "Pkts 1024–1514 B",
        "NUM_PKTS_512_TO_1024_BYTES": "Pkts 512–1024 B",
        "IN_BYTES": "In bytes",
        "LONGEST_FLOW_PKT": "Longest pkt",
        "MAX_IP_PKT_LEN": "Max IP pkt len",
        "NUM_PKTS_UP_TO_128_BYTES": "Pkts ≤ 128 B",
        "IN_PKTS": "In pkts",
    }
    short_names = [rename_map.get(f, f) for f in top8["feature"]]
    y_pos = np.arange(len(top8))
    bars = ax.barh(y_pos, top8["ks_top_vs_rest"], color=C_RED, alpha=0.86, edgecolor="#5d1010", lw=0.55, height=0.62)
    for bar, val in zip(bars, top8["ks_top_vs_rest"]):
        ax.text(val - 0.008, bar.get_y() + bar.get_height() / 2, f"{val:.3f}",
                ha="right", va="center", fontsize=7.0, color="white", fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_names, fontsize=7.6)
    ax.set_xlim(0.82, 1.008)
    ax.set_xlabel("KS statistic")
    ax.set_title("(b)", pad=4)
    ax.grid(True, axis="x", linestyle=":", alpha=0.35)

    fig.tight_layout(pad=0.5, w_pad=1.2)
    fig.savefig(FIGS / "day2_extensions.pdf", bbox_inches="tight")
    plt.close(fig)


def make_day3_temporal_ablation_figure():
    """Fig. 7: Clean (a), (b) panels with spacious layout and zero text collision."""
    df_ab = pd.read_csv(TABLES / "day3_ablation_means.csv")
    df_tm = pd.read_csv(TABLES / "day3_temporal_means.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.50))

    ax = axes[0]
    methods = ["LogisticRegression", "FedLogReg", "FedNova", "FedAvg", "LightGBM"]
    labels = ["LogReg", "FedLogReg", "FedNova", "FedAvg", "LGBM"]
    base_41 = [18.2, 15.4, 14.8, 9.0, 1.6]
    no_p = [float(df_ab.query('variant=="no_ports" and method==@m')["target_quantile_recall"].iloc[0]) * 100.0 for m in methods]
    no_pt = [float(df_ab.query('variant=="no_ports_ttl" and method==@m')["target_quantile_recall"].iloc[0]) * 100.0 for m in methods]

    x = np.arange(len(methods))
    w = 0.26
    ax.bar(x - w, base_41, width=w, label="41 feat.", color=C_BLUE, edgecolor="#1a252f", lw=0.5)
    ax.bar(x, no_p, width=w, label="39 (no ports)", color=C_ORANGE, edgecolor="#6e320a", lw=0.5)
    ax.bar(x + w, no_pt, width=w, label="37 (no p+TTL)", color=C_RED, edgecolor="#5d1010", lw=0.5)
    for i, v0 in enumerate(base_41):
        ax.text(i - w, v0 + 0.45, f"{v0:.1f}", ha="center", va="bottom", fontsize=6.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 23.0)
    ax.set_ylabel("1%-FPR recall (%)")
    ax.set_title("(a)", pad=4)
    ax.legend(frameon=False, loc="upper right", fontsize=7.2)
    ax.grid(True, axis="y", linestyle=":", alpha=0.35)

    ax = axes[1]
    t_methods = ["LogisticRegression", "FedLogReg", "FedNova", "SCAFFOLD", "FedAvg", "LightGBM", "FedBN_TTA"]
    t_labels = ["LogReg", "FedLogReg", "FedNova", "SCAFFOLD", "FedAvg", "LGBM", "FedBN_TTA"]
    cross_rec = [18.2, 15.4, 14.8, 14.5, 9.0, 1.6, 8.4]
    temp_rec = [float(df_tm.query("method==@m")["target_quantile_recall"].iloc[0]) * 100.0 for m in t_methods]
    x2 = np.arange(len(t_methods))
    w2 = 0.36
    ax.bar(x2 - w2 / 2, temp_rec, width=w2, label="Temporal (v3)", color=C_GREEN, edgecolor="#1b5e20", lw=0.5)
    ax.bar(x2 + w2 / 2, cross_rec, width=w2, label="Cross-dataset (v2)", color=C_SLATE, edgecolor="#1c2833", lw=0.5)
    ax.set_xticks(x2)
    ax.set_xticklabels(t_labels, rotation=24, ha="right", fontsize=7.3)
    ax.set_ylim(0, 122)
    ax.set_ylabel("1%-FPR recall (%)")
    ax.set_title("(b)", pad=4)
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=7.1, columnspacing=0.8)
    ax.grid(True, axis="y", linestyle=":", alpha=0.35)

    fig.tight_layout(pad=0.5, w_pad=1.1)
    fig.savefig(FIGS / "day3_temporal_ablation.pdf", bbox_inches="tight")
    plt.close(fig)




def make_tail_calibration_figure(results_zip=None):
    """Fig. 4: Regenerate FedAvg ROC + target-benign calibration in unified Liberation Serif typography."""
    import io, zipfile
    zpath = Path(results_zip) if results_zip else (ROOT.parent / "kaggle_data" / "FLIDS_Master_V3_Fresh_Results.zip")
    if not zpath.exists():
        print("Skipping tail_calibration.pdf (archive not found at", zpath, ")")
        return
    with zipfile.ZipFile(zpath) as z:
        op = pd.read_csv(z.open("summary/operating.csv"))
        b = op.query('track=="nf" and alpha==0.01 and status=="evaluated" and scenario=="native" and participation==1 and method=="FedAvg"').copy()
        f = pd.read_csv(z.open("summary/few_shot.csv")).query('track=="nf" and scenario=="native" and participation==1 and method=="FedAvg"')

        domains = sorted(b["held"].unique())
        short_dom = {"NF-BoT-IoT": "BoT-IoT", "NF-CSE-CIC-IDS2018": "CSE-CIC-2018", "NF-ToN-IoT": "ToN-IoT", "NF-UNSW-NB15": "UNSW-NB15"}
        seed_colors = ["#1b6ca8", "#c85a17", "#2e7d32", "#b71c1c", "#6a1b9a"]

        fig, axes = plt.subplots(2, 4, figsize=(7.05, 3.35), sharey="row")
        for j, h in enumerate(domains):
            ax_top = axes[0, j]
            sub = b[b["held"] == h].sort_values("seed")
            for k, (_, row) in enumerate(sub.iterrows()):
                a = np.load(io.BytesIO(z.read(f"bundles/{row.bundle}/scores.npz")), allow_pickle=False)
                ty, ts = a["target_y"], a["target_scores"]
                # Fast pure-numpy ROC (avoids sklearn dependency if unavailable)
                order = np.argsort(-ts, kind="mergesort")
                ys = ty[order]
                tps = np.cumsum(ys == 1)
                fps = np.cumsum(ys == 0)
                fp = fps / max(1, fps[-1])
                tp = tps / max(1, tps[-1])
                ax_top.plot(np.maximum(fp * 100.0, 0.01), tp * 100.0, lw=0.95, color=seed_colors[k % len(seed_colors)], alpha=0.88)
                ax_top.scatter([max(row.target_fpr * 100.0, 0.01)], [row.recall * 100.0], s=14, color="#1a252f", zorder=5)
            ax_top.axvline(1.0, color=C_RED, ls="--", lw=0.85, alpha=0.85)
            ax_top.set_xscale("log")
            ax_top.set_xlim(0.01, 100)
            ax_top.set_ylim(-3, 104)
            ax_top.set_title(short_dom.get(h, h), fontsize=8.6, pad=4)
            ax_top.set_xlabel("Target FPR (%)", fontsize=7.8)
            ax_top.grid(True, linestyle=":", alpha=0.30)

            ax_bot = axes[1, j]
            v = f[f["held"] == h].groupby("n_target_cal")["recall"].mean()
            ax_bot.plot(v.index, v.values * 100.0, "o-", color=C_BLUE, ms=3.4, lw=1.25, markeredgecolor="white", markeredgewidth=0.4)
            ax_bot.set_xlabel("Benign cal. flows", fontsize=7.8)
            ax_bot.set_ylim(-3, 66)
            ax_bot.grid(True, linestyle=":", alpha=0.30)

        axes[0, 0].set_ylabel("Attack recall (%)", fontsize=8.2)
        axes[1, 0].set_ylabel("Attack recall (%)", fontsize=8.2)
        fig.tight_layout(pad=0.45, w_pad=0.65, h_pad=0.75)
        fig.savefig(FIGS / "tail_calibration.pdf", bbox_inches="tight")
        plt.close(fig)


def make_heterogeneity_figure():
    """Fig. 8 (Appendix A): Clean, unified Times-serif redesign of controlled client-allocation ablation."""
    labs = ["Control", "Qty mild", "Qty sev.", "Lbl mild", "Lbl sev.", "Dom mild", "Dom sev."]
    recall = [29.37, 27.05, 26.37, 12.18, 3.43, 32.42, 8.50]
    fpr = [3.14, 3.16, 3.62, 1.92, 1.06, 4.10, 1.53]
    cols = [C_SLATE, C_GREEN, C_GREEN, C_ORANGE, C_ORANGE, C_RED, C_RED]

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.35))
    x = np.arange(len(labs))

    for ax, vals, ylabel, tag in [
        (axes[0], recall, "Attack recall (%)", "(a)"),
        (axes[1], fpr, "Target FPR (%)", "(b)"),
    ]:
        bars = ax.bar(x, vals, color=cols, edgecolor="#1a252f", linewidth=0.55, width=0.62, alpha=0.88)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + (0.7 if tag == "(a)" else 0.09),
                    f"{v:.1f}", ha="center", va="bottom", fontsize=6.8)
        if tag == "(b)":
            ax.axhline(1.0, color="#1a252f", ls="--", lw=0.85, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(labs, rotation=28, ha="right", fontsize=7.4)
        ax.set_ylabel(ylabel)
        ax.set_title(tag, pad=4)
        ax.set_ylim(0, 38 if tag == "(a)" else 4.9)
        ax.grid(True, axis="y", linestyle=":", alpha=0.35)

    fig.tight_layout(pad=0.45, w_pad=1.2)
    fig.savefig(FIGS / "heterogeneity.pdf", bbox_inches="tight")
    plt.close(fig)




def make_prevalence_operational_figure():
    """Supplementary Fig. 1: Unified Times-serif redesign of projected alerts and precision at 1% prevalence."""
    labs = ["Pooled LGBM", "Pooled MLP", "Local MLP", "FedAvg", "FedProx"]
    tot = np.array([25176, 6769, 2646, 1599, 1601], dtype=float)
    tp = np.array([496, 391, 206, 85, 82], dtype=float)
    fp = tot - tp
    ppv = np.array([2.87, 6.07, 11.11, 10.84, 10.47], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.25), gridspec_kw={"width_ratios": [1.35, 1.0]}, sharey=True)
    y = np.arange(len(labs))

    ax = axes[0]
    ax.barh(y, fp, color="#b0c4de", edgecolor="#263238", linewidth=0.55, height=0.60, label="False alerts")
    ax.barh(y, tp, left=fp, color=C_BLUE, edgecolor="#1a252f", linewidth=0.55, height=0.60, label="True alerts")
    ax.set_yticks(y)
    ax.set_yticklabels(labs)
    ax.invert_yaxis()
    ax.set_xlabel("Expected alerts per 100k flows")
    ax.set_title("(a)", pad=4)
    ax.set_xlim(0, 29000)
    ax.legend(frameon=False, loc="lower right", fontsize=7.4)
    ax.grid(True, axis="x", linestyle=":", alpha=0.35)

    ax2 = axes[1]
    bars = ax2.barh(y, ppv, color=C_GREEN, alpha=0.85, edgecolor="#1b5e20", linewidth=0.55, height=0.60)
    for bar, v in zip(bars, ppv):
        ax2.text(v + 0.25, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=7.2)
    ax2.set_xlabel("Mean precision (%)")
    ax2.set_title("(b)", pad=4)
    ax2.set_xlim(0, 13.6)
    ax2.grid(True, axis="x", linestyle=":", alpha=0.35)

    fig.tight_layout(pad=0.45, w_pad=1.0)
    fig.savefig(FIGS / "prevalence_operational.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_pipeline_figure()
    make_tuned_operating_figure()
    make_threshold_transfer_figure()
    make_unsupervised_calibration_figure()
    make_day2_extensions_figure()
    make_tail_calibration_figure()
    make_day3_temporal_ablation_figure()
    make_heterogeneity_figure()
    make_prevalence_operational_figure()
    print("Regenerated all 9 PDF figures with unified Liberation Serif (Times) typography.")
