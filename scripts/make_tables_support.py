from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEST = Path(__file__).resolve().parents[1]
for folder in ("tables", "figures"):
    (DEST / "outputs" / folder).mkdir(parents=True, exist_ok=True)
human = pd.read_csv(DEST / "data/tables/image_consensus.csv")
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
COLORS = {
    "sdxl": "#0072B2",
    "zimage_replication": "#D55E00",
    "raw": "#999999",
    "original_affine": "#0072B2",
    "oasis_isotonic": "#009E73",
}
GNAME = {"sdxl": "SDXL", "zimage_replication": "Z-Image"}

# Figure 1 uses the editable source docs/protocol.svg.
rep = human[human.sample_component.eq("representative")]
sen = pd.read_csv(DEST / "data/terminal_sensitivity.csv")
fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.35), layout="constrained")
for j, dim in enumerate(["valence", "arousal"]):
    ax = axes[0, j]
    for k, g in enumerate(["sdxl", "zimage_replication"]):
        sub = rep[rep.generator.eq(g)]
        for l, (prefix, label) in enumerate(
            [("raw", "Raw judge"), ("primary", "OASIS affine"), ("human", "Human mean")]
        ):
            vals = sub[prefix + "_" + dim]
            y = (1 - k) * 4 + (2 - l)
            ax.plot([vals.min(), vals.max()], [y, y], color=COLORS[g], lw=2.3)
            ax.scatter(vals.mean(), y, color=COLORS[g], s=18, zorder=3)
            ax.text(0.95, y, label, ha="right", va="center", fontsize=7)
        ax.text(7.05, (1 - k) * 4 + 1, GNAME[g], rotation=90, ha="left", va="center", fontsize=7)
    ax.set(
        xlim=(1, 7),
        ylim=(-0.6, 6.6),
        xticks=range(1, 8),
        yticks=[],
        xlabel=dim.capitalize() + " (1–7)",
        title=f"({chr(97 + j)}) Representative-image score ranges",
    )
    ax.grid(axis="x", alpha=0.15)
for j, g in enumerate(["sdxl", "zimage_replication"]):
    ax = axes[1, j]
    for kind, label, marker in [
        ("raw", "Raw judge", "s"),
        ("original_affine", "OASIS affine", "o"),
        ("oasis_isotonic", "OASIS isotonic", "^"),
    ]:
        z = sen[
            sen.generator.eq(g) & sen.method.eq("optimized_bandit") & sen.calibrator.eq(kind)
        ].sort_values("epsilon")
        ax.plot(
            z.epsilon,
            z.terminal_hit_rate * 100,
            label=label,
            color=COLORS[kind],
            marker=marker,
            lw=1.5,
            ms=4,
        )
    ax.set(
        xlabel="Both-axis tolerance ±ε",
        ylabel="Terminal acceptance (%)",
        xticks=[0.5, 0.75, 1, 1.5],
        ylim=(0, 25),
        title=f"({chr(99 + j)}) {GNAME[g]}: selected LinUCB",
    )
    ax.grid(alpha=0.15)
    if j == 0:
        ax.legend(loc="upper left", frameon=False)
fig.savefig(DEST / "outputs/figures/support_sensitivity.pdf", bbox_inches="tight")
fig.savefig(DEST / "outputs/figures/support_sensitivity.png", dpi=220, bbox_inches="tight")
plt.close(fig)

methods = ["one_shot", "unchanged_retry", "rule_based", "equal_weight_bandit", "optimized_bandit"]
names = {
    "one_shot": "One-shot",
    "unchanged_retry": "Unchanged retry",
    "rule_based": "Rule-based repair",
    "equal_weight_bandit": "Equal-weight LinUCB",
    "optimized_bandit": "Selected LinUCB",
}
a = pd.read_csv(DEST / "data/tables/automated_summary.csv")
lines = [
    r"\begin{tabular}{llrrrrrr}",
    r"\toprule",
    r"Generator & Policy & Accepted/490 & Rate (\%) & Cells/49 & Distance & Attempts & API cost (\$) \\",
    r"\midrule",
]
for g in ["sdxl", "zimage_replication"]:
    for m in methods:
        x = a[a.generator.eq(g) & a.method.eq(m)].iloc[0]
        lines.append(
            f"{GNAME[g]} & {names[m]} & {int(x.accepted)} & {100 * x.macro_hit_rate:.2f} & {int(x.occupied_cells)} & {x.mean_distance:.3f} & {x.mean_attempts:.2f} & {x.mean_api_cost:.5f} "
            + r"\\"
        )
    if g == "sdxl":
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
(DEST / "outputs/tables/automated.tex").write_text("\n".join(lines))

cal = pd.read_csv(DEST / "data/calibration_metrics.csv")
labels = {
    "raw": "Raw primary",
    "original_OASIS_affine": "OASIS affine",
    "DINOv2": "DINOv2 ridge",
    "OASIS_isotonic": "OASIS isotonic",
    "synthetic_affine": "Synthetic affine",
    "synthetic_isotonic": "Synthetic isotonic",
}
lines = [
    r"\begin{tabular}{lrrrr}",
    r"\toprule",
    r"& \multicolumn{2}{c}{SDXL ($n=42$)} & \multicolumn{2}{c}{Z-Image ($n=42$)} \\",
    r"Estimator & V MAE & A MAE & V MAE & A MAE \\",
    r"\midrule",
]
for label, name in labels.items():
    vals = []
    for g in ["sdxl", "zimage_replication"]:
        for dim in ["valence", "arousal"]:
            z = cal[
                cal.generator.eq(g)
                & cal.sample_component.eq("representative")
                & cal.evaluator.eq(label)
                & cal.dimension.eq(dim)
            ].iloc[0]
            vals.append(f"{z.mae:.3f}")
    lines.append(name + " & " + " & ".join(vals) + r" \\")
lines.extend([r"\bottomrule", r"\end{tabular}"])
(DEST / "outputs/tables/calibration.tex").write_text("\n".join(lines))

rel = pd.read_csv(DEST / "data/tables/reliability_points.csv")
lines = [
    r"\begin{tabular}{llrrrrr}",
    r"\toprule",
    r"Generator & Stratum & Images & Human hit & Auto accept & $\alpha_V$ & $\alpha_A$ \\",
    r"\midrule",
]
for comp in ["representative", "diagnostic"]:
    for g in ["sdxl", "zimage_replication"]:
        h = human[human.generator.eq(g) & human.sample_component.eq(comp)]
        hit = ((h.human_valence - h.target_valence).abs() <= 0.75) & (
            (h.human_arousal - h.target_arousal).abs() <= 0.75
        )
        x = rel[rel.generator.eq(g) & rel.sample_component.eq(comp)].set_index("dimension")
        lines.append(
            f"{GNAME[g]} & {comp.capitalize()} & {len(h)} & {int(hit.sum())}/{len(h)} & {int(h.primary_accepted.sum())}/{len(h)} & {x.loc['valence', 'interval_alpha']:.3f} & {x.loc['arousal', 'interval_alpha']:.3f} "
            + r"\\"
        )
    if comp == "representative":
        lines.append(r"\midrule")
lines.extend([r"\bottomrule", r"\end{tabular}"])
(DEST / "outputs/tables/human_summary.tex").write_text("\n".join(lines))

# Supplemental Tables VI-VIII use the final four-page layout.
single = pd.read_csv(DEST / "data/single_generator.csv")
lines = [
    r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrr@{}}",
    r"\toprule",
    r"Policy & Accepted & Rate (\%) & Cells \\",
    r"\midrule",
]
for method in methods[:2] + ["random_action"] + methods[2:]:
    subset = single[single.method.eq(method)]
    accepted = subset.primary_accepted.eq(1)
    cells = subset.loc[accepted, "cell_id"].nunique()
    label = "Random-action repair" if method == "random_action" else names[method]
    lines.append(f"{label} & {accepted.sum()} & {100 * accepted.mean():.2f} & {cells} " + r"\\")
lines.extend([r"\bottomrule", r"\end{tabular*}"])
(DEST / "outputs/tables/single.tex").write_text("\n".join(lines))

lines = [
    r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}crrr@{}}",
    r"\toprule",
    r"$\epsilon$ & Raw & Affine & Isotonic \\",
]
for g in ["sdxl", "zimage_replication"]:
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{4}{@{}l}{\textit{" + GNAME[g] + r"}}\\")
    for ep in [0.5, 0.75, 1, 1.5]:
        vals = []
        for kind in ["raw", "original_affine", "oasis_isotonic"]:
            z = sen[
                sen.generator.eq(g)
                & sen.method.eq("optimized_bandit")
                & sen.calibrator.eq(kind)
                & sen.epsilon.eq(ep)
            ].iloc[0]
            vals.append(f"{100 * z.terminal_hit_rate:.2f} / {int(z.occupied_cells)}")
        lines.append(f"{ep:.2f}" + " & " + " & ".join(vals) + r" \\")
lines.extend([r"\bottomrule", r"\end{tabular*}"])
(DEST / "outputs/tables/sensitivity.tex").write_text("\n".join(lines))

lines = [
    r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llrrrr@{}}",
    r"\toprule",
    r"& &\multicolumn{2}{c}{Hit}&\multicolumn{2}{c}{Miss}\\",
    r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
    r"Generator & Sample & A & R & A & R \\",
    r"\midrule",
]
for comp in ["representative", "diagnostic"]:
    for g in ["sdxl", "zimage_replication"]:
        h = human[human.generator.eq(g) & human.sample_component.eq(comp)]
        hit = (h.human_valence - h.target_valence).abs().le(0.75) & (
            h.human_arousal - h.target_arousal
        ).abs().le(0.75)
        accepted = h.primary_accepted.eq(1)
        counts = [str((a & b).sum()) for a in (hit, ~hit) for b in (accepted, ~accepted)]
        lines.append(f"{GNAME[g]} & {comp.capitalize()} & " + " & ".join(counts) + r" \\")
lines.extend([r"\bottomrule", r"\end{tabular*}"])
(DEST / "outputs/tables/confusion.tex").write_text("\n".join(lines))

print("Wrote tables and the sensitivity figure to", DEST / "outputs")
