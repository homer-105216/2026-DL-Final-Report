"""
Data-Driven Figure Generator for M4 Paper (V6)
==============================================
Generates all paper figures directly from the exported 16-step .npz tensors:
  - fig_rq1.pdf : Mean inferred steps vs. corruption severity (0..5)
  - fig_rq2.pdf : Fixed-depth accuracy across T=1..16 (Clean, Sev. 3, Sev. 5)
  - fig_rq3.pdf : Per-step 10-bin ECE across t=1..8 (Clean vs. Sev. 5)
  - fig_rq4.pdf : C-10-C Accuracy vs. Mean Steps Pareto trade-off
  - fig_rq5.pdf : Halting outcome decomposition (Proper / Over / Under / Incapable)
  - fig_7b.pdf  : Qualitative per-step trajectory on Severity-5 frog sample (#255007)

Usage:
    python make_figures.py --ckpt_dir ./checkpoints --out_dir ./figures --n_bins 10
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from evaluate import (
    bisection_threshold,
    calc_ece,
    find_npz,
    halt_act,
    halt_confidence,
    halt_convergence,
    halt_pabee,
    softmax_np,
)


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.0,
        "axes.labelsize": 9.0,
        "legend.fontsize": 6.3,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "figure.titlesize": 9.5,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.2,
        "grid.alpha": 0.3,
        "legend.borderpad": 0.25,
        "legend.labelspacing": 0.22,
        "legend.handlelength": 1.1,
        "legend.handletextpad": 0.35,
        "legend.framealpha": 0.90,
    })


def main():
    parser = argparse.ArgumentParser(description="Generate paper PDF figures from .npz checkpoints")
    parser.add_argument("--ckpt_dir", type=str, default="./checkpoints")
    parser.add_argument("--out_dir", type=str, default="./figures")
    parser.add_argument("--t_cap", type=int, default=8)
    parser.add_argument("--n_bins", type=int, default=10)
    parser.add_argument("--qual_idx", type=int, default=255007, help="Qualitative sample index (Severity 5 frog)")
    args = parser.parse_args()

    setup_style()
    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shared_path = find_npz(ckpt_dir, "shared_seed0")
    if shared_path is None:
        raise FileNotFoundError(f"Missing shared_seed0_16steps.npz under {ckpt_dir}")

    d = np.load(shared_path)
    logits = d["logits"].astype(np.float32)
    delta = d["delta"].astype(np.float32)
    labels = d["label"]
    splits = d["split"]
    corrs = d["corruption"]
    sevs = d["severity"]

    n_total = len(labels)
    idx_all = np.arange(n_total)
    mask_val = splits == 0
    mask_clean = splits == 1
    mask_c10c = (splits == 2) & (corrs >= 1) & (corrs <= 15)
    mask_sev3 = mask_c10c & (sevs == 3)
    mask_sev5 = mask_c10c & (sevs == 5)

    probs_cap = softmax_np(logits[:, :args.t_cap])
    conf_cap = np.max(probs_cap, axis=-1)
    preds_all = np.argmax(logits, axis=-1)
    preds_cap = preds_all[:, :args.t_cap]

    # Budget matching on clean validation set
    budget_b = float(halt_pabee(preds_cap[mask_val], k=3, t_cap=args.t_cap).mean())
    theta_star = bisection_threshold(
        lambda th: halt_confidence(conf_cap[mask_val], th, args.t_cap),
        budget_b, 0.5, 0.9999, increasing_with_thresh=True,
    )
    eps_star = bisection_threshold(
        lambda ep: halt_convergence(delta[mask_val], ep, args.t_cap),
        budget_b, 1e-3, 2.0, increasing_with_thresh=False,
    )

    t_h2 = halt_confidence(conf_cap, theta_star, args.t_cap)
    t_h4 = halt_convergence(delta, eps_star, args.t_cap)
    t_h5 = halt_pabee(preds_cap, k=3, t_cap=args.t_cap)

    t_h3 = None
    preds_act = None
    act_path = find_npz(ckpt_dir, "act_seed0")
    if act_path:
        da = np.load(act_path)
        if "halt" in da:
            cum_max = float(np.cumsum(da["halt"][mask_val, :args.t_cap], axis=1).max())
            act_th = bisection_threshold(
                lambda th: halt_act(da["halt"][mask_val], th, args.t_cap),
                budget_b, 0.001, cum_max, increasing_with_thresh=True,
            )
            t_h3 = halt_act(da["halt"], act_th, args.t_cap)
            preds_act = np.argmax(da["logits"].astype(np.float32), axis=-1)

    # 1. Fig. 2 (RQ1): Severity vs Mean Inferred Steps
    severities = np.arange(6)
    masks_sev = [mask_clean if s == 0 else (mask_c10c & (sevs == s)) for s in severities]
    fig, ax = plt.subplots(figsize=(4.0, 2.6), dpi=300)
    ax.plot(severities, [t_h2[m].mean() for m in masks_sev], "r-o", label="H2 Confidence")
    if t_h3 is not None:
        ax.plot(severities, [t_h3[m].mean() for m in masks_sev], "m-d", label="H3 ACT (Learned)")
    ax.plot(severities, [t_h5[m].mean() for m in masks_sev], "g-^", label="H5 PABEE (k=3)")
    ax.plot(severities, [t_h4[m].mean() for m in masks_sev], "b-s", label="H4 Convergence (Ours)")
    ax.axhline(budget_b, color="gray", linestyle="--", alpha=0.6, label=f"Clean Budget B={budget_b:.2f}")
    ax.set_xlabel("Corruption Severity (0 = Clean)")
    ax.set_ylabel("Mean Inferred Steps")
    ax.set_xticks(severities)
    ax.set_ylim(2.5, 5.6)
    ax.grid(True)
    ax.legend(frameon=True, loc="upper left", ncol=2, columnspacing=0.8, fontsize=6.0)
    plt.tight_layout(pad=0.4)
    fig.savefig(out_dir / "fig_rq1.pdf", bbox_inches="tight")
    plt.close(fig)

    # 2. Fig. 3 (RQ2): Fixed-depth T=1..16
    steps_16 = np.arange(1, 17)
    fig, ax = plt.subplots(figsize=(4.0, 2.6), dpi=300)
    ax.plot(steps_16, [(preds_all[mask_clean, s - 1] == labels[mask_clean]).mean() * 100 for s in steps_16], "k-o", label="Clean Test")
    ax.plot(steps_16, [(preds_all[mask_sev3, s - 1] == labels[mask_sev3]).mean() * 100 for s in steps_16], "g-^", label="Severity 3")
    ax.plot(steps_16, [(preds_all[mask_sev5, s - 1] == labels[mask_sev5]).mean() * 100 for s in steps_16], "r-s", label="Severity 5")
    ax.axvline(args.t_cap, color="gray", linestyle="--", label=rf"Horizon $T_{{\max}}={args.t_cap}$")
    ax.set_xlabel("Recurrent Iterations (T)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.set_ylim(67.0, 96.0)
    ax.grid(True)
    ax.legend(frameon=True, loc="lower right", ncol=2, columnspacing=0.8, fontsize=6.2)
    plt.tight_layout(pad=0.4)
    fig.savefig(out_dir / "fig_rq2.pdf", bbox_inches="tight")
    plt.close(fig)

    # 3. Fig. 4 (RQ3): Per-step ECE
    steps_8 = np.arange(1, args.t_cap + 1)
    ece_cl = [calc_ece(logits[mask_clean, s - 1], labels[mask_clean], args.n_bins) for s in steps_8]
    ece_s5 = [calc_ece(logits[mask_sev5, s - 1], labels[mask_sev5], args.n_bins) for s in steps_8]
    fig, ax = plt.subplots(figsize=(4.0, 2.5), dpi=300)
    ax.plot(steps_8, ece_cl, "b-o", label="Clean Test")
    ax.plot(steps_8, ece_s5, "r-s", label="Severity 5 (Corrupted)")
    ax.set_xlabel("Recurrent Step (t)")
    ax.set_ylabel("Expected Calibration Error (%)")
    ax.set_xticks(steps_8)
    ax.set_ylim(0, max(ece_s5) + 2.5)
    ax.grid(True)
    ax.legend(frameon=True, loc="upper left", fontsize=6.5)
    plt.tight_layout(pad=0.4)
    fig.savefig(out_dir / "fig_rq3.pdf", bbox_inches="tight")
    plt.close(fig)

    # 4. Fig. 5 (RQ4): Accuracy vs Compute Pareto Curve
    fig, ax = plt.subplots(figsize=(4.0, 2.6), dpi=300)
    fix_acc = [(preds_all[mask_c10c, s - 1] == labels[mask_c10c]).mean() * 100 for s in steps_8]
    ax.plot(steps_8, fix_acc, "k:", alpha=0.5, label="Fixed T=1..8")
    ax.scatter(steps_8, fix_acc, color="gray", s=14, zorder=3)

    eps_grid = np.geomspace(1e-3, 1.5, 45)
    h4_pts = []
    for ep in eps_grid:
        t_ep = halt_convergence(delta[mask_c10c], float(ep), args.t_cap)
        acc_ep = (preds_all[mask_c10c, t_ep - 1] == labels[mask_c10c]).mean() * 100
        h4_pts.append((float(t_ep.mean()), float(acc_ep)))
    h4_pts = sorted(h4_pts)
    ax.plot([p[0] for p in h4_pts], [p[1] for p in h4_pts], "b-", linewidth=1.8, label="H4 Sweep")

    th_grid = np.concatenate([np.linspace(0.5, 0.99, 25), np.linspace(0.991, 0.9999, 15)])
    h2_pts = []
    for th in th_grid:
        t_th = halt_confidence(conf_cap[mask_c10c], float(th), args.t_cap)
        acc_th = (preds_all[mask_c10c, t_th - 1] == labels[mask_c10c]).mean() * 100
        h2_pts.append((float(t_th.mean()), float(acc_th)))
    h2_pts = sorted(h2_pts)
    ax.plot([p[0] for p in h2_pts], [p[1] for p in h2_pts], "r--", linewidth=1.5, label="H2 Sweep")

    acc_h4_b = (preds_all[idx_all, t_h4 - 1][mask_c10c] == labels[mask_c10c]).mean() * 100
    acc_h2_b = (preds_all[idx_all, t_h2 - 1][mask_c10c] == labels[mask_c10c]).mean() * 100
    acc_h5_b = (preds_all[idx_all, t_h5 - 1][mask_c10c] == labels[mask_c10c]).mean() * 100
    ax.scatter([t_h4[mask_c10c].mean()], [acc_h4_b], color="blue", marker="s", s=45, zorder=5, label="H4 at B (Ours)")
    ax.scatter([t_h2[mask_c10c].mean()], [acc_h2_b], color="red", marker="o", s=45, zorder=5, label="H2 at B")
    ax.scatter([t_h5[mask_c10c].mean()], [acc_h5_b], color="green", marker="^", s=45, zorder=5, label="H5 PABEE")
    if t_h3 is not None and preds_act is not None:
        acc_h3_b = (preds_act[idx_all, t_h3 - 1][mask_c10c] == labels[mask_c10c]).mean() * 100
        ax.scatter([t_h3[mask_c10c].mean()], [acc_h3_b], color="magenta", marker="d", s=45, zorder=5, label="H3 ACT")

    c_mat = preds_all == labels[:, None]
    st_ok = c_mat[:, :-1] & c_mat[:, 1:]
    orc_t = np.where(st_ok.any(1), st_ok.argmax(1) + 1, 16)
    orc_acc = (preds_all[idx_all, orc_t - 1][mask_c10c] == labels[mask_c10c]).mean() * 100
    ax.axhline(orc_acc, color="purple", linestyle="-.", alpha=0.7, label=f"Oracle ({orc_acc:.2f}%)")
    ax.set_xlabel("Mean Steps on CIFAR-10-C")
    ax.set_ylabel("C-10-C Accuracy (%)")
    ax.set_xlim(1.0, 6.5)
    ax.set_ylim(79.0, 85.5)
    ax.grid(True)
    ax.legend(frameon=True, loc="lower right", ncol=2, columnspacing=0.6, fontsize=5.8)
    plt.tight_layout(pad=0.4)
    fig.savefig(out_dir / "fig_rq4.pdf", bbox_inches="tight")
    plt.close(fig)

    # 5. Fig. 6 (RQ5): Outcome decomposition
    rq5_items = [("H2 Conf", t_h2, preds_all)]
    if t_h3 is not None and preds_act is not None:
        rq5_items.append(("H3 ACT", t_h3, preds_act))
    rq5_items.extend([("H5 PABEE", t_h5, preds_all), ("H4 Conv", t_h4, preds_all)])

    proper, over, under, incap, rnames = [], [], [], [], []
    for rname, t_arr, pr_mat in rq5_items:
        cm = pr_mat == labels[:, None]
        sok = cm[:, :-1] & cm[:, 1:]
        hst = sok.any(1)
        orc = np.where(hst, sok.argmax(1) + 1, 16)
        p_m = cm[idx_all, t_arr - 1][mask_c10c]
        o_m = (~p_m) & hst[mask_c10c] & (orc[mask_c10c] < t_arr[mask_c10c])
        u_m = (~p_m) & (~o_m) & hst[mask_c10c] & (orc[mask_c10c] > t_arr[mask_c10c])
        i_m = ~(p_m | o_m | u_m)
        rnames.append(rname)
        proper.append(p_m.mean() * 100)
        over.append(o_m.mean() * 100)
        under.append(u_m.mean() * 100)
        incap.append(i_m.mean() * 100)

    proper, over, under, incap = map(np.array, (proper, over, under, incap))
    x = np.arange(len(rnames))
    fig, ax = plt.subplots(figsize=(4.0, 2.6), dpi=300)
    ax.bar(x, proper, 0.52, label="Proper (Correct)", color="#2ca02c")
    ax.bar(x, over, 0.52, bottom=proper, label=r"Overthinking ($t^* > t_{\mathrm{min}}$)", color="#d62728")
    ax.bar(x, under, 0.52, bottom=proper + over, label=r"Underthinking ($t^* < t_{\mathrm{conv}}$)", color="#ff7f0e")
    ax.bar(x, incap, 0.52, bottom=proper + over + under, label="Incapable", color="#7f7f7f")
    ax.set_ylabel("Percentage of Images (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(rnames)
    ax.set_ylim(70, 102)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, loc="lower left", ncol=2, columnspacing=0.6, fontsize=5.8)
    plt.tight_layout(pad=0.4)
    fig.savefig(out_dir / "fig_rq5.pdf", bbox_inches="tight")
    plt.close(fig)

    # 6. Fig. 7 (Qualitative Trajectory with Two-Step Sum Rule)
    i = args.qual_idx
    t = np.arange(1, 17)
    probs_i = softmax_np(logits[i])
    conf_i = probs_i.max(-1)
    delta_i = delta[i]
    sum_i = np.r_[np.nan, delta[i, 1:] + delta[i, :-1]]
    hit_i = sum_i[1:args.t_cap] < eps_star
    halt_step = int(np.argmax(hit_i) + 2) if hit_i.any() else args.t_cap
    corr_steps = np.where(preds_all[i] == labels[i])[0] + 1
    t_correct = int(corr_steps[0]) if len(corr_steps) > 0 else None

    fig, ax1 = plt.subplots(figsize=(4.6, 2.5), dpi=300)
    ax1.set_xlabel("Recurrent Step ($t$)", fontsize=8.5)
    ax1.set_ylabel("State Change", color="tab:blue", fontsize=8.5)
    l1 = ax1.plot(t, delta_i, "o-", color="tab:blue", linewidth=1.6, markersize=3.8, label=r"$\delta_t$ (State update)")
    l2 = ax1.plot(t[1:], sum_i[1:], "s--", color="navy", linewidth=1.3, markersize=3.2, label=r"$\delta_{t-1}+\delta_t$ (H4 sum)")
    l3 = ax1.axhline(y=eps_star, color="tab:red", linestyle="--", linewidth=1.1, label=rf"Threshold $\varepsilon^* = {eps_star:.3f}$")
    ax1.axvline(x=halt_step, color="gray", linestyle=":", linewidth=1.2)
    ax1.annotate(
        f"H4 Halts ($t^*={halt_step}$)",
        xy=(halt_step, sum_i[halt_step - 1]),
        xytext=(halt_step + 1.3, eps_star + 0.16),
        arrowprops=dict(arrowstyle="->", color="black", lw=0.9),
        fontsize=7.2, fontweight="bold",
    )
    ax1.set_ylim(0.0, max(float(np.nanmax(sum_i)), float(np.max(delta_i))) * 1.12)
    ax1.tick_params(axis="y", labelcolor="tab:blue", labelsize=7.5)
    ax1.tick_params(axis="x", labelsize=7.5)
    ax1.set_xticks(range(1, 17, 2))
    ax1.grid(True, linestyle=":", alpha=0.5)

    ax2 = ax1.twinx()
    ax2.set_ylabel("Top-1 Confidence", color="tab:green", fontsize=8.5)
    l4 = ax2.plot(t, conf_i, "^-", color="tab:green", linewidth=1.3, markersize=3.8, label="Top-1 confidence")
    ax2.tick_params(axis="y", labelcolor="tab:green", labelsize=7.5)
    ax2.set_ylim(0.25, 1.10)
    ax2.annotate(
        f"{CIFAR10_CLASSES[preds_all[i, 0]]} (wrong, {conf_i[0]*100:.1f}%)",
        xy=(1, conf_i[0]),
        xytext=(1.8, max(0.32, conf_i[0] - 0.14)),
        arrowprops=dict(arrowstyle="->", color="tab:red", lw=0.8),
        fontsize=6.6, color="tab:red", fontweight="bold",
    )
    if t_correct is not None:
        ax2.annotate(
            f"{CIFAR10_CLASSES[preds_all[i, t_correct - 1]]} (correct)",
            xy=(t_correct, conf_i[t_correct - 1]),
            xytext=(t_correct + 0.8, min(1.03, conf_i[t_correct - 1] + 0.09)),
            arrowprops=dict(arrowstyle="->", color="darkgreen", lw=0.8),
            fontsize=6.6, color="darkgreen", fontweight="bold",
        )
    lines = l1 + l2 + [l3] + l4
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=5.8, borderpad=0.3, handlelength=1.4, framealpha=0.92)
    plt.title(f"Feature Convergence & Confidence (Severity 5, True: {CIFAR10_CLASSES[labels[i]]})", fontsize=9.0)
    plt.tight_layout(pad=0.4)
    fig.savefig(out_dir / "fig_7b.pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"All 6 figures generated in {out_dir}/")


if __name__ == "__main__":
    main()
