"""
Unified Evaluation Script for M4 Paper (V6)
===========================================
Reproduces all quantitative tables and research questions (RQ1--RQ5) from the
exported 16-step evaluation tensors (*_16steps.npz):
  - Clean validation budget matching (B set by H5 PABEE k=3 via bisection)
  - Table 2: Main results at T_cap=8 (Accuracy, Mean Steps, 10-bin ECE) + Multi-seed summary
  - Table 3: Paired bootstrap 95% confidence intervals over 750,000 CIFAR-10-C images
  - Table 4: Architectural & training ablations (A1--A6 at T=T_max, A4 T=16, A8 variants at B)
  - RQ1--RQ5 diagnostics & H2 vs. T=8 prediction consistency check

Usage:
    python evaluate.py --ckpt_dir ./checkpoints --n_bins 10 --n_boot 1000
"""

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Softmax & Calibration Helpers
# ---------------------------------------------------------------------------
def softmax_np(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float32)
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def calc_ece(logits: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (%) using equal-width confidence bins."""
    probs = softmax_np(logits)
    conf = np.max(probs, axis=-1)
    preds = np.argmax(probs, axis=-1)
    correct = (preds == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (conf > bins[i]) & (conf <= bins[i + 1])
        prop = float(np.mean(in_bin))
        if prop > 0.0:
            ece += abs(float(np.mean(correct[in_bin])) - float(np.mean(conf[in_bin]))) * prop
    return ece * 100.0


# ---------------------------------------------------------------------------
# Halting Rules (1-indexed step outputs in 1..T_cap)
# ---------------------------------------------------------------------------
def halt_fixed(n_samples: int, step: int) -> np.ndarray:
    return np.full(n_samples, step, dtype=np.int32)


def halt_confidence(conf: np.ndarray, theta: float, t_cap: int = 8) -> np.ndarray:
    ok = conf[:, :t_cap] >= theta
    return np.where(ok.any(axis=1), ok.argmax(axis=1) + 1, t_cap)


def halt_pabee(preds: np.ndarray, k: int = 3, t_cap: int = 8) -> np.ndarray:
    n = len(preds)
    p = preds[:, :t_cap]
    match = np.ones((n, t_cap - k + 1), dtype=bool)
    for offset in range(1, k):
        match &= p[:, (k - 1):] == p[:, (k - 1 - offset):(-offset)]
    return np.where(match.any(axis=1), match.argmax(axis=1) + k, t_cap)


def halt_convergence(delta: np.ndarray, eps: float, t_cap: int = 8) -> np.ndarray:
    """H4 (Ours): first step t >= 2 where delta_{t-1} + delta_t < eps."""
    d = delta[:, :t_cap].astype(np.float32)
    d_sum = d[:, 1:] + d[:, :-1]
    ok = d_sum < eps
    return np.where(ok.any(axis=1), ok.argmax(axis=1) + 2, t_cap)


def halt_act(halt_scores: np.ndarray, thresh: float, t_cap: int = 8) -> np.ndarray:
    """H3 (ACT): first step t >= 1 where cumulative halt score >= thresh."""
    cum_g = np.cumsum(halt_scores[:, :t_cap].astype(np.float32), axis=1)
    ok = cum_g >= thresh
    return np.where(ok.any(axis=1), ok.argmax(axis=1) + 1, t_cap)


def bisection_threshold(
    step_fn,
    target_budget: float,
    low: float,
    high: float,
    increasing_with_thresh: bool,
    iters: int = 40,
) -> float:
    """Binary search threshold on clean validation data to match target_budget."""
    mid = (low + high) / 2.0
    for _ in range(iters):
        mid = (low + high) / 2.0
        mean_steps = float(step_fn(mid).mean())
        if increasing_with_thresh:
            # Higher threshold -> more steps (e.g., H2 confidence, H3 ACT)
            if mean_steps < target_budget:
                low = mid
            else:
                high = mid
        else:
            # Higher threshold -> fewer steps (e.g., H4 convergence eps)
            if mean_steps > target_budget:
                low = mid
            else:
                high = mid
    return (low + high) / 2.0


def fast_paired_bootstrap_ci(
    ca: np.ndarray, cb: np.ndarray, n_boot: int = 1000, seed: int = 0
) -> Tuple[float, float, float]:
    """Exact multinomial paired bootstrap for binary correctness vectors."""
    diff = ca.astype(np.int8) - cb.astype(np.int8)
    n = len(diff)
    n_plus = int(np.sum(diff == 1))
    n_minus = int(np.sum(diff == -1))
    n_zero = n - n_plus - n_minus
    p = np.array([n_plus, n_minus, n_zero], dtype=np.float64) / n

    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, p, size=n_boot)
    boot_diffs = (counts[:, 0] - counts[:, 1]) / n * 100.0
    mean_diff = (n_plus - n_minus) / n * 100.0
    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    return mean_diff, float(lo), float(hi)


def find_npz(ckpt_dir: Path, run_name: str) -> Optional[Path]:
    candidates = [
        ckpt_dir / run_name / f"{run_name}_16steps.npz",
        ckpt_dir / f"{run_name}_16steps.npz",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def main():
    parser = argparse.ArgumentParser(description="Evaluate exported 16-step tensors for M4 Paper (V6)")
    parser.add_argument("--ckpt_dir", type=str, default="./checkpoints", help="Directory containing <exp>_seed<k> folders")
    parser.add_argument("--t_cap", type=int, default=8, help="Max inference steps for main comparison (default: 8)")
    parser.add_argument("--n_bins", type=int, default=10, help="Number of ECE bins (default: 10 per V6)")
    parser.add_argument("--n_boot", type=int, default=1000, help="Bootstrap resamples (default: 1000)")
    parser.add_argument("--seed", type=int, default=0, help="Bootstrap RNG seed")
    args = parser.parse_args()

    ckpt_dir = Path(args.ckpt_dir)
    shared_path = find_npz(ckpt_dir, "shared_seed0")
    if shared_path is None:
        raise FileNotFoundError(
            f"Could not find shared_seed0_16steps.npz under {ckpt_dir}. "
            "Run `python train.py --exp shared --seed 0 --export_npz` first."
        )

    print(f"Loading main model outputs: {shared_path}")
    d = np.load(shared_path)
    logits = d["logits"].astype(np.float32)  # [N, 16, 10]
    delta = d["delta"].astype(np.float32)    # [N, 16]
    raw_delta = d["raw_delta"].astype(np.float32) if "raw_delta" in d else None
    labels = d["label"]
    splits = d["split"]
    corrs = d["corruption"]
    sevs = d["severity"]

    n_total = len(labels)
    idx_all = np.arange(n_total)
    mask_val = splits == 0
    mask_clean = splits == 1
    mask_c10c = (splits == 2) & (corrs >= 1) & (corrs <= 15)
    mask_sev5 = mask_c10c & (sevs == 5)
    mask_sev3 = mask_c10c & (sevs == 3)

    probs_cap = softmax_np(logits[:, :args.t_cap])
    conf_cap = np.max(probs_cap, axis=-1)
    preds_all = np.argmax(logits, axis=-1)
    preds_cap = preds_all[:, :args.t_cap]

    # 1. Clean Validation Budget Matching (B defined by H5 PABEE k=3)
    t_h5_val = halt_pabee(preds_cap[mask_val], k=3, t_cap=args.t_cap)
    budget_b = float(t_h5_val.mean())

    theta_star = bisection_threshold(
        lambda th: halt_confidence(conf_cap[mask_val], th, args.t_cap),
        budget_b, 0.5, 0.9999, increasing_with_thresh=True,
    )
    eps_star = bisection_threshold(
        lambda ep: halt_convergence(delta[mask_val], ep, args.t_cap),
        budget_b, 1e-3, 2.0, increasing_with_thresh=False,
    )

    print("=" * 88)
    print(f"Budget Matching on Clean Validation Set (n={mask_val.sum()}):")
    print(f"  PABEE (k=3) Budget B : {budget_b:.4f} steps")
    print(f"  H2 threshold theta*  : {theta_star:.4f}")
    print(f"  H4 threshold eps*    : {eps_star:.4f}")
    print("=" * 88)

    t_h1_t1 = halt_fixed(n_total, 1)
    t_h1_t8 = halt_fixed(n_total, args.t_cap)
    t_h2 = halt_confidence(conf_cap, theta_star, args.t_cap)
    t_h4 = halt_convergence(delta, eps_star, args.t_cap)
    t_h5 = halt_pabee(preds_cap, k=3, t_cap=args.t_cap)

    # Stable oracle across 16 steps (stably correct if both t and t+1 are correct)
    correct_mat = preds_all == labels[:, None]
    stable_ok = correct_mat[:, :-1] & correct_mat[:, 1:]
    has_stable = stable_ok.any(axis=1)
    oracle_t = np.where(has_stable, stable_ok.argmax(axis=1) + 1, 16)

    def summarize_rule(name: str, t_arr: np.ndarray, lgt: np.ndarray, lbl: np.ndarray, compute_ece: bool = True):
        pr = np.argmax(lgt, axis=-1)
        final_p = pr[np.arange(len(lbl)), t_arr - 1]
        acc_cl = float((final_p[mask_clean] == lbl[mask_clean]).mean() * 100.0)
        acc_c10 = float((final_p[mask_c10c] == lbl[mask_c10c]).mean() * 100.0)
        acc_s5 = float((final_p[mask_sev5] == lbl[mask_sev5]).mean() * 100.0)
        st_cl = float(t_arr[mask_clean].mean())
        st_c10 = float(t_arr[mask_c10c].mean())
        ece_s = f"{calc_ece(lgt[mask_c10c, t_arr[mask_c10c] - 1], lbl[mask_c10c], args.n_bins):5.2f}" if compute_ece else "  --"
        print(f"{name:<32} | {acc_cl:5.2f} | {acc_c10:6.2f} | {acc_s5:5.2f} | {st_cl:5.2f} | {st_c10:6.2f} | {ece_s}")

    # 2. Table 2: Main Results
    print(f"\n[Table 2] Main Results (T_cap={args.t_cap}, seed 0, ECE n_bins={args.n_bins})")
    print("-" * 82)
    print(f"{'Method':<32} | Clean | C-10-C | Sev.5 | St.Cl | St.C10 | ECE(%)")
    print("-" * 82)

    unrolled_path = find_npz(ckpt_dir, "unrolled_seed0")
    if unrolled_path:
        du = np.load(unrolled_path)
        summarize_rule("Unrolled CNN (8 unshared)", halt_fixed(len(du["label"]), args.t_cap), du["logits"].astype(np.float32), du["label"])
    summarize_rule("Shared + H1, T=1", t_h1_t1, logits, labels)
    summarize_rule(f"Shared + H1, T={args.t_cap}", t_h1_t8, logits, labels)
    print("-" * 82)
    summarize_rule("Shared + H2 Confidence", t_h2, logits, labels)

    act_path = find_npz(ckpt_dir, "act_seed0")
    c_h3_c10c = None
    t_h3 = None
    if act_path:
        da = np.load(act_path)
        if "halt" in da:
            cum_max = float(np.cumsum(da["halt"][mask_val, :args.t_cap], axis=1).max())
            act_th = bisection_threshold(
                lambda th: halt_act(da["halt"][mask_val], th, args.t_cap),
                budget_b, 0.001, cum_max, increasing_with_thresh=True,
            )
            t_h3 = halt_act(da["halt"], act_th, args.t_cap)
            lg_act = da["logits"].astype(np.float32)
            summarize_rule("Shared + H3 ACT", t_h3, lg_act, da["label"])
            if np.array_equal(da["label"], labels):
                c_h3_c10c = (np.argmax(lg_act, axis=-1)[idx_all, t_h3 - 1] == labels)[mask_c10c]

    summarize_rule("Shared + H5 PABEE (k=3)", t_h5, logits, labels)
    summarize_rule("Shared + H4 Convergence (ours)", t_h4, logits, labels)
    print("-" * 82)
    summarize_rule("Stable oracle", oracle_t, logits, labels, compute_ece=False)
    print("-" * 82)

    # Multi-seed summary if seeds 1 and 2 exist
    for base_exp in ["shared", "unrolled", "A3a"]:
        cl_list, c10_list = [], []
        for sd in [0, 1, 2]:
            sp = find_npz(ckpt_dir, f"{base_exp}_seed{sd}")
            if sp:
                ds = np.load(sp)
                pr = np.argmax(ds["logits"][:, args.t_cap - 1], axis=-1)
                m_cl = ds["split"] == 1
                m_c10 = (ds["split"] == 2) & (ds["corruption"] >= 1) & (ds["corruption"] <= 15)
                cl_list.append(float((pr[m_cl] == ds["label"][m_cl]).mean() * 100.0))
                c10_list.append(float((pr[m_c10] == ds["label"][m_c10]).mean() * 100.0))
        if len(cl_list) == 3:
            print(f"Multi-seed {base_exp:<10} (3 seeds): Clean = {np.mean(cl_list):.2f} +- {np.std(cl_list, ddof=1):.2f}%, "
                  f"C-10-C = {np.mean(c10_list):.2f} +- {np.std(c10_list, ddof=1):.2f}%")

    # H2 consistency check
    diff_clean = int((preds_all[mask_clean, t_h2[mask_clean] - 1] != preds_all[mask_clean, 7]).sum())
    diff_c10c = int((preds_all[mask_c10c, t_h2[mask_c10c] - 1] != preds_all[mask_c10c, 7]).sum())
    print(f"\n[H2 vs T=8 Consistency] Clean diff: {diff_clean}/{mask_clean.sum()} | C-10-C diff: {diff_c10c}/{mask_c10c.sum()}")

    # 3. Table 3: Paired Bootstrap 95% CIs
    print(f"\n[Table 3] Paired Bootstrap Differences on CIFAR-10-C ({args.n_boot} resamples)")
    print("-" * 55)
    c_h4 = (preds_all[idx_all, t_h4 - 1] == labels)[mask_c10c]
    c_h2 = (preds_all[idx_all, t_h2 - 1] == labels)[mask_c10c]
    c_h5 = (preds_all[idx_all, t_h5 - 1] == labels)[mask_c10c]
    c_t3 = (preds_all[:, 2] == labels)[mask_c10c]

    comps = [("H4 - H2", c_h2), ("H4 - H5 (PABEE)", c_h5), ("H4 - fixed T=3", c_t3)]
    if c_h3_c10c is not None:
        comps.insert(1, ("H4 - H3 (ACT)", c_h3_c10c))

    for cname, cb in comps:
        dm, lo, hi = fast_paired_bootstrap_ci(c_h4, cb, args.n_boot, args.seed)
        print(f"  {cname:<18}: {dm:+6.2f}%  [{lo:+6.2f}, {hi:+6.2f}]")

    # 4. RQ1: Mean steps per severity
    print("\n[RQ1] Mean Inferred Steps by Corruption Severity (0=Clean .. 5=Sev.5)")
    print("-" * 62)
    print(f"{'Severity':<12} | {'H2 Conf':>8} | {'H3 ACT':>8} | {'H5 PABEE':>8} | {'H4 Conv':>8}")
    print("-" * 62)
    for s in range(6):
        ms = mask_clean if s == 0 else (mask_c10c & (sevs == s))
        h3_str = f"{t_h3[ms].mean():8.2f}" if t_h3 is not None else "      --"
        print(f"Sev {s:<8} | {t_h2[ms].mean():8.2f} | {h3_str} | {t_h5[ms].mean():8.2f} | {t_h4[ms].mean():8.2f}")

    # 5. RQ2: Fixed-step accuracy T=1..16
    print("\n[RQ2] Fixed-Depth Accuracy T=1..16 (Shared Model)")
    print("-" * 48)
    for step in range(1, 17):
        pr_t = preds_all[:, step - 1]
        a_cl = (pr_t[mask_clean] == labels[mask_clean]).mean() * 100.0
        a_s3 = (pr_t[mask_sev3] == labels[mask_sev3]).mean() * 100.0
        a_s5 = (pr_t[mask_sev5] == labels[mask_sev5]).mean() * 100.0
        print(f"T={step:2d} | Clean: {a_cl:5.2f}% | Sev.3: {a_s3:5.2f}% | Sev.5: {a_s5:5.2f}%")

    # 6. RQ3: Per-step ECE
    print(f"\n[RQ3] Per-step ECE (n_bins={args.n_bins}) on Clean vs Severity 5")
    print("-" * 42)
    for step in range(1, args.t_cap + 1):
        e_cl = calc_ece(logits[mask_clean, step - 1], labels[mask_clean], args.n_bins)
        e_s5 = calc_ece(logits[mask_sev5, step - 1], labels[mask_sev5], args.n_bins)
        print(f"Step {step} | Clean ECE: {e_cl:5.2f}% | Sev.5 ECE: {e_s5:5.2f}%")

    # 7. RQ5: Halting outcome decomposition
    print("\n[RQ5] Outcome Decomposition on CIFAR-10-C (%)")
    print("-" * 68)
    print(f"{'Rule':<16} | {'Proper':>8} | {'Overthink':>10} | {'Underthink':>11} | {'Incapable':>10}")
    print("-" * 68)
    rq5_rules = [("H2 Conf", t_h2, preds_all), ("H5 PABEE", t_h5, preds_all), ("H4 Conv", t_h4, preds_all)]
    if act_path and t_h3 is not None:
        da = np.load(act_path)
        pr_act = np.argmax(da["logits"].astype(np.float32), axis=-1)
        rq5_rules.insert(1, ("H3 ACT", t_h3, pr_act))

    for rname, t_arr, pr_mat in rq5_rules:
        c_mat = pr_mat == labels[:, None]
        st_ok = c_mat[:, :-1] & c_mat[:, 1:]
        has_st = st_ok.any(axis=1)
        orc = np.where(has_st, st_ok.argmax(axis=1) + 1, 16)
        proper = c_mat[idx_all, t_arr - 1][mask_c10c]
        over = (~proper) & has_st[mask_c10c] & (orc[mask_c10c] < t_arr[mask_c10c])
        under = (~proper) & (~over) & has_st[mask_c10c] & (orc[mask_c10c] > t_arr[mask_c10c])
        incap = ~(proper | over | under)
        print(f"{rname:<16} | {proper.mean()*100:7.2f}% | {over.mean()*100:9.2f}% | "
              f"{under.mean()*100:10.2f}% | {incap.mean()*100:9.2f}%")

    # 8. Table 4: Ablations (A1-A6 + A8 variants)
    print("\n[Table 4] Architectural & Training Ablations")
    print("-" * 58)
    abl_specs = [
        ("A1_seed0", 8, "A1 lambda=0 (T=8)"),
        ("A3a_seed0", 8, "A3a Per-step BN (T=8)"),
        ("A3b_seed0", 8, "A3b Early BN (T=8)"),
        ("A4_seed0", 8, "A4 No x0 recall (T=8)"),
        ("A4_seed0", 16, "A4 No x0 recall (T=16)"),
        ("A5_uniform_seed0", 8, "A5 Uniform loss (T=8)"),
        ("A5_last_seed0", 8, "A5 Last-step loss (T=8)"),
        ("A6_t4_seed0", 4, "A6 T_max=4 (T=4)"),
        ("A6_t12_seed0", 12, "A6 T_max=12 (T=12)"),
    ]
    for run_id, eval_t, label_txt in abl_specs:
        ap = find_npz(ckpt_dir, run_id)
        if ap:
            da = np.load(ap)
            pr = np.argmax(da["logits"][:, eval_t - 1], axis=-1)
            m_cl = da["split"] == 1
            m_c10 = (da["split"] == 2) & (da["corruption"] >= 1) & (da["corruption"] <= 15)
            m_s5 = m_c10 & (da["severity"] == 5)
            print(f"{label_txt:<26} | Clean: {(pr[m_cl]==da['label'][m_cl]).mean()*100:5.2f}% | "
                  f"C-10-C: {(pr[m_c10]==da['label'][m_c10]).mean()*100:5.2f}% | "
                  f"Sev.5: {(pr[m_s5]==da['label'][m_s5]).mean()*100:5.2f}%")

    # A8 Training-free variants at budget B
    print("\n[Table 4 bottom] Training-Free Halting Variants at Budget B")
    print("-" * 58)
    def eval_a8(name: str, step_fn, inc_thresh: bool, lo: float, hi: float):
        th = bisection_threshold(lambda v: step_fn(v, mask_val), budget_b, lo, hi, inc_thresh)
        tau = step_fn(th, np.ones(n_total, dtype=bool))
        fp = preds_all[idx_all, tau - 1]
        print(f"{name:<28} | Clean: {(fp[mask_clean]==labels[mask_clean]).mean()*100:5.2f}% | "
              f"C-10-C: {(fp[mask_c10c]==labels[mask_c10c]).mean()*100:5.2f}% | "
              f"Sev.5: {(fp[mask_sev5]==labels[mask_sev5]).mean()*100:5.2f}%")

    eval_a8("H4 one-step (delta_t < eps)",
            lambda ep, m: np.where((delta[m, 1:8] < ep).any(1), (delta[m, 1:8] < ep).argmax(1) + 2, 8),
            False, 1e-3, 1.0)
    eval_a8("H4 max (max_2step < eps)",
            lambda ep, m: np.where((np.maximum(delta[m, 1:8], delta[m, :7]) < ep).any(1),
                                   (np.maximum(delta[m, 1:8], delta[m, :7]) < ep).argmax(1) + 2, 8),
            False, 1e-3, 1.0)
    if raw_delta is not None:
        eval_a8("H4 raw relative change",
                lambda ep, m: np.where((raw_delta[m, 1:8] < ep).any(1), (raw_delta[m, 1:8] < ep).argmax(1) + 2, 8),
                False, 1e-4, 0.5)
    eval_a8("H2 two-step window",
            lambda th, m: np.where(((conf_cap[m, 1:8] >= th) & (conf_cap[m, :7] >= th)).any(1),
                                   ((conf_cap[m, 1:8] >= th) & (conf_cap[m, :7] >= th)).argmax(1) + 2, 8),
            True, 0.5, 0.9999)


if __name__ == "__main__":
    main()
