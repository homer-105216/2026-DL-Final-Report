"""深度學習期末專題（MIS583 第 9 組）：訓練、前導檢查 (G1~G3) 與結果匯出腳本 (train.py)

支援功能：
1. 組員 2 所有實驗的一鍵訓練：
   - 前導實驗 (20 epochs + G1~G3 檢查): python train.py --exp pilot --seed 0
   - 共享 CNN 主模型 (含 T=1, T=8)    : python train.py --exp shared --seed 0
   - 展開式 CNN 對照組 (Unrolled)     : python train.py --exp unrolled --seed 0
   - A3a (Stage 3 每步一組 BN)        : python train.py --exp A3a --seed 0
   - A3b (淺層改回 BN)                : python train.py --exp A3b --seed 0
   - A4  (移除 x0 Recall)             : python train.py --exp A4 --seed 0
   - A5  (均勻權重 / 只算最後一步)    : python train.py --exp A5_uniform --seed 0
                                        python train.py --exp A5_last --seed 0
   - A6  (T_max = 4 / 12)             : python train.py --exp A6_t4 --seed 0
                                        python train.py --exp A6_t12 --seed 0
2. Colab 斷線自動續傳：每個 epoch 自動儲存 last.pt 與 history.json 至 Google Drive（或指定目錄），
   重新執行相同指令會自動從上次中斷的 epoch 接續訓練。
3. 自動執行 11/8 三項閘門檢查（G1: δ_t 收斂且範數穩定、G2: T=8 勝 T=1、G3: T=16 外推不崩潰）。
4. 支援 --export_npz 一鍵匯出第四節規格的 16 步中間結果壓縮檔 (.npz)。
5. 支援 --smoke_test 在本機無資料集環境下以隨機假資料快速驗證全流程無 Bug。
"""

import argparse
import hashlib
import json
import math
import pickle
import random
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from models import RecurrentDepthNet, build_model_from_exp, count_parameters


def set_seed(seed: int) -> None:
    """固定所有亂數種子以確保可重現性。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def get_step_weights(t_max: int, mode: str, device: torch.device) -> torch.Tensor:
    """計算每一步的分類損失權重 w_t（確保總和為 1）。
    - linear    : w_t = t / sum(1..T_max)（預設，R7）
    - uniform   : w_t = 1 / T_max（消融 A5）
    - last_only : 僅最後一步為 1，其餘為 0（消融 A5）
    """
    mode = mode.lower()
    if mode == "linear":
        w = torch.arange(1, t_max + 1, dtype=torch.float32, device=device)
        return w / w.sum()
    elif mode == "uniform":
        return torch.full((t_max,), 1.0 / t_max, dtype=torch.float32, device=device)
    elif mode == "last_only":
        w = torch.zeros(t_max, dtype=torch.float32, device=device)
        w[-1] = 1.0
        return w
    else:
        raise ValueError(f"未知的 loss_weights 模式: {mode}")


def compute_act_probabilities(
    halting_scores: List[torch.Tensor], eps: float = 0.01
) -> Tuple[torch.Tensor, torch.Tensor]:
    """依 Graves (2016) 計算 H3 (ACT) 每步停止機率 p_t [N, T] 與 ponder cost [N]。"""
    g = torch.stack(halting_scores, dim=1)  # [N, T]
    N, T = g.shape
    device = g.device
    threshold = 1.0 - eps

    cum_prob = torch.zeros(N, device=device, dtype=g.dtype)
    halted = torch.zeros(N, device=device, dtype=torch.bool)
    p_list = []

    for t in range(T):
        if t == T - 1:
            # 最後一步直接分配所有剩餘機率
            p_t = torch.where(halted, torch.zeros_like(cum_prob), 1.0 - cum_prob)
        else:
            g_t = g[:, t]
            will_halt = (~halted) & ((cum_prob + g_t) >= threshold)
            still_running = (~halted) & (~will_halt)
            p_t = torch.zeros_like(cum_prob)
            p_t = torch.where(will_halt, 1.0 - cum_prob, p_t)
            p_t = torch.where(still_running, g_t, p_t)
            cum_prob = cum_prob + p_t
            halted = halted | will_halt
        p_list.append(p_t)

    p = torch.stack(p_list, dim=1)  # [N, T]，每列總和為 1
    steps = torch.arange(1, T + 1, device=device, dtype=g.dtype).unsqueeze(0)
    ponder_cost = (p * steps).sum(dim=1)  # E[t]
    return p, ponder_cost


def compute_loss(
    model: RecurrentDepthNet,
    x: torch.Tensor,
    y: torch.Tensor,
    t_max: int,
    loss_weights_mode: str,
    lam: float,
    gamma: float,
    progressive: bool = False,
    act_tau: float = 0.003,
) -> Tuple[torch.Tensor, Dict[str, float], List[torch.Tensor], List[torch.Tensor]]:
    """計算總訓練損失（2.1, 2.2, 3.2 節）。
    包含：
    - 逐步加權 CE Loss (L_CE)
    - 遞減邊界收縮正則化 (L_contract)
    - 若為 H3 (ACT)，採用 F4 修正之 0.5 L_CE + 0.5 E_p[CE] + λ L_contract + τ E[t]
    """
    # A7 Progressive training：隨機選擇展開步數 T_curr in [2, t_max]
    if progressive and model.training and t_max > 2:
        t_curr = random.randint(2, t_max)
    else:
        t_curr = t_max

    out = model(x, T=t_curr)
    if model.use_act:
        logits_all, delta_all, extras = out
        halting_scores = extras["halting_scores"]
    else:
        logits_all, delta_all = out
        halting_scores = None

    w = get_step_weights(t_curr, loss_weights_mode, x.device)
    per_step_ce = [F.cross_entropy(logits_all[i], y, reduction="none") for i in range(t_curr)]
    loss_ce = sum(w[i] * per_step_ce[i].mean() for i in range(t_curr))

    # 2.2 節：遞減邊界收縮正則化 L_c = 1/(T-1) * sum_{t=2}^T ReLU(δ_t - γ * sg(δ_{t-1}))
    if t_curr > 1 and lam > 0.0:
        loss_contract = sum(
            F.relu(delta_all[i] - gamma * delta_all[i - 1].detach()).mean()
            for i in range(1, t_curr)
        ) / (t_curr - 1)
    else:
        loss_contract = torch.tensor(0.0, device=x.device)

    if model.use_act and halting_scores is not None:
        p, ponder_cost = compute_act_probabilities(halting_scores)
        ce_stack = torch.stack(per_step_ce, dim=1)  # [N, T]
        expected_ce = (p * ce_stack).sum(dim=1).mean()
        total_loss = (
            0.5 * loss_ce
            + 0.5 * expected_ce
            + lam * loss_contract
            + act_tau * ponder_cost.mean()
        )
    else:
        total_loss = loss_ce + lam * loss_contract

    metrics = {
        "loss": float(total_loss.detach().item()),
        "loss_ce": float(loss_ce.detach().item()),
        "loss_contract": float(loss_contract.detach().item()),
    }
    return total_loss, metrics, logits_all, delta_all


def adjust_learning_rate(
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step_in_epoch: int,
    steps_per_epoch: int,
    total_epochs: int,
    base_lr: float = 0.1,
    warmup_epochs: int = 5,
) -> float:
    """2.3 節：前 5 個 epoch 線性 warmup，之後 cosine 衰減至 0。"""
    current_epoch_float = epoch + (step_in_epoch + 1) / max(1, steps_per_epoch)
    if current_epoch_float <= warmup_epochs:
        lr = base_lr * (current_epoch_float / max(1e-6, warmup_epochs))
    else:
        progress = (current_epoch_float - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        progress = min(max(progress, 0.0), 1.0)
        lr = 0.5 * base_lr * (1.0 + math.cos(math.pi * progress))

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr


@torch.no_grad()
def evaluate_clean(
    model: RecurrentDepthNet,
    loader: DataLoader,
    device: torch.device,
    t_eval: int = 16,
    use_amp: bool = True,
) -> Dict[str, object]:
    """在乾淨驗證集（或測試集）上強制展開 t_eval 步（預設 16 步），
    回傳每一步的準確率、平均 δ_t、平均狀態範數 ||s_t|| 以及是否有 NaN。
    """
    model.eval()
    total = 0
    correct_per_step = np.zeros(t_eval, dtype=np.int64)
    delta_sum_per_step = np.zeros(t_eval, dtype=np.float64)
    norm_sum_per_step = np.zeros(t_eval, dtype=np.float64)
    has_nan = False

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        batch_size = y.size(0)
        total += batch_size

        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
            out = model(x, T=t_eval, return_extras=True)
            logits_all, delta_all, extras = out
            state_norms = extras["state_norms"]

        for i in range(t_eval):
            logits_i = logits_all[i]
            delta_i = delta_all[i]
            norm_i = state_norms[i]

            if torch.isnan(logits_i).any() or torch.isinf(logits_i).any() or torch.isnan(delta_i).any():
                has_nan = True

            preds = logits_i.argmax(dim=1)
            correct_per_step[i] += int((preds == y).sum().item())
            delta_sum_per_step[i] += float(delta_i.float().sum().item())
            norm_sum_per_step[i] += float(norm_i.float().sum().item())

    acc_per_step = (correct_per_step / max(1, total) * 100.0).tolist()
    delta_per_step = (delta_sum_per_step / max(1, total)).tolist()
    norm_per_step = (norm_sum_per_step / max(1, total)).tolist()

    return {
        "total": total,
        "acc_per_step": acc_per_step,       # 索引 0 為 t=1, 索引 7 為 t=8, 索引 15 為 t=16
        "delta_per_step": delta_per_step,
        "norm_per_step": norm_per_step,
        "has_nan": has_nan,
    }


def run_gate_checks(eval_res: Dict[str, object], t_max: int = 8) -> Dict[str, object]:
    """第十節：執行 11/8 的三項閘門檢查 (G1, G2, G3) 並印出診斷報告。"""
    acc = eval_res["acc_per_step"]
    delta = eval_res["delta_per_step"]
    norms = eval_res["norm_per_step"]
    has_nan = eval_res["has_nan"]

    t_idx = min(t_max - 1, len(acc) - 1)
    acc_t1 = acc[0]
    acc_tmax = acc[t_idx]
    acc_t16 = acc[-1]

    d1 = delta[0]
    dtmax = delta[t_idx]
    norm_ratio = norms[t_idx] / max(1e-8, norms[0])

    # G1：δ_t 沒有退化且主幹範數穩定（δ_1 > 0, δ_{T_max} < δ_1, 且 ||s_8|| 與 ||s_1|| 同數量級）
    g1_pass = (d1 > 0.01) and (dtmax < d1) and (0.1 <= norm_ratio <= 10.0)
    # G2：多想確實有用（T=8 的準確率比 T=1 高至少約 1 個百分點）
    g2_diff = acc_tmax - acc_t1
    g2_pass = g2_diff >= 1.0
    # G3：外推不崩潰（T=16 沒有出現 NaN，準確率沒有比 T=8 掉超過約 5 個百分點）
    g3_drop = acc_tmax - acc_t16
    g3_pass = (not has_nan) and (g3_drop <= 5.0)

    print("\n" + "=" * 72)
    print("📋 【閘門檢查報告 (Pilot Gate Checks G1 ~ G3)】")
    print("=" * 72)
    print(f"{'Step (t)':>8} | {'Val Acc (%)':>12} | {'Mean δ_t':>12} | {'Mean ||s_t||':>12}")
    print("-" * 52)
    for i in range(len(acc)):
        marker = " <-- T_max" if (i + 1) == t_max else ""
        print(f"{i + 1:>8d} | {acc[i]:>11.2f}% | {delta[i]:>12.5f} | {norms[i]:>12.2f}{marker}")
    print("-" * 72)
    print(
        f"[G1 狀態收斂與範數穩定] {'✅ PASS' if g1_pass else '⚠️ CHECK'}: "
        f"δ_1={d1:.4f} -> δ_{t_max}={dtmax:.4f} (比值 {dtmax / max(1e-8, d1):.2f}), "
        f"||s_{t_max}||/||s_1||={norm_ratio:.2f}"
    )
    print(
        f"[G2 多想確實提升準確率] {'✅ PASS' if g2_pass else '⚠️ CHECK'}: "
        f"Acc(T=1)={acc_t1:.2f}% -> Acc(T={t_max})={acc_tmax:.2f}% (提升 {g2_diff:+.2f}%)"
    )
    print(
        f"[G3 T=16 外推穩定度]   {'✅ PASS' if g3_pass else '⚠️ CHECK'}: "
        f"has_nan={has_nan}, Acc(T=16)={acc_t16:.2f}% (相較 T={t_max} 變化 {-g3_drop:+.2f}%)"
    )
    print("=" * 72 + "\n")

    return {
        "G1_pass": bool(g1_pass),
        "G2_pass": bool(g2_pass),
        "G3_pass": bool(g3_pass),
        "delta_1": d1,
        "delta_tmax": dtmax,
        "norm_ratio_tmax_to_1": norm_ratio,
        "acc_t1": acc_t1,
        "acc_tmax": acc_tmax,
        "acc_t16": acc_t16,
        "acc_gain_tmax_vs_t1": g2_diff,
        "acc_drop_t16_vs_tmax": g3_drop,
        "has_nan": bool(has_nan),
        "acc_per_step": acc,
        "delta_per_step": delta,
        "norm_per_step": norms,
    }


@torch.no_grad()
def export_eval_npz(
    model: RecurrentDepthNet,
    fp_data,
    out_path: Path,
    device: torch.device,
    t_eval: int = 16,
    batch_size: int = 512,
    num_workers: int = 2,
    use_amp: bool = True,
    include_test_corruptions: bool = True,
) -> None:
    """第四節：省時間的評估技巧 — 每張圖強制跑滿 16 步，將所有中間結果存成 fp16 壓縮 .npz。
    範圍：乾淨驗證集 (5,000) + 乾淨測試集 (10,000) + CIFAR-10-C (19 種 × 5 級 = 950,000)，共 96.5 萬張。
    額外標註 split_id: 0=val_clean, 1=test_clean, 2=cifar10c，方便區分乾淨驗證集與測試集。
    """
    model.eval()
    logits_list = []
    delta_list = []
    raw_delta_list = []
    halt_list = []
    label_list = []
    corr_list = []
    sev_list = []
    split_list = []  # 0: clean_val, 1: clean_test, 2: cifar10c

    def run_dataset(ds, corr_id: int, sev: int, split_id: int, desc: str):
        loader = fp_data.make_loader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
                out = model(x, T=t_eval, return_extras=True)
                logits_all, delta_all, extras = out

            # [N, T, 10] float16
            b_logits = torch.stack(logits_all, dim=1).half().cpu().numpy()
            # [N, T] float16
            b_delta = torch.stack(delta_all, dim=1).half().cpu().numpy()
            b_raw_delta = torch.stack(extras["raw_delta_all"], dim=1).half().cpu().numpy()

            logits_list.append(b_logits)
            delta_list.append(b_delta)
            raw_delta_list.append(b_raw_delta)

            if model.use_act and "halting_scores" in extras:
                b_halt = torch.stack(extras["halting_scores"], dim=1).half().cpu().numpy()
                halt_list.append(b_halt)

            n = len(y)
            label_list.append(y.numpy().astype(np.int16))
            corr_list.append(np.full(n, corr_id, dtype=np.uint8))
            sev_list.append(np.full(n, sev, dtype=np.uint8))
            split_list.append(np.full(n, split_id, dtype=np.uint8))

    print(f"📦 開始匯出 {t_eval} 步中間結果至 {out_path} ...")
    t0 = time.time()

    # 1. 乾淨驗證集 (5,000 張) & 乾淨測試集 (10,000 張)
    print("  -> [1/3] 評估乾淨驗證集 (5,000 張) 與乾淨測試集 (10,000 張)...")
    run_dataset(fp_data.val_set(), corr_id=0, sev=0, split_id=0, desc="val_clean")
    run_dataset(fp_data.test_set(), corr_id=0, sev=0, split_id=1, desc="test_clean")

    # 2. 4 種驗證用雜訊 (4 x 5 x 10,000 = 200,000 張)
    print("  -> [2/3] 評估 4 種驗證用雜訊 (val_corruptions, 200,000 張)...")
    for name, cid, s, ds in fp_data.iter_cifar10c(split="val", allow_test=False):
        run_dataset(ds, corr_id=cid, sev=s, split_id=2, desc=f"{name}_s{s}")

    # 3. 15 種測試用雜訊 (15 x 5 x 10,000 = 750,000 張)
    if include_test_corruptions:
        print("  -> [3/3] 評估 15 種標準測試雜訊 (test_corruptions, 750,000 張)...")
        for name, cid, s, ds in fp_data.iter_cifar10c(split="test", allow_test=True):
            run_dataset(ds, corr_id=cid, sev=s, split_id=2, desc=f"{name}_s{s}")

    save_dict = {
        "logits": np.concatenate(logits_list, axis=0),
        "delta": np.concatenate(delta_list, axis=0),
        "raw_delta": np.concatenate(raw_delta_list, axis=0),
        "label": np.concatenate(label_list, axis=0),
        "corruption": np.concatenate(corr_list, axis=0),
        "severity": np.concatenate(sev_list, axis=0),
        "split": np.concatenate(split_list, axis=0),  # 0=val_clean, 1=test_clean, 2=cifar10c
    }
    if halt_list:
        save_dict["halt"] = np.concatenate(halt_list, axis=0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **save_dict)
    elapsed = time.time() - t0
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"✅ 匯出完成！共 {len(save_dict['label'])} 張圖，檔案大小 {size_mb:.1f} MB，耗時 {elapsed / 60:.1f} 分鐘。")


def _md5sum(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _is_verified(path: Path, expected_md5: str) -> bool:
    if not path.exists():
        return False
    marker = path.with_name(path.name + ".md5ok")
    if marker.exists():
        try:
            info = json.loads(marker.read_text(encoding="utf-8"))
            if info.get("md5") == expected_md5 and info.get("size") == path.stat().st_size:
                return True
        except Exception:
            pass
    ok = _md5sum(path) == expected_md5
    if ok:
        marker.write_text(json.dumps({"md5": expected_md5, "size": path.stat().st_size}), encoding="utf-8")
    return ok


def ensure_data_ready(data_root: Path, project_dir: Path, meta_file: str, need_cifar10c: bool = False) -> None:
    """自動確保資料集已下載、快取至雲端 (project_dir/data_cache)、解壓至 data_root，
    並自動產生與 01_data_download.ipynb 100% 相同的 splits/cifar10_train45k_val5k_seed0.npz。
    """
    meta_path = project_dir / meta_file
    if not meta_path.exists():
        raise FileNotFoundError(f"找不到 {meta_path}，請確認 --project_dir 路徑是否正確。")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    cache_dir = project_dir / "data_cache"
    split_dir = project_dir / "splits"
    cache_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)
    data_root.mkdir(parents=True, exist_ok=True)

    def fetch_and_extract(key: str, filename: str, target_subdir: str):
        target_dir = data_root / target_subdir
        if target_dir.exists() and any(target_dir.iterdir()):
            return
        src_info = meta["sources"][key]
        url, expected_md5 = src_info["url"], src_info["md5"]
        cached_archive = cache_dir / filename

        if not _is_verified(cached_archive, expected_md5):
            print(f"⬇️  正在下載 {filename} 至雲端快取 {cached_archive} ...")
            tmp_archive = cached_archive.with_name(filename + ".part")
            urllib.request.urlretrieve(url, tmp_archive)
            got_md5 = _md5sum(tmp_archive)
            if got_md5 != expected_md5:
                tmp_archive.unlink(missing_ok=True)
                raise RuntimeError(f"{filename} MD5 驗證失敗 (得到 {got_md5}，預期 {expected_md5})")
            tmp_archive.replace(cached_archive)
            cached_archive.with_name(filename + ".md5ok").write_text(
                json.dumps({"md5": expected_md5, "size": cached_archive.stat().st_size}),
                encoding="utf-8",
            )
            print(f"✅ 下載並快取完成：{cached_archive}")
        else:
            print(f"✓ 使用雲端快取壓縮檔：{cached_archive}")

        print(f"📂 正在解壓縮 {filename} -> {data_root} ...")
        with tarfile.open(cached_archive) as tar:
            if hasattr(tarfile, "data_filter"):
                tar.extractall(data_root, filter="data")
            else:
                tar.extractall(data_root)
        print(f"✅ 解壓縮完成：{target_dir}")

    # 1. 確保 CIFAR-10 已解壓至 data_root/cifar-10-batches-py
    fetch_and_extract("cifar10", "cifar-10-python.tar.gz", "cifar-10-batches-py")

    # 2. 若需要匯出 .npz，確保 CIFAR-10-C 已解壓至 data_root/CIFAR-10-C
    if need_cifar10c:
        fetch_and_extract("cifar10c", "CIFAR-10-C.tar", "CIFAR-10-C")

    # 3. 確保 splits/cifar10_train45k_val5k_seed0.npz 存在（若無則依相同 seed=0 自動產生）
    split_path = split_dir / meta["split_file"]
    if not split_path.exists():
        print(f"⚙️  自動產生訓練/驗證切分索引檔：{split_path} (seed={meta['split_seed']})...")
        c10_dir = data_root / "cifar-10-batches-py"
        labels = []
        for i in range(1, 6):
            with open(c10_dir / f"data_batch_{i}", "rb") as f:
                d = pickle.load(f, encoding="bytes")
            labels.append(np.asarray(d[b"labels"], dtype=np.int64))
        y_train_full = np.concatenate(labels)
        label_hash = hashlib.md5(y_train_full.tobytes()).hexdigest()

        rng = np.random.default_rng(meta["split_seed"])
        val_per_class = meta["n_val"] // 10
        val_idx = np.sort(
            np.concatenate(
                [rng.permutation(np.flatnonzero(y_train_full == c))[:val_per_class] for c in range(10)]
            )
        )
        train_idx = np.setdiff1d(np.arange(len(y_train_full)), val_idx)
        np.savez(split_path, train_idx=train_idx, val_idx=val_idx, seed=meta["split_seed"], label_md5=label_hash)
        print(f"✅ 切分檔已產生：訓練集 {len(train_idx)} 張 / 驗證集 {len(val_idx)} 張")


def build_dataloaders(args):
    """載入真實 CIFAR-10 資料集，或於 --smoke_test 時建立隨機假資料。"""
    if args.smoke_test:
        print("🧪 [Smoke Test 模式] 使用隨機合成假資料驗證訓練與評估管線...")
        x_tr = torch.randn(64, 3, 32, 32)
        y_tr = torch.randint(0, 10, (64,))
        x_va = torch.randn(32, 3, 32, 32)
        y_va = torch.randint(0, 10, (32,))
        train_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=16, shuffle=True, drop_last=True)
        val_loader = DataLoader(TensorDataset(x_va, y_va), batch_size=16, shuffle=False)
        test_loader = val_loader
        return None, {"train": train_loader, "val": val_loader, "test": test_loader}

    ensure_data_ready(
        data_root=Path(args.data_root),
        project_dir=Path(args.project_dir),
        meta_file=args.meta_file,
        need_cifar10c=args.export_npz,
    )

    from fp_data import FinalProjectData

    fp = FinalProjectData(
        data_root=args.data_root,
        project_dir=args.project_dir,
        meta_file=args.meta_file,
    )
    loaders = fp.loaders(
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
    )
    return fp, loaders


def parse_args():
    parser = argparse.ArgumentParser(description="MIS583 第 9 組 — 深度學習期末專題訓練腳本")
    parser.add_argument(
        "--exp",
        type=str,
        default="shared",
        choices=[
            "pilot",
            "shared",
            "unrolled",
            "A3a",
            "A3b",
            "A4",
            "A5_uniform",
            "A5_last",
            "A6_t4",
            "A6_t12",
            "A1",
            "A2_lam001",
            "A2_lam1",
            "A2_gam07",
            "A2_gam09",
            "A7",
            "act",
        ],
        help="實驗代號（預設: shared）",
    )
    parser.add_argument("--seed", type=int, default=0, help="亂數種子 (0, 1, 2)")
    parser.add_argument("--epochs", type=int, default=None, help="覆寫訓練 epoch 數（預設依 exp 自動決定：pilot=20, 其餘=200）")
    parser.add_argument("--batch_size", type=int, default=128, help="訓練 batch size（預設: 128）")
    parser.add_argument("--eval_batch_size", type=int, default=512, help="評估 batch size（預設: 512）")
    parser.add_argument("--lr", type=float, default=0.1, help="初始學習率（預設: 0.1）")
    parser.add_argument("--warmup_epochs", type=int, default=5, help="線性 warmup epoch 數（預設: 5）")
    parser.add_argument("--weight_decay", type=float, default=5e-4, help="Weight decay（預設: 5e-4）")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪上限（預設: 1.0，前 5 epoch 自動監控）")
    parser.add_argument("--lam", type=float, default=None, help="覆寫收縮正則化權重 λ")
    parser.add_argument("--gamma", type=float, default=None, help="覆寫收縮率 γ")
    parser.add_argument("--t_max", type=int, default=None, help="覆寫訓練展開步數 T_max")
    parser.add_argument("--act_tau", type=float, default=None, help="覆寫 ACT ponder cost 權重 τ")
    parser.add_argument("--data_root", type=str, default="/content/data", help="CIFAR-10 / CIFAR-10-C 資料根目錄")
    parser.add_argument("--project_dir", type=str, default=".", help="專案目錄（含 data_meta.json 與 splits/）")
    parser.add_argument("--meta_file", type=str, default="data_meta.json", help="meta 檔案名稱")
    parser.add_argument("--save_dir", type=str, default="./checkpoints", help="模型與紀錄儲存目錄（Colab 可指向 Google Drive）")
    parser.add_argument("--num_workers", type=int, default=2, help="DataLoader num_workers")
    parser.add_argument("--no_amp", action="store_true", help="停用混合精度訓練 (AMP)")
    parser.add_argument("--no_resume", action="store_true", help="忽略既有 checkpoint，強制從頭訓練")
    parser.add_argument("--eval_only", action="store_true", help="不訓練，直接載入 best.pt 進行閘門檢查與評估")
    parser.add_argument("--export_npz", action="store_true", help="訓練完成後匯出 16 步中間結果 (.npz)")
    parser.add_argument("--smoke_test", action="store_true", help="使用合成假資料快速測試程式流程")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and (device.type == "cuda")

    # 1. 建立模型與讀取實驗預設配置
    model, cfg = build_model_from_exp(args.exp)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.lam is not None:
        cfg["lam"] = args.lam
    if args.gamma is not None:
        cfg["gamma"] = args.gamma
    if args.t_max is not None:
        cfg["t_max"] = args.t_max
    if args.act_tau is not None:
        cfg["act_tau"] = args.act_tau
    if args.smoke_test and args.epochs is None:
        cfg["epochs"] = 2
        args.warmup_epochs = 1

    model = model.to(device)
    total_params, stage3_params = count_parameters(model)

    run_name = f"{args.exp}_seed{args.seed}"
    exp_dir = Path(args.save_dir) / run_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"🚀 啟動實驗: {run_name} | 裝置: {device} | AMP: {use_amp}")
    print(f"📊 參數量: 總計 {total_params / 1e6:.2f}M (Stage 3: {stage3_params / 1e6:.2f}M)")
    print(
        f"⚙️  設定: mode={cfg['mode']}, front_norm={cfg['front_norm']}, "
        f"stage3_norm={cfg['stage3_norm']}, recall={cfg['use_recall']}, "
        f"T_max={cfg['t_max']}, weights={cfg['loss_weights']}, λ={cfg['lam']}, γ={cfg['gamma']}, "
        f"epochs={cfg['epochs']}"
    )
    print("=" * 72)

    # 2. 載入資料集
    fp_data, loaders = build_dataloaders(args)
    train_loader = loaders["train"]
    val_loader = loaders["val"]

    # 3. 建立 Optimizer 與 GradScaler
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # 4. 檢查是否有可續傳的 Checkpoint
    last_ckpt_path = exp_dir / "last.pt"
    best_ckpt_path = exp_dir / "best.pt"
    history_path = exp_dir / "history.json"

    start_epoch = 0
    best_val_acc = 0.0
    grad_clip_norm = args.grad_clip
    history: List[Dict[str, object]] = []

    if not args.no_resume and last_ckpt_path.exists() and not args.eval_only:
        print(f"🔄 偵測到既有進度 {last_ckpt_path}，正在自動恢復訓練...")
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt and use_amp:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_val_acc = ckpt.get("best_val_acc", 0.0)
        grad_clip_norm = ckpt.get("grad_clip_norm", args.grad_clip)
        history = ckpt.get("history", [])
        print(f"✅ 已恢復至 Epoch {start_epoch}/{cfg['epochs']} (目前最佳驗證準確率: {best_val_acc:.2f}%)")

    # 5. 訓練迴圈
    total_epochs = cfg["epochs"]
    t_max = cfg["t_max"]

    if not args.eval_only and start_epoch < total_epochs:
        for epoch in range(start_epoch, total_epochs):
            model.train()
            epoch_t0 = time.time()
            loss_sum = 0.0
            ce_sum = 0.0
            contract_sum = 0.0
            correct_t1 = 0
            correct_tmax = 0
            total_samples = 0

            grad_norms_before_clip: List[float] = []
            clipped_steps = 0

            steps_per_epoch = len(train_loader)
            for step_idx, (x, y) in enumerate(train_loader):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                lr = adjust_learning_rate(
                    optimizer,
                    epoch=epoch,
                    step_in_epoch=step_idx,
                    steps_per_epoch=steps_per_epoch,
                    total_epochs=total_epochs,
                    base_lr=args.lr,
                    warmup_epochs=args.warmup_epochs,
                )

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss, metrics, logits_all, _ = compute_loss(
                        model=model,
                        x=x,
                        y=y,
                        t_max=t_max,
                        loss_weights_mode=cfg["loss_weights"],
                        lam=cfg["lam"],
                        gamma=cfg["gamma"],
                        progressive=cfg["progressive"],
                        act_tau=cfg["act_tau"],
                    )

                if torch.isnan(loss) or torch.isinf(loss):
                    print(
                        f"⚠️ [Epoch {epoch + 1}, Step {step_idx}] Loss 出現 NaN/Inf！略過此批次更新以保護權重..."
                    )
                    continue

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)

                total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                if torch.isnan(total_norm) or torch.isinf(total_norm):
                    print(
                        f"⚠️ [Epoch {epoch + 1}, Step {step_idx}] 梯度範數為 NaN/Inf ({total_norm})！略過此步更新..."
                    )
                    optimizer.zero_grad(set_to_none=True)
                    scaler.update()
                    continue

                total_norm_val = float(total_norm.item())
                if total_norm_val > grad_clip_norm:
                    clipped_steps += 1
                if epoch < 5:
                    grad_norms_before_clip.append(total_norm_val)

                scaler.step(optimizer)
                scaler.update()

                bs = y.size(0)
                total_samples += bs
                loss_sum += metrics["loss"] * bs
                ce_sum += metrics["loss_ce"] * bs
                contract_sum += metrics["loss_contract"] * bs

                correct_t1 += int((logits_all[0].detach().argmax(dim=1) == y).sum().item())
                correct_tmax += int((logits_all[-1].detach().argmax(dim=1) == y).sum().item())

            # R10 規範：前 5 個 epoch 監控梯度範數，若大部分步驟 (>50%) 被裁剪，自動放寬到 5.0
            clip_ratio = clipped_steps / max(1, steps_per_epoch)
            mean_grad_norm = float(np.mean(grad_norms_before_clip)) if grad_norms_before_clip else 0.0
            if epoch < 5 and clip_ratio > 0.5 and grad_clip_norm < 5.0:
                print(
                    f"⚠️ [Epoch {epoch + 1}] 裁剪比例達 {clip_ratio * 100:.1f}% "
                    f"(平均梯度範數 {mean_grad_norm:.2f})，依 2.3 節規範自動將 grad_clip 放寬至 5.0"
                )
                grad_clip_norm = 5.0

            # 驗證集評估（平時展開 max(t_max, 8) 步，最後一個 epoch 或每 10 epoch 展開 16 步）
            eval_steps = 16 if ((epoch + 1) == total_epochs or (epoch + 1) % 10 == 0) else max(t_max, 8)
            val_res = evaluate_clean(model, val_loader, device, t_eval=eval_steps, use_amp=use_amp)
            val_acc_t1 = val_res["acc_per_step"][0]
            val_acc_tmax = val_res["acc_per_step"][min(t_max - 1, len(val_res["acc_per_step"]) - 1)]
            val_d1 = val_res["delta_per_step"][0]
            val_dtmax = val_res["delta_per_step"][min(t_max - 1, len(val_res["delta_per_step"]) - 1)]

            epoch_time = time.time() - epoch_t0
            train_loss = loss_sum / max(1, total_samples)
            train_ce = ce_sum / max(1, total_samples)
            train_contract = contract_sum / max(1, total_samples)
            train_acc_t1 = correct_t1 / max(1, total_samples) * 100.0
            train_acc_tmax = correct_tmax / max(1, total_samples) * 100.0

            log_entry = {
                "epoch": epoch + 1,
                "lr": lr,
                "train_loss": train_loss,
                "train_ce": train_ce,
                "train_contract": train_contract,
                "train_acc_t1": train_acc_t1,
                "train_acc_tmax": train_acc_tmax,
                "val_acc_t1": val_acc_t1,
                "val_acc_tmax": val_acc_tmax,
                "val_delta_t1": val_d1,
                "val_delta_tmax": val_dtmax,
                "clip_ratio": clip_ratio,
                "grad_clip_norm": grad_clip_norm,
                "epoch_time_sec": epoch_time,
            }
            history.append(log_entry)

            is_best = (not val_res["has_nan"]) and (val_acc_tmax >= best_val_acc)
            if is_best:
                best_val_acc = val_acc_tmax

            ckpt_payload = {
                "epoch": epoch,
                "exp": args.exp,
                "seed": args.seed,
                "cfg": cfg,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "best_val_acc": best_val_acc,
                "grad_clip_norm": grad_clip_norm,
                "history": history,
            }
            torch.save(ckpt_payload, last_ckpt_path)
            if is_best:
                torch.save(ckpt_payload, best_ckpt_path)
            history_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")

            print(
                f"Epoch [{epoch + 1:03d}/{total_epochs:03d}] ({epoch_time:.1f}s) | "
                f"LR: {lr:.4f} | Loss: {train_loss:.4f} (CE:{train_ce:.4f}, Con:{train_contract:.4f}) | "
                f"Val Acc T=1: {val_acc_t1:.2f}% -> T={t_max}: {val_acc_tmax:.2f}% (Best: {best_val_acc:.2f}%) | "
                f"δ_1->{t_max}: {val_d1:.3f}->{val_dtmax:.3f}"
            )

            if epoch == 0:
                est_hours = (epoch_time * total_epochs) / 3600.0
                print(
                    f"⏱️  [第一輪耗時回推 (第九節)] 單一 Epoch 耗時 {epoch_time:.1f} 秒，"
                    f"預估 {total_epochs} Epochs 總訓練時間約 {est_hours:.2f} 小時。"
                )

    # 6. 載入最佳或最終模型進行 16 步完整驗證與 G1~G3 閘門檢查
    target_ckpt = best_ckpt_path if best_ckpt_path.exists() else last_ckpt_path
    if target_ckpt.exists():
        ckpt = torch.load(target_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"\n🏅 已載入模型權重: {target_ckpt} (Epoch {ckpt['epoch'] + 1})")

    final_val_res = evaluate_clean(model, val_loader, device, t_eval=16, use_amp=use_amp)
    gate_report = run_gate_checks(final_val_res, t_max=t_max)

    # 同時評估乾淨測試集 (T=1, T=8, T=16)
    test_res = evaluate_clean(model, loaders["test"], device, t_eval=16, use_amp=use_amp)
    gate_report["clean_test_acc_per_step"] = test_res["acc_per_step"]
    print(
        f"🎯 [乾淨測試集 (Clean Test)] "
        f"Acc(T=1) = {test_res['acc_per_step'][0]:.2f}% | "
        f"Acc(T={t_max}) = {test_res['acc_per_step'][min(t_max - 1, 15)]:.2f}% | "
        f"Acc(T=16) = {test_res['acc_per_step'][15]:.2f}%"
    )

    report_path = exp_dir / "gate_check_report.json"
    report_path.write_text(json.dumps(gate_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"📝 閘門檢查與乾淨集結果已存至: {report_path}")

    # 7. 若開啟 --export_npz，將 16 步完整預測與 δ_t 存成壓縮檔
    if args.export_npz:
        if fp_data is None:
            print("⚠️ Smoke test 模式下略過 CIFAR-10-C .npz 匯出。")
        else:
            npz_path = exp_dir / f"{run_name}_16steps.npz"
            export_eval_npz(
                model=model,
                fp_data=fp_data,
                out_path=npz_path,
                device=device,
                t_eval=16,
                batch_size=args.eval_batch_size,
                num_workers=args.num_workers,
                use_amp=use_amp,
            )


if __name__ == "__main__":
    main()
