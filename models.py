"""深度學習期末專題（MIS583 第 9 組）：模型架構定義 (models.py)

完整實作 m4_cnn_v4.md 與 Proposal 規格：
- 全網路 Pre-Activation ResNet + GroupNorm (預設 32 groups)
- Stage 3 權重共享循環區塊 (SharedBlock)，支援 x0 Recall 與 F1 微小高斯初始化 (std=1e-3)
- F2 + R6 尺度無關狀態變化量計算 state_view (分母 std 切斷梯度 .detach())
- 支援組員 2 所需之所有對照組與消融實驗開關：
  * mode="shared"     : 主模型（共享 CNN，可跑任意步數 T=1, 8, 16...）
  * mode="unrolled"   : 展開式 CNN Baseline（Stage 3 為 T_max 個不共享區塊，約 15.1M 參數）
  * stage3_norm="per_step_bn" : A3a 消融（Stage 3 每步各一組 BN，第 9 步起沿用第 8 組）
  * front_norm="bn"   : A3b 消融（Stem、Stage 1、Stage 2 改用 BN，Stage 3 維持 GN）
  * use_recall=False  : A4 消融（移除 x0 拼接，只傳入 s_{t-1}）
  * use_act=True      : H3 ACT 停止單元（兩層 64 隱藏單元 MLP）
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_norm(norm_type: str, num_channels: int, groups: int = 32) -> nn.Module:
    """根據設定建立 GroupNorm 或 BatchNorm2d。"""
    norm_type = norm_type.lower()
    if norm_type == "gn":
        g = min(groups, num_channels)
        if num_channels % g != 0:
            raise ValueError(f"num_channels ({num_channels}) 無法被 groups ({g}) 整除")
        return nn.GroupNorm(g, num_channels)
    elif norm_type == "bn":
        return nn.BatchNorm2d(num_channels)
    else:
        raise ValueError(f"不支援的正規化類型: {norm_type}（請使用 'gn' 或 'bn'）")


class PreActBlock(nn.Module):
    """Pre-Activation 殘差區塊（用於 Stage 1 與 Stage 2，權重不共享）。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        norm_type: str = "gn",
        groups: int = 32,
    ):
        super().__init__()
        self.norm1 = make_norm(norm_type, in_channels, groups)
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.norm2 = make_norm(norm_type, out_channels, groups)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(
                in_channels, out_channels, kernel_size=1, stride=stride, bias=False
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.norm1(x))
        # 當有降採樣或通道數改變時，shortcut 從 pre-activated 特徵分支（標準 Pre-Act ResNet 做法）
        shortcut = self.shortcut(out) if not isinstance(self.shortcut, nn.Identity) else x
        out = self.conv1(out)
        out = self.conv2(F.relu(self.norm2(out)))
        return shortcut + out


class FrontNet(nn.Module):
    """前段特徵萃取網路（1.1 節）：
    - Stem：3x3 卷積，3 -> 64 通道 (32x32)
    - Stage 1：2 個 Pre-Act 殘差區塊，64 通道 (32x32)
    - Stage 2：2 個 Pre-Act 殘差區塊，128 通道，第一個 stride 2 (16x16)
    - 轉換層：Norm -> ReLU -> 3x3 卷積 stride 2，128 -> 256 通道 (8x8)，輸出 x0
    """

    def __init__(self, c: int = 256, norm_type: str = "gn", groups: int = 32):
        super().__init__()
        self.stem = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.stage1 = nn.Sequential(
            PreActBlock(64, 64, stride=1, norm_type=norm_type, groups=groups),
            PreActBlock(64, 64, stride=1, norm_type=norm_type, groups=groups),
        )
        self.stage2 = nn.Sequential(
            PreActBlock(64, 128, stride=2, norm_type=norm_type, groups=groups),
            PreActBlock(128, 128, stride=1, norm_type=norm_type, groups=groups),
        )
        self.trans_norm = make_norm(norm_type, 128, groups)
        self.trans_conv = nn.Conv2d(128, c, kernel_size=3, stride=2, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x0 = self.trans_conv(F.relu(self.trans_norm(x)))
        return x0


class SharedBlock(nn.Module):
    """Stage 3 的單一殘差區塊（1.2 節）。
    支援：
    - 預設 GN (stage3_norm="gn")
    - A3a 每步各一組 BN (stage3_norm="per_step_bn"，共 max_bn_steps 組，超過時沿用最後一組)
    - A4 移除 x0 拼接 (use_recall=False)
    - F1 極小高斯初始化 conv2 (std=1e-3)
    """

    def __init__(
        self,
        c: int = 256,
        groups: int = 32,
        stage3_norm: str = "gn",
        max_bn_steps: int = 8,
        use_recall: bool = True,
    ):
        super().__init__()
        self.c = c
        self.groups = groups
        self.stage3_norm = stage3_norm.lower()
        self.max_bn_steps = max_bn_steps
        self.use_recall = use_recall

        in_c = (2 * c) if use_recall else c

        if self.stage3_norm == "gn":
            self.norm1 = nn.GroupNorm(groups, in_c)
            self.norm2 = nn.GroupNorm(groups, c)
        elif self.stage3_norm == "per_step_bn":
            # A3a：每步各有一組獨立的 BN；第 9 步起（t > max_bn_steps）沿用第 8 組
            self.norm1_list = nn.ModuleList(
                [nn.BatchNorm2d(in_c) for _ in range(max_bn_steps)]
            )
            self.norm2_list = nn.ModuleList(
                [nn.BatchNorm2d(c) for _ in range(max_bn_steps)]
            )
        elif self.stage3_norm == "shared_bn":
            self.norm1 = nn.BatchNorm2d(in_c)
            self.norm2 = nn.BatchNorm2d(c)
        else:
            raise ValueError(f"不支援的 stage3_norm: {stage3_norm}")

        self.conv1 = nn.Conv2d(in_c, c, kernel_size=3, stride=1, padding=1, bias=False)
        self.conv2 = nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, bias=False)

        # F1：使用極小高斯初始化（std=1e-3），確保初始接近恆等映射，同時讓 conv1 在第 1 個 step 就有非零梯度
        nn.init.normal_(self.conv2.weight, mean=0.0, std=1e-3)

    def _apply_norm1(self, h: torch.Tensor, step_idx: int) -> torch.Tensor:
        if self.stage3_norm == "per_step_bn":
            idx = min(step_idx, self.max_bn_steps - 1)
            return self.norm1_list[idx](h)
        return self.norm1(h)

    def _apply_norm2(self, h: torch.Tensor, step_idx: int) -> torch.Tensor:
        if self.stage3_norm == "per_step_bn":
            idx = min(step_idx, self.max_bn_steps - 1)
            return self.norm2_list[idx](h)
        return self.norm2(h)

    def forward(self, s: torch.Tensor, x0: torch.Tensor, step_idx: int = 0) -> torch.Tensor:
        """step_idx 為 0-indexed（對應第 t = step_idx + 1 步）。"""
        h = torch.cat([s, x0], dim=1) if self.use_recall else s
        h = self.conv1(F.relu(self._apply_norm1(h, step_idx)))
        h = self.conv2(F.relu(self._apply_norm2(h, step_idx)))
        return s + h  # 殘差主幹不加外層 ReLU，允許正負雙向修正


class RecurrentDepthNet(nn.Module):
    """權重共享 / 展開式深度網路（2.1 節）。"""

    def __init__(
        self,
        num_classes: int = 10,
        c: int = 256,
        groups: int = 32,
        mode: str = "shared",
        unrolled_steps: int = 8,
        front_norm: str = "gn",
        stage3_norm: str = "gn",
        max_bn_steps: int = 8,
        use_recall: bool = True,
        use_act: bool = False,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.c = c
        self.groups = groups
        self.mode = mode.lower()
        self.unrolled_steps = unrolled_steps
        self.front_norm = front_norm.lower()
        self.stage3_norm = stage3_norm.lower()
        self.max_bn_steps = max_bn_steps
        self.use_recall = use_recall
        self.use_act = use_act

        # 前段網路（Stem + Stage 1 + Stage 2 + 轉換層）
        self.front = FrontNet(c=c, norm_type=self.front_norm, groups=groups)

        # Stage 3：權重共享 (shared) 或 展開不共享 (unrolled)
        if self.mode == "shared":
            self.shared = SharedBlock(
                c=c,
                groups=groups,
                stage3_norm=self.stage3_norm,
                max_bn_steps=max_bn_steps,
                use_recall=use_recall,
            )
        elif self.mode == "unrolled":
            # 展開式 CNN：每個區塊獨立，各自只需 1 組正規化
            block_norm = "bn" if self.stage3_norm in ("per_step_bn", "shared_bn") else "gn"
            self.blocks = nn.ModuleList(
                [
                    SharedBlock(
                        c=c,
                        groups=groups,
                        stage3_norm=block_norm if block_norm == "gn" else "shared_bn",
                        max_bn_steps=1,
                        use_recall=use_recall,
                    )
                    for _ in range(unrolled_steps)
                ]
            )
        else:
            raise ValueError(f"不支援的 mode: {mode}（請使用 'shared' 或 'unrolled'）")

        # R3：分類頭前的正規化（若為 A3a per_step_bn 亦支援每步一組或共用 GN）
        if self.stage3_norm == "per_step_bn":
            self.final_norm_list = nn.ModuleList(
                [nn.BatchNorm2d(c) for _ in range(max_bn_steps)]
            )
        else:
            self.final_norm = nn.GroupNorm(groups, c)

        self.head = nn.Linear(c, num_classes)

        # H3 (ACT)：兩層 MLP（每層 64 個隱藏單元，3.2 節）
        if self.use_act:
            self.act_head = nn.Sequential(
                nn.Linear(c, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )

    def _apply_final_norm(self, s: torch.Tensor, step_idx: int) -> torch.Tensor:
        if self.stage3_norm == "per_step_bn":
            idx = min(step_idx, self.max_bn_steps - 1)
            return self.final_norm_list[idx](s)
        return self.final_norm(s)

    def readout_features(self, s: torch.Tensor, step_idx: int = 0) -> torch.Tensor:
        z = F.relu(self._apply_final_norm(s, step_idx))
        return F.adaptive_avg_pool2d(z, 1).flatten(1)

    def readout(self, s: torch.Tensor, step_idx: int = 0) -> torch.Tensor:
        feat = self.readout_features(s, step_idx)
        return self.head(feat)

    def state_view(self, s: torch.Tensor) -> torch.Tensor:
        """R6 + F2：尺度無關的狀態表示（不含可學習參數），對分母 std 切斷梯度 (.detach())。
        前向數值與 F.group_norm(s, self.groups) 完全一致；
        反向傳播防止收縮 Loss 靠撐大 ||s|| 來縮小 δ_t 與引發 fp16 溢位。
        AMP 數值保護：將中間平均值與變異數提升至 float32 計算，徹底杜絕 fp16 溢位產生 inf/nan。
        """
        N, C, H, W = s.shape
        s_float = s.float()
        s_g = s_float.view(N, self.groups, -1)
        mean = s_g.mean(dim=-1, keepdim=True)
        var = s_g.var(dim=-1, unbiased=False, keepdim=True)
        std = (var + 1e-5).sqrt().detach()
        out = ((s_g - mean) / std).view(N, C, H, W)
        return out.to(s.dtype)

    def forward(
        self,
        x: torch.Tensor,
        T: int = 8,
        return_extras: bool = False,
    ):
        """前向傳播展開 T 步。
        預設回傳 (logits_all, delta_all)，其中索引 i 對應第 t = i + 1 步。
        若 return_extras=True，額外回傳 dict 包含：
          - "raw_delta_all": v2 原始相對變化量 ||s_t - s_{t-1}|| / ||s_{t-1}|| (供 A8 消融使用)
          - "state_norms": 每步狀態的 L2 範數 ||s_t|| (供 G1 閘門檢查使用)
          - "halting_scores": 若 use_act=True，回傳每步的 g_t [N]
        """
        x0 = self.front(x)
        s = x0
        z_prev = self.state_view(s)

        logits_all: List[torch.Tensor] = []
        delta_all: List[torch.Tensor] = []
        raw_delta_all: List[torch.Tensor] = []
        state_norms: List[torch.Tensor] = []
        halting_scores: List[torch.Tensor] = []

        for step_idx in range(T):
            s_prev = s
            if self.mode == "shared":
                s = self.shared(s, x0, step_idx=step_idx)
            else:
                blk_idx = min(step_idx, len(self.blocks) - 1)
                s = self.blocks[blk_idx](s, x0, step_idx=step_idx)

            z = self.state_view(s)
            # δ_t = RMS(z_t - z_{t-1})
            # 數值保護：加入 +1e-12，防止 z_t == z_{t-1} 時 sqrt(0) 在反向傳播產生 1/(2*sqrt(0)) = NaN
            delta = ((z - z_prev).pow(2).mean(dim=(1, 2, 3)) + 1e-12).sqrt()
            delta_all.append(delta)
            z_prev = z

            feat = self.readout_features(s, step_idx=step_idx)
            logits_all.append(self.head(feat))

            if self.use_act:
                g_t = self.act_head(feat).squeeze(-1)
                halting_scores.append(g_t)

            if return_extras:
                diff_norm = ((s - s_prev).flatten(1).pow(2).sum(dim=1) + 1e-12).sqrt()
                prev_norm = s_prev.flatten(1).norm(p=2, dim=1).clamp_min(1e-6).detach()
                raw_delta_all.append(diff_norm / prev_norm)
                state_norms.append(s.flatten(1).norm(p=2, dim=1))

        if return_extras or self.use_act:
            extras: Dict[str, List[torch.Tensor]] = {}
            if return_extras:
                extras["raw_delta_all"] = raw_delta_all
                extras["state_norms"] = state_norms
            if self.use_act:
                extras["halting_scores"] = halting_scores
            return logits_all, delta_all, extras

        return logits_all, delta_all


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """回傳 (總參數量, Stage 3 區塊參數量)。"""
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if hasattr(model, "shared"):
        stage3 = sum(p.numel() for p in model.shared.parameters() if p.requires_grad)
    elif hasattr(model, "blocks"):
        stage3 = sum(p.numel() for p in model.blocks.parameters() if p.requires_grad)
    else:
        stage3 = 0
    return total, stage3


def build_model_from_exp(exp_name: str, num_classes: int = 10) -> Tuple[RecurrentDepthNet, dict]:
    """根據實驗代號建立對應的模型與預設訓練超參數。

    支援組員 2 的所有實驗代號（以及全組共用代號）：
    - pilot       : 20 epoch 前導實驗（主模型設定 + G1~G3 閘門檢查）
    - shared      : 主模型（共享 CNN, T_max=8, 線性權重, λ=0.1, γ=0.8）-> 同時涵蓋 H1 (T=1, T=8)
    - unrolled    : 展開式 CNN 對照組（8 個不共享區塊）
    - A3a         : Stage 3 改用每步一組 BN（共 8 組，第 9 步起沿用第 8 組）
    - A3b         : 淺層（Stem, Stage 1~2, 轉換層）改用 BN，Stage 3 維持 GN
    - A4          : 移除 x0 Recall（不拼接 x0）
    - A5_uniform  : 均勻步數權重 (w_t = 1 / T_max)
    - A5_last     : 只在最後一步算 CE loss (w_{T_max} = 1)
    - A6_t4       : 訓練展開步數 T_max = 4
    - A6_t12      : 訓練展開步數 T_max = 12
    - A1          : 無收縮正則化 (λ = 0)
    - A2_lam001   : λ = 0.01, γ = 0.8
    - A2_lam1     : λ = 1.0,  γ = 0.8
    - A2_gam07    : λ = 0.1,  γ = 0.7
    - A2_gam09    : λ = 0.1,  γ = 0.9
    - A7          : Progressive training（隨機展開步數）
    - act         : H3 ACT 模型
    """
    cfg = {
        "exp": exp_name,
        "mode": "shared",
        "unrolled_steps": 8,
        "front_norm": "gn",
        "stage3_norm": "gn",
        "max_bn_steps": 8,
        "use_recall": True,
        "use_act": False,
        "t_max": 8,
        "loss_weights": "linear",  # 'linear' | 'uniform' | 'last_only'
        "lam": 0.1,
        "gamma": 0.8,
        "progressive": False,
        "act_tau": 0.003,
        "epochs": 200,
    }

    if exp_name == "pilot":
        cfg["epochs"] = 20
    elif exp_name == "shared":
        pass
    elif exp_name == "unrolled":
        cfg["mode"] = "unrolled"
    elif exp_name == "A3a":
        cfg["stage3_norm"] = "per_step_bn"
    elif exp_name == "A3b":
        cfg["front_norm"] = "bn"
    elif exp_name == "A4":
        cfg["use_recall"] = False
    elif exp_name == "A5_uniform":
        cfg["loss_weights"] = "uniform"
    elif exp_name == "A5_last":
        cfg["loss_weights"] = "last_only"
    elif exp_name == "A6_t4":
        cfg["t_max"] = 4
        cfg["max_bn_steps"] = 4
    elif exp_name == "A6_t12":
        cfg["t_max"] = 12
        cfg["max_bn_steps"] = 12
    elif exp_name == "A1":
        cfg["lam"] = 0.0
    elif exp_name == "A2_lam001":
        cfg["lam"] = 0.01
    elif exp_name == "A2_lam1":
        cfg["lam"] = 1.0
    elif exp_name == "A2_gam07":
        cfg["gamma"] = 0.7
    elif exp_name == "A2_gam09":
        cfg["gamma"] = 0.9
    elif exp_name == "A7":
        cfg["progressive"] = True
    elif exp_name == "act":
        cfg["use_act"] = True
    else:
        raise ValueError(f"未知的實驗代號: {exp_name}")

    model = RecurrentDepthNet(
        num_classes=num_classes,
        c=256,
        groups=32,
        mode=cfg["mode"],
        unrolled_steps=cfg["unrolled_steps"],
        front_norm=cfg["front_norm"],
        stage3_norm=cfg["stage3_norm"],
        max_bn_steps=cfg["max_bn_steps"],
        use_recall=cfg["use_recall"],
        use_act=cfg["use_act"],
    )
    return model, cfg
