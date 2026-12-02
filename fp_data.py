"""深度學習期末專題（MIS583 第 9 組）資料工具：CIFAR-10 與 CIFAR-10-C。

由 01_data_download.ipynb 產生。新 Colab session 請先執行 01_data_download.ipynb
（會從 Drive 快取解壓到 /content/data），再 import 這個模組。
"""
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T


def load_cifar10_numpy(root):
    root = Path(root)

    def read(name):
        with open(root / name, "rb") as f:
            d = pickle.load(f, encoding="bytes")
        x = np.asarray(d[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        return x, np.asarray(d[b"labels"], dtype=np.int64)

    parts = [read(f"data_batch_{i}") for i in range(1, 6)]
    x_train = np.concatenate([p[0] for p in parts])
    y_train = np.concatenate([p[1] for p in parts])
    x_test, y_test = read("test_batch")
    return x_train, y_train, x_test, y_test


class NumpyImageDataset(Dataset):
    """uint8 影像 [N, 32, 32, 3] → float tensor [3, 32, 32]；可附帶 (corruption_id, severity) 方便存中間結果。"""

    def __init__(self, x, y, transform=None, corruption_id=0, severity=0):
        self.x, self.y, self.transform = x, np.asarray(y, dtype=np.int64), transform
        self.corruption_id, self.severity = corruption_id, severity

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = torch.from_numpy(np.ascontiguousarray(self.x[i])).permute(2, 0, 1).float().div_(255.0)
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.y[i])


class FinalProjectData:
    def __init__(self, data_root="/content/data", project_dir=".", meta_file="data_meta.json"):
        self.data_root = Path(data_root)
        self.project_dir = Path(project_dir)
        self.meta = json.loads((self.project_dir / meta_file).read_text(encoding="utf-8"))
        split = np.load(self.project_dir / "splits" / self.meta["split_file"])
        self.train_idx, self.val_idx = split["train_idx"], split["val_idx"]
        self.c10c_dir = self.data_root / "CIFAR-10-C"
        self.corruption_id = self.meta["corruption_id"]
        self.test_corruptions = self.meta["test_corruptions"]
        self.val_corruptions = self.meta["val_corruptions"]

        x_train, y_train, self.x_test, self.y_test = load_cifar10_numpy(self.data_root / "cifar-10-batches-py")
        self.x_train, self.y_train = x_train[self.train_idx], y_train[self.train_idx]
        self.x_val, self.y_val = x_train[self.val_idx], y_train[self.val_idx]

        normalize = T.Normalize(self.meta["mean"], self.meta["std"])
        # proposal 2.3：只用標準增強（隨機裁切、水平翻轉）
        self.train_transform = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), normalize])
        self.eval_transform = normalize

    # ---------- 乾淨資料 ----------
    def train_set(self):
        return NumpyImageDataset(self.x_train, self.y_train, self.train_transform)

    def val_set(self):
        return NumpyImageDataset(self.x_val, self.y_val, self.eval_transform)

    def test_set(self):
        return NumpyImageDataset(self.x_test, self.y_test, self.eval_transform)

    # ---------- CIFAR-10-C ----------
    def cifar10c(self, name, severity, allow_test=False):
        if name not in self.corruption_id or name == "clean":
            raise KeyError(f"未知的雜訊：{name}")
        if not 1 <= severity <= 5:
            raise ValueError("severity 必須是 1～5")
        if name in self.test_corruptions and not allow_test:
            raise PermissionError(
                f"{name} 是 15 種標準測試雜訊之一，只能在最終評估使用（proposal 4.1）。"
                "確定是最終評估請傳 allow_test=True；調參請改用 val_corruptions。")
        arr = np.load(self.c10c_dir / f"{name}.npy", mmap_mode="r")
        labels = np.load(self.c10c_dir / "labels.npy")
        sl = slice((severity - 1) * 10000, severity * 10000)
        return NumpyImageDataset(arr[sl], labels[sl], self.eval_transform,
                                 corruption_id=self.corruption_id[name], severity=severity)

    def iter_cifar10c(self, split="val", allow_test=False):
        """依序產生 (name, corruption_id, severity, dataset)。split = 'val' | 'test' | 'all'。"""
        names = {"val": self.val_corruptions, "test": self.test_corruptions,
                 "all": self.test_corruptions + self.val_corruptions}[split]
        for name in names:
            for s in range(1, 6):
                yield name, self.corruption_id[name], s, self.cifar10c(name, s, allow_test=allow_test)

    # ---------- DataLoader ----------
    @staticmethod
    def make_loader(ds, batch_size=128, shuffle=False, num_workers=2, drop_last=False):
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                          pin_memory=torch.cuda.is_available(), drop_last=drop_last,
                          persistent_workers=num_workers > 0)

    def loaders(self, batch_size=128, eval_batch_size=512, num_workers=2):
        return {
            "train": self.make_loader(self.train_set(), batch_size, shuffle=True,
                                      num_workers=num_workers, drop_last=True),
            "val": self.make_loader(self.val_set(), eval_batch_size, num_workers=num_workers),
            "test": self.make_loader(self.test_set(), eval_batch_size, num_workers=num_workers),
        }
