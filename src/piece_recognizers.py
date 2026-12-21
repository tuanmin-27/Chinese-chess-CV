"""Piece recognition baselines & CNN from course slides (Chap 03 NCC, Chap 08 SIFT, Chap 12 CNN)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .xiangqi_constants import CLASS_TO_IDX, PIECE_CLASSES, piece_color, piece_folder_name


def load_piece_templates(ref_dir: Path | str) -> Dict[str, List[np.ndarray]]:
    """Load cropped reference templates from ref_dir/<color>_<CODE>/*.png|jpg for all 14 classes."""
    ref_path = Path(ref_dir)
    templates: Dict[str, List[np.ndarray]] = {}
    for code in PIECE_CLASSES:
        folder = ref_path / piece_folder_name(code)
        if not folder.is_dir():
            raise FileNotFoundError(
                f"Missing template directory {folder}. Run scripts/extract_reference_pieces.py first."
            )
        imgs = [
            cv2.imread(str(p))
            for p in sorted(folder.glob("*.png")) + sorted(folder.glob("*.jpg"))
        ]
        imgs = [im for im in imgs if im is not None]
        if not imgs:
            raise FileNotFoundError(
                f"No readable template crops found in {folder}. Run scripts/extract_reference_pieces.py first."
            )
        templates[code] = imgs
    return templates


def _preprocess_gray_disc(crop_bgr: np.ndarray, size: int = 64) -> np.ndarray:
    """Convert piece crop to contrast-normalized grayscale masked to inner character region."""
    resized = cv2.resize(crop_bgr, (size, size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    norm = clahe.apply(gray)
    yy, xx = np.ogrid[:size, :size]
    c = (size - 1) / 2.0
    mask = ((xx - c) ** 2 + (yy - c) ** 2) <= (c * 0.80) ** 2
    out = np.full_like(norm, int(np.median(norm[mask])))
    out[mask] = norm[mask]
    return out


def _rotate_image(img: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _softmax(x: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = (x - np.max(x)) / max(temp, 1e-6)
    e = np.exp(z)
    return e / np.sum(e)


class BasePieceRecognizer(ABC):
    """Common interface for all Xiangqi piece recognizers."""

    name: str = "base"

    @abstractmethod
    def predict_proba(self, crop_bgr: np.ndarray, color_hint: Optional[str] = None) -> np.ndarray:
        """Return a 14-element probability vector aligned with PIECE_CLASSES."""

    def predict(self, crop_bgr: np.ndarray, color_hint: Optional[str] = None) -> Tuple[str, float]:
        probs = self.predict_proba(crop_bgr, color_hint=color_hint)
        idx = int(np.argmax(probs))
        return PIECE_CLASSES[idx], float(probs[idx])


class NCCTemplateRecognizer(BasePieceRecognizer):
    """Chap 03 Normalized Cross-Correlation (NCC) template matcher.

    Set `num_angles=1` for upright matching (fails on rotated pieces) or
    `num_angles=36` for multi-angle matching (every 10 degrees).
    """

    def __init__(self, templates: Dict[str, List[np.ndarray]], num_angles: int = 1, size: int = 64):
        self.size = size
        self.num_angles = max(1, num_angles)
        self.name = f"NCC ({'upright' if self.num_angles == 1 else f'{self.num_angles}-angle'})"
        angles = np.linspace(0.0, 360.0, self.num_angles, endpoint=False)

        self.bank: Dict[str, List[np.ndarray]] = {}
        for code in PIECE_CLASSES:
            imgs = templates.get(code, [])
            rotated_bank: List[np.ndarray] = []
            for img in imgs:
                base = _preprocess_gray_disc(img, size=size)
                # Crop inner 76% box to avoid circular border bias during NCC
                m = int(size * 0.14)
                for ang in angles:
                    rot = _rotate_image(base, float(ang)) if ang != 0.0 else base
                    rotated_bank.append(rot[m : size - m, m : size - m].astype(np.float32))
            self.bank[code] = rotated_bank

    def predict_proba(self, crop_bgr: np.ndarray, color_hint: Optional[str] = None) -> np.ndarray:
        gray = _preprocess_gray_disc(crop_bgr, size=self.size).astype(np.float32)
        scores = np.full(len(PIECE_CLASSES), -1.0, dtype=np.float64)

        for idx, code in enumerate(PIECE_CLASSES):
            # Optional RGB/Lab ink color gating prevents cross-color confusion on similar strokes
            if color_hint is not None and piece_color(code) != color_hint:
                scores[idx] = -1.5
                continue
            best = -1.0
            for tpl in self.bank.get(code, []):
                res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
                val = float(np.max(res))
                if val > best:
                    best = val
            scores[idx] = best

        return _softmax(scores, temp=0.12)


class SIFTPieceRecognizer(BasePieceRecognizer):
    """Chap 08 SIFT rotation-invariant keypoint matcher with Lowe's Ratio Test."""

    def __init__(
        self,
        templates: Dict[str, List[np.ndarray]],
        ratio_thresh: float = 0.78,
        upscale: int = 128,
    ):
        self.name = "SIFT + RatioTest"
        self.ratio_thresh = ratio_thresh
        self.upscale = upscale
        self.sift = cv2.SIFT_create(nfeatures=200, contrastThreshold=0.02, edgeThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)

        self.bank: Dict[str, List[np.ndarray]] = {}
        for code in PIECE_CLASSES:
            desc_list: List[np.ndarray] = []
            for img in templates.get(code, []):
                gray = _preprocess_gray_disc(img, size=upscale)
                _, desc = self.sift.detectAndCompute(gray, None)
                if desc is not None and len(desc) >= 2:
                    desc_list.append(desc)
            self.bank[code] = desc_list

    def predict_proba(self, crop_bgr: np.ndarray, color_hint: Optional[str] = None) -> np.ndarray:
        gray = _preprocess_gray_disc(crop_bgr, size=self.upscale)
        _, q_desc = self.sift.detectAndCompute(gray, None)
        scores = np.zeros(len(PIECE_CLASSES), dtype=np.float64)

        if q_desc is None or len(q_desc) < 2:
            # Uniform over matching color if no keypoints found
            for idx, code in enumerate(PIECE_CLASSES):
                if color_hint is None or piece_color(code) == color_hint:
                    scores[idx] = 1.0
            return scores / max(np.sum(scores), 1e-8)

        for idx, code in enumerate(PIECE_CLASSES):
            if color_hint is not None and piece_color(code) != color_hint:
                scores[idx] = -5.0
                continue
            best_matches = 0.0
            for t_desc in self.bank.get(code, []):
                if len(t_desc) < 2:
                    continue
                knn = self.matcher.knnMatch(q_desc, t_desc, k=2)
                good = 0
                for pair in knn:
                    if len(pair) == 2 and pair[0].distance < self.ratio_thresh * pair[1].distance:
                        good += 1
                if good > best_matches:
                    best_matches = float(good)
            scores[idx] = best_matches

        return _softmax(scores, temp=2.0)


class SmallXiangqiCNN(nn.Module):
    """Lightweight 4-block CNN (Chap 12) designed for fast Xiangqi piece classification on CPU."""

    def __init__(self, num_classes: int = 14):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 24x24

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 12x12

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 6x6

            nn.Conv2d(64, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 3)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(96 * 3 * 3, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def _bgr_to_tensor(crop_bgr: np.ndarray, size: int = 48) -> torch.Tensor:
    """Build an illumination-robust 3-channel tensor for piece classification:
      Ch 0: CLAHE-normalized grayscale (robust to bright vs. dim room lighting)
      Ch 1: Red-vs-Green ink contrast (R - G) normalized cleanly (separates Red vs. Dark-Green)
      Ch 2: Sobel gradient magnitude (Chap 03 — pure character stroke geometry)
    """
    resized = cv2.resize(crop_bgr, (size, size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4)).apply(gray)

    # Mask outside the inner circular disc so table/shadow background never leaks into CNN
    yy, xx = np.ogrid[:size, :size]
    c = (size - 1) / 2.0
    mask = ((xx - c) ** 2 + (yy - c) ** 2) <= (c * 0.88) ** 2

    ch0 = (clahe.astype(np.float32) - float(np.mean(clahe[mask]))) / (float(np.std(clahe[mask])) + 1e-5)
    ch0 = np.clip(ch0 / 2.5, -1.0, 1.0)
    ch0[~mask] = 0.0

    rg = resized[:, :, 2].astype(np.float32) - resized[:, :, 1].astype(np.float32)
    ch1 = np.clip((rg - float(np.median(rg[mask]))) / 55.0, -1.0, 1.0)
    ch1[~mask] = 0.0

    gx = cv2.Sobel(clahe, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(clahe, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ch2 = np.clip((mag / (float(np.percentile(mag[mask], 95)) + 1e-5)) * 2.0 - 1.0, -1.0, 1.0)
    ch2[~mask] = -1.0

    stacked = np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)
    return torch.from_numpy(stacked)


class CNNPieceRecognizer(BasePieceRecognizer):
    """Chap 12 PyTorch CNN recognizer with optional 360-degree rotation augmentation."""

    def __init__(self, name: str = "CNN (360-rot)", size: int = 48, device: Optional[str] = None):
        self.name = name
        self.size = size
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = SmallXiangqiCNN(num_classes=len(PIECE_CLASSES)).to(self.device)
        self.history: Dict[str, List[float]] = {"loss": [], "acc": []}

    def fit(
        self,
        images_bgr: Sequence[np.ndarray],
        labels: Sequence[str],
        epochs: int = 18,
        batch_size: int = 64,
        lr: float = 2.5e-3,
        seed: int = 42,
    ) -> Dict[str, List[float]]:
        """Train the lightweight CNN on piece crops."""
        torch.manual_seed(seed)
        np.random.seed(seed)

        X = torch.stack([_bgr_to_tensor(im, self.size) for im in images_bgr])
        y = torch.tensor([CLASS_TO_IDX[lbl] for lbl in labels], dtype=torch.long)
        loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss()

        self.model.train()
        self.history = {"loss": [], "acc": []}
        for _ in range(epochs):
            total_loss, correct, n = 0.0, 0, 0
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(yb)
                correct += int((logits.argmax(dim=1) == yb).sum().item())
                n += len(yb)
            scheduler.step()
            self.history["loss"].append(total_loss / max(n, 1))
            self.history["acc"].append(correct / max(n, 1))

        self.model.eval()
        return self.history

    @torch.no_grad()
    def predict_proba(self, crop_bgr: np.ndarray, color_hint: Optional[str] = None) -> np.ndarray:
        self.model.eval()
        x = _bgr_to_tensor(crop_bgr, self.size).unsqueeze(0).to(self.device)
        logits = self.model(x).squeeze(0).cpu().numpy()
        probs = _softmax(logits, temp=1.0)
        return probs

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.model.state_dict(), "name": self.name, "size": self.size}, path)

    @classmethod
    def load(cls, path: str | Path, device: Optional[str] = None) -> "CNNPieceRecognizer":
        ckpt = torch.load(path, map_location=device or "cpu")
        rec = cls(name=ckpt.get("name", "CNN"), size=ckpt.get("size", 48), device=device)
        rec.model.load_state_dict(ckpt["state_dict"])
        rec.model.eval()
        return rec
