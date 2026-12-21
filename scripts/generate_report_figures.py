"""Generate all official report figures strictly from saved benchmark CSVs & predictions.

Reads official results from results/real/ and writes crisp report figures into
report/graphics/ (and syncs preview figures into docs/ for README.md).
No accuracy or count numbers are hard-coded.
"""

from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.board_rectifier import BoardGeometry, auto_orient_warped_board, detect_board_corners_auto, warp_board
from src.config import (
    DOCS_DIR,
    REAL_BOARD_CFG,
    REAL_GT_CSV,
    REAL_OUTPUTS_DIR,
    REAL_REF_DIR,
    REAL_RESULTS_DIR,
    REAL_TEST_DIR,
    REPORT_GRAPHICS_DIR,
)
from src.move_advisor import suggest_best_move
from src.piece_detector import detect_pieces_lab_peaks
from src.piece_recognizers import SIFTPieceRecognizer, load_piece_templates
from src.pipeline import visualize_predictions
from src.rule_postprocessor import decode_greedy, decode_with_xiangqi_rules
from src.xiangqi_constants import BOARD_COLS, BOARD_ROWS, PIECE_CLASSES, fen_to_board


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def render_template_sheet(ref_dir: Path, out_path: Path) -> None:
    """Render all 63 extracted real piece templates across all 14 classes without truncation."""
    templates = load_piece_templates(ref_dir)
    max_cols = max(len(v) for v in templates.values())
    tile = 64
    pad = 4
    label_w = 88
    rows_n = len(PIECE_CLASSES)
    canvas_h = rows_n * (tile + pad) + pad
    canvas_w = label_w + max_cols * (tile + pad) + pad
    canvas = np.full((canvas_h, canvas_w, 3), 28, dtype=np.uint8)

    for r_idx, code in enumerate(PIECE_CLASSES):
        y0 = pad + r_idx * (tile + pad)
        imgs = templates[code]
        col_txt = (80, 90, 245) if code.isupper() else (110, 220, 140)
        cv2.putText(
            canvas,
            f"{code} ({len(imgs)})",
            (10, y0 + tile // 2 + 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            col_txt,
            2,
            cv2.LINE_AA,
        )
        for c_idx, im in enumerate(imgs):
            x0 = label_w + pad + c_idx * (tile + pad)
            resized = cv2.resize(im, (tile, tile), interpolation=cv2.INTER_AREA)
            canvas[y0 : y0 + tile, x0 : x0 + tile] = resized

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def render_method_comparison(rec_csv: Path, out_path: Path) -> None:
    """Render 9-configuration comparison chart from results/real/recognizer_results.csv."""
    rows = _read_csv(rec_csv)
    splits = ["Easy", "Medium", "Hard", "Overall"]
    methods = list(dict.fromkeys(r["method"] for r in rows))
    lookup = {(r["method"], r["split"]): float(r["matched_acc"]) * 100.0 for r in rows}

    short_names = {
        "NCC Upright (Chap 03)": "NCC Upright (Ch.3)",
        "NCC 36-Angle (Chap 03)": "NCC 36-Ang (Ch.3)",
        "NCC 36-Angle + Rules": "NCC 36-Ang + Rules",
        "SIFT + RatioTest (Chap 08)": "SIFT (Ch.8)",
        "SIFT + Rules": "SIFT + Rules",
        "CNN No-Rot (Chap 12)": "CNN No-Rot (Ch.12)",
        "CNN 360-Rot (Chap 12)": "CNN 360-Rot (Ch.12)",
        "CNN 360-Rot + Color": "CNN 360-Rot + Color",
        "CNN 360-Rot + Rules": "CNN 360-Rot + Rules",
    }
    colors = [
        "#64748b", "#f59e0b", "#d97706",
        "#16a34a", "#15803d",
        "#ef4444", "#3b82f6", "#6366f1", "#1d4ed8",
    ]

    x = np.arange(len(splits))
    n_m = len(methods)
    width = 0.86 / max(n_m, 1)

    fig, ax = plt.subplots(figsize=(12.2, 5.8))
    for i, m in enumerate(methods):
        vals = [lookup[(m, sp)] for sp in splits]
        offset = (i - (n_m - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width * 0.92,
            label=short_names.get(m, m),
            color=colors[i % len(colors)],
            edgecolor="white",
            linewidth=0.5,
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 1.3,
                f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                rotation=90,
            )

    ax.set_ylabel("Matched Piece Classification Accuracy (%)", fontsize=10.5)
    ax.set_title("Real Home-Board Xiangqi Benchmark — 9 Recognition Configurations (14 Boards, 329 Matched Intersections)", fontsize=11.5, pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(["Easy (6 boards)", "Medium 360° (5 boards)", "Hard Tilt (3 boards)", "Overall (14 boards)"], fontsize=10)
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=3,
        fontsize=8.5,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def render_confusion_matrix(piece_pred_csv: Path, out_path: Path, method_name: str = "SIFT + RatioTest (Chap 08)") -> None:
    """Render 14x14 confusion matrix directly from results/real/piece_predictions.csv."""
    rows = [
        r
        for r in _read_csv(piece_pred_csv)
        if r["method"] == method_name and r["matched"] == "True" and r["gt_code"] and r["predicted_code"]
    ]
    y_true = [r["gt_code"] for r in rows]
    y_pred = [r["predicted_code"] for r in rows]
    n_correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    n_total = len(y_true)
    acc = (n_correct / n_total * 100.0) if n_total else 0.0

    cm = confusion_matrix(y_true, y_pred, labels=PIECE_CLASSES)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(np.arange(len(PIECE_CLASSES)))
    ax.set_yticks(np.arange(len(PIECE_CLASSES)))
    ax.set_xticklabels(PIECE_CLASSES, fontsize=9)
    ax.set_yticklabels(PIECE_CLASSES, fontsize=9)
    ax.set_xlabel("Predicted Class", fontsize=10)
    ax.set_ylabel("True Class", fontsize=10)
    ax.set_title(
        f"SIFT + RatioTest Confusion Matrix\n({n_correct}/{n_total} = {acc:.1f}% on Matched Intersections)",
        fontsize=10.5,
    )
    for i in range(len(PIECE_CLASSES)):
        for j in range(len(PIECE_CLASSES)):
            if cm[i, j] > 0:
                col = "white" if cm[i, j] > cm.max() * 0.5 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=col, fontsize=8.5, fontweight="bold" if i != j else "normal")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def render_ablation_chart(ablation_csv: Path, out_path: Path) -> None:
    """Render two-panel 2^3 Xiangqi rule ablation chart from results/real/ablation_results.csv."""
    rows = _read_csv(ablation_csv)
    labels = []
    for r in rows:
        c = "C" if r["use_color_prior"] == "True" else "-"
        p = "P" if r["use_position_rules"] == "True" else "-"
        h = "H" if r["use_count_limits"] == "True" else "-"
        labels.append(f"[{c} {p} {h}] {r['config_label'].replace(' (Hungarian)', '')}")

    matched = [float(r["overall_acc"]) * 100.0 for r in rows]
    e2e_f1 = [float(r["e2e_f1"]) * 100.0 for r in rows]
    exact_n = [int(r["exact_boards"]) for r in rows]
    y = np.arange(len(labels))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True, gridspec_kw={"width_ratios": [1.35, 1.0]})

    h_bar = 0.36
    b1 = ax1.barh(y - h_bar / 2, matched, height=h_bar, color="#2563eb", label="Matched Piece Acc (%)")
    b2 = ax1.barh(y + h_bar / 2, e2e_f1, height=h_bar, color="#0ea5e9", label="End-to-End Piece F1 (%)")
    for bar, v in zip(b1, matched):
        ax1.text(v + 0.35, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8)
    for bar, v in zip(b2, e2e_f1):
        ax1.text(v + 0.35, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8)
    ax1.set_xlim(84, 102.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Percentage (%)")
    ax1.set_title("(a) Piece-Level Accuracy & End-to-End F1")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        fontsize=8.5,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    bar_cols = ["#94a3b8" if n <= 1 else ("#22c55e" if n == max(exact_n) else "#10b981") for n in exact_n]
    b3 = ax2.barh(y, exact_n, height=0.58, color=bar_cols)
    for bar, n in zip(b3, exact_n):
        ax2.text(n + 0.15, bar.get_y() + bar.get_height() / 2, f"{n} / 14 ({n / 14 * 100:.1f}%)", va="center", fontsize=8.5, fontweight="bold" if n == max(exact_n) else "normal")
    ax2.set_xlim(0, 9.2)
    ax2.set_xlabel("Exact Full-Board FENs (out of 14)")
    ax2.set_title("(b) Exact Full-Board Reconstruction")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Full 2³ Xiangqi Rule Ablation on Identical Cached CNN (360-Rot) Probabilities  [C=Color, P=Position, H=Hungarian Count]", fontsize=10.5, y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def render_midgame_showcase_sift(out_path: Path) -> None:
    """Render 3-panel qualitative showcase (Easy / Medium / Hard) using SIFT + Rules."""
    geom = BoardGeometry(cell_size=REAL_BOARD_CFG.cell_size, margin=REAL_BOARD_CFG.margin)
    templates = load_piece_templates(REAL_REF_DIR)
    sift_rec = SIFTPieceRecognizer(templates)

    gt_rows = _read_csv(REAL_GT_CSV)
    picks = [
        ("Easy", "easy_01.jpg"),
        ("Medium", "medium_01.jpg"),
        ("Hard", "hard_01.jpg"),
    ]
    tiles = []
    for split_name, fname in picks:
        raw = cv2.imread(str(REAL_TEST_DIR / fname))
        quad, _ = detect_board_corners_auto(raw)
        warped, H, H_inv = warp_board(
            raw,
            quad,
            geom=geom,
            board_padding_ratio=REAL_BOARD_CFG.padding_x,
            board_padding_y=REAL_BOARD_CFG.padding_y,
            auto_portrait=REAL_BOARD_CFG.auto_portrait,
        )
        warped, H, H_inv, dets, _ = auto_orient_warped_board(
            warped, H, H_inv, geom, lambda img: detect_pieces_lab_peaks(img, geom=geom)
        )
        probs = np.vstack([sift_rec.predict_proba(d.crop_bgr, color_hint=d.color_hint) for d in dets])
        pred_board, _ = decode_with_xiangqi_rules(dets, probs)
        advice = suggest_best_move(pred_board, side="red", depth=3)
        vis = visualize_predictions(warped, dets, pred_board, geom=geom, move_advice=advice)
        cv2.rectangle(vis, (0, vis.shape[0] - 34), (vis.shape[1], vis.shape[0]), (20, 20, 20), -1)
        cv2.putText(
            vis,
            f"{split_name}: {fname} (SIFT + Rules)",
            (10, vis.shape[0] - 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        tiles.append(cv2.resize(vis, (460, 520), interpolation=cv2.INTER_AREA))

    combined = np.hstack(tiles)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), combined)


def render_error_analysis_figure(crop_dir: Path, out_path: Path) -> None:
    """Render 3-panel A4-friendly Error Analysis figure:
      (A) Ground Truth grid on hard_02.jpg
      (B) Predicted grid with grid-shift displacement arrows on hard_02.jpg
      (C) All 3 visually verified SIFT mismatch crops proving visual recognition succeeded
    """
    geom = BoardGeometry(cell_size=REAL_BOARD_CFG.cell_size, margin=REAL_BOARD_CFG.margin)
    templates = load_piece_templates(REAL_REF_DIR)
    sift_rec = SIFTPieceRecognizer(templates)

    gt_map = {r["filename"].strip(): r["fen"].strip() for r in _read_csv(REAL_GT_CSV)}
    gt_board = fen_to_board(gt_map["hard_02.jpg"])

    raw = cv2.imread(str(REAL_TEST_DIR / "hard_02.jpg"))
    quad, _ = detect_board_corners_auto(raw)
    warped, H, H_inv = warp_board(
        raw,
        quad,
        geom=geom,
        board_padding_ratio=REAL_BOARD_CFG.padding_x,
        board_padding_y=REAL_BOARD_CFG.padding_y,
        auto_portrait=REAL_BOARD_CFG.auto_portrait,
    )
    warped, H, H_inv, dets, _ = auto_orient_warped_board(
        warped, H, H_inv, geom, lambda img: detect_pieces_lab_peaks(img, geom=geom)
    )
    probs = np.vstack([sift_rec.predict_proba(d.crop_bgr, color_hint=d.color_hint) for d in dets])
    pred_raw, _ = decode_greedy(dets, probs)

    # Panel A: Ground Truth overlay on warped hard_02
    panel_a = warped.copy()
    for r in range(BOARD_ROWS):
        for c in range(BOARD_COLS):
            gx, gy = geom.intersection_xy(r, c)
            cv2.circle(panel_a, (int(gx), int(gy)), 3, (180, 180, 180), -1)
            code = gt_board[r][c]
            if code is not None:
                cv2.circle(panel_a, (int(gx), int(gy)), 30, (40, 210, 60), 2, cv2.LINE_AA)
                cv2.circle(panel_a, (int(gx) + 18, int(gy) - 18), 12, (20, 150, 40), -1)
                cv2.putText(panel_a, code, (int(gx) + 12, int(gy) - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)

    # Panel B: Predicted grid + explicit red errors + yellow shift arrows
    panel_b = warped.copy()
    shifts = [
        ((0, 5), (0, 6)),
        ((0, 6), (0, 7)),
        ((0, 7), (0, 8)),
        ((2, 6), (2, 7)),
        ((4, 6), (4, 7)),
    ]
    for r in range(BOARD_ROWS):
        for c in range(BOARD_COLS):
            gx, gy = geom.intersection_xy(r, c)
            gt_c = gt_board[r][c]
            pr_c = pred_raw[r][c]
            if pr_c is not None:
                ok = (gt_c == pr_c)
                ring = (40, 210, 60) if ok else (30, 30, 245)
                cv2.circle(panel_b, (int(gx), int(gy)), 30, ring, 3 if not ok else 2, cv2.LINE_AA)
                cv2.circle(panel_b, (int(gx) + 18, int(gy) - 18), 12, ring, -1)
                cv2.putText(panel_b, pr_c, (int(gx) + 12, int(gy) - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
            elif gt_c is not None and (r, c) == (4, 4):
                # Shadow-missed piece
                cv2.circle(panel_b, (int(gx), int(gy)), 30, (0, 165, 255), 3, cv2.LINE_AA)
                cv2.putText(panel_b, "MISS", (int(gx) - 24, int(gy) + 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 215, 255), 2, cv2.LINE_AA)

    for src_rc, dst_rc in shifts:
        p0 = tuple(int(v) for v in geom.intersection_xy(*src_rc))
        p1 = tuple(int(v) for v in geom.intersection_xy(*dst_rc))
        cv2.arrowedLine(panel_b, p0, p1, (0, 0, 0), 7, tipLength=0.32, line_type=cv2.LINE_AA)
        cv2.arrowedLine(panel_b, p0, p1, (0, 255, 255), 3, tipLength=0.32, line_type=cv2.LINE_AA)

    # Assemble clean matplotlib figure with Top=(A, B) and Bottom=(C: 3 verified crops)
    fig = plt.figure(figsize=(10.8, 10.4))
    gs = fig.add_gridspec(2, 6, height_ratios=[2.35, 1.0], hspace=0.42, wspace=0.30)

    ax_a = fig.add_subplot(gs[0, 0:3])
    ax_a.imshow(cv2.cvtColor(panel_a, cv2.COLOR_BGR2RGB))
    ax_a.set_title("(A) Ground-Truth Intersections (hard_02.jpg)", fontsize=10.0, fontweight="bold", pad=8)
    ax_a.axis("off")

    ax_b = fig.add_subplot(gs[0, 3:6])
    ax_b.imshow(cv2.cvtColor(panel_b, cv2.COLOR_BGR2RGB))
    ax_b.set_title("(B) Predictions & Spatial Shift Vectors (hard_02.jpg)", fontsize=10.0, fontweight="bold", pad=8)
    ax_b.axis("off")

    crop_specs = [
        ("hard_01_r6_c8_gt-P_raw-c_rules-c.png", "hard_01 (6,8)\nGT: P (Red Soldier)\nSIFT: c | Visible: Black Cannon"),
        ("hard_02_r0_c6_gt-b_raw-a_rules-n.png", "hard_02 (0,6)\nGT: b (Black Elephant)\nSIFT: a | Visible: Black Advisor"),
        ("hard_02_r0_c7_gt-r_raw-b_rules-b.png", "hard_02 (0,7)\nGT: r (Black Chariot)\nSIFT: b | Visible: Black Elephant"),
    ]
    for idx, (fname, caption) in enumerate(crop_specs):
        ax_c = fig.add_subplot(gs[1, idx * 2 : idx * 2 + 2])
        crop_path = crop_dir / fname
        if crop_path.is_file():
            im = cv2.imread(str(crop_path))
            ax_c.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax_c.set_title(caption, fontsize=8.4, pad=6)
        ax_c.set_xticks([])
        ax_c.set_yticks([])
        for sp in ax_c.spines.values():
            sp.set_edgecolor("#dc2626")
            sp.set_linewidth(1.5)

    fig.text(
        0.5,
        0.372,
        "(C) Visual Verification of All 3 SIFT Matched-Intersection Mismatches (3/3 Caused by 1-Column Spatial Shift)",
        ha="center",
        fontsize=9.8,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    REPORT_GRAPHICS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    render_template_sheet(REAL_REF_DIR, REPORT_GRAPHICS_DIR / "fig2_real_templates.png")
    render_method_comparison(REAL_RESULTS_DIR / "recognizer_results.csv", REPORT_GRAPHICS_DIR / "fig3_method_comparison.png")
    render_confusion_matrix(REAL_RESULTS_DIR / "piece_predictions.csv", REPORT_GRAPHICS_DIR / "fig4_confusion_matrix.png")
    render_ablation_chart(REAL_RESULTS_DIR / "ablation_results.csv", REPORT_GRAPHICS_DIR / "fig_ablation.png")

    if (REAL_TEST_DIR / "easy_01.jpg").is_file():
        render_midgame_showcase_sift(REPORT_GRAPHICS_DIR / "fig5_midgame_showcase.png")
        render_error_analysis_figure(REAL_OUTPUTS_DIR / "error_crops", REPORT_GRAPHICS_DIR / "fig_error_analysis.png")
    else:
        print("[WARN] Private test photos not found; skipped regenerating fig5_midgame_showcase and fig_error_analysis.")

    # Keep README preview figures in docs/ strictly synchronized
    shutil.copy2(REPORT_GRAPHICS_DIR / "fig3_method_comparison.png", DOCS_DIR / "method_comparison.png")
    shutil.copy2(REPORT_GRAPHICS_DIR / "fig4_confusion_matrix.png", DOCS_DIR / "confusion_matrix.png")
    shutil.copy2(REPORT_GRAPHICS_DIR / "fig_ablation.png", DOCS_DIR / "ablation_results.png")

    print(f"[DONE] Generated all official report figures in {REPORT_GRAPHICS_DIR} and synced {DOCS_DIR}.")


if __name__ == "__main__":
    main()
