#!/usr/bin/env python3
"""
Swing detection (BACK view, folder-based, Windows-friendly)
- fpsは30固定
- 入力フォルダ内の *.csv を一括処理
- 出力フォルダ直下に実行時刻サブフォルダ YYYYMMDD_HHMMSS を作成し、その下へ保存
- 1ファイルごとに: トリミングCSV（start~end）/ 後方用プロットPNG（累積ドリフト＋インクリメント＋姿勢）
- 全体: summary.csv（start/impact/end などの指標）
- 以前の特例（"1722_36" の延長や "1722_30" のstart=0固定）は削除

既定パス（必要に応じて --input_dir / --output_dir で上書き可）:
  INPUT_DIR  = r"C:\\Users\\htsumura\\OneDrive - 同志社大学\\デスクトップ\\experiment_data_template\\pose\\input"
  OUTPUT_DIR = r"C:\\Users\\htsumura\\OneDrive - 同志社大学\\デスクトップ\\experiment_data_template\\pose\\output"

実行例:
  python swing_detection_back.py \
    --input_dir "C:\\Users\\htsumura\\OneDrive - 同志社大学\\デスクトップ\\experiment_data_template\\pose\\input" \
    --output_dir "C:\\Users\\htsumura\\OneDrive - 同志社大学\\デスクトップ\\experiment_data_template\\pose\\output"
"""
from __future__ import annotations
import os
import argparse
from datetime import datetime
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================
# 固定パラメータ（必要なら数値はここで調整）
# =============================
FPS: float = 30.0
TMAX_SEC: float = 1.8          # impact からの候補探索上限（b候補の上限）
HEAD_ABS_CAP: float = 35.0     # (a) 頭部累積ドリフトの絶対上限
START_END_CAP_SEC: float = 4.0 # start からの最大継続時間の上限

# 既定の入出力フォルダ（Windows）
DEFAULT_INPUT_DIR  = r"C:\\Users\\htsumura\\OneDrive - 同志社大学\\デスクトップ\\experiment_data_template\\pose\\input"
DEFAULT_OUTPUT_DIR = r"C:\\Users\\htsumura\\OneDrive - 同志社大学\\デスクトップ\\experiment_data_template\\pose\\output"

# =============================
# ヘルパ
# =============================

def to_nan(s: pd.Series) -> pd.Series:
    s = s.copy()
    s[s == 0] = np.nan
    return s


def interp(s: pd.Series) -> pd.Series:
    return to_nan(s).interpolate(limit=10).bfill().ffill()


def get_col(df: pd.DataFrame, names: List[str]) -> pd.Series:
    for n in names:
        if n in df.columns:
            return interp(df[n])
    return pd.Series([np.nan] * len(df))


def smooth(arr, win: int = 5):
    return pd.Series(arr).rolling(win, center=True, min_periods=1).mean().values


def cum_drift(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    dx = np.diff(x, prepend=x[0])
    dy = np.diff(y, prepend=y[0])
    return np.cumsum(np.sqrt(dx * dx + dy * dy))


def rolling_inc(arr: np.ndarray, W: int) -> np.ndarray:
    inc = np.zeros_like(arr)
    for i in range(len(arr)):
        j = max(0, i - W)
        inc[i] = arr[i] - arr[j]
    return inc


def forward_tilt_deg(sxC: np.ndarray, syC: np.ndarray, hxC: np.ndarray, hyC: np.ndarray) -> np.ndarray:
    dx = sxC - hxC
    dy = syC - hyC
    return np.degrees(np.arctan2(np.abs(dx), np.abs(dy) + 1e-9))

# =============================
# 検出ロジック（後方視点）
# =============================

def detect_back(df: pd.DataFrame) -> Dict[str, Any]:
    n = len(df)
    t = np.arange(n) / FPS

    sxL = get_col(df, ["ShoulderLeft_X", "LeftShoulder_X", "LShoulder_X"]).values
    syL = get_col(df, ["ShoulderLeft_Y", "LeftShoulder_Y", "LShoulder_Y"]).values
    sxR = get_col(df, ["ShoulderRight_X", "RightShoulder_X", "RShoulder_X"]).values
    syR = get_col(df, ["ShoulderRight_Y", "RightShoulder_Y", "RShoulder_Y"]).values
    hxL = get_col(df, ["HipLeft_X", "LeftHip_X", "LHip_X"]).values
    hyL = get_col(df, ["HipLeft_Y", "LeftHip_Y", "LHip_Y"]).values
    hxR = get_col(df, ["HipRight_X", "RightHip_X", "RHip_X"]).values
    hyR = get_col(df, ["HipRight_Y", "RightHip_Y", "RHip_Y"]).values

    sxC, syC = (sxL + sxR) / 2.0, (syL + syR) / 2.0
    hxC, hyC = (hxL + hxR) / 2.0, (hyL + hyR) / 2.0

    headx = get_col(df, ["Head_X", "Nose_X", "HeadTop_X"]).values
    heady = get_col(df, ["Head_Y", "Nose_Y", "HeadTop_Y"]).values

    # 累積ドリフト
    Cd_head = cum_drift(headx, heady)
    Cd_hip = cum_drift(hxC, hyC)
    Cd_sum = 0.7 * Cd_hip + 0.3 * Cd_head

    # 増分（開始/インパクト推定用）
    W = max(5, int(0.15 * FPS))
    inc = rolling_inc(Cd_sum, W)
    low_thr = np.nanpercentile(inc, 35)
    high_thr = np.nanpercentile(inc, 70)

    # インパクト: 中央付近で inc が最大の点
    mid = n // 2
    win = max(W, int(0.4 * FPS))
    lo, hi = max(0, mid - win), min(n, mid + win)
    impact_idx = lo + int(np.nanargmax(inc[lo:hi])) if hi - lo > 5 else int(np.nanargmax(inc))

    # 開始: inc が低→高に遷移する最初の点
    K = W
    start_idx = 0
    for i in range(impact_idx - 1, K, -1):
        if np.all(inc[max(0, i - K):i] < low_thr) and np.all(inc[i:min(n, i + K)] > high_thr):
            start_idx = i
            break

    # 姿勢系シグナル
    tilt = smooth(forward_tilt_deg(sxC, syC, hxC, hyC), 5)
    base_lo, base_hi = start_idx, max(start_idx + 1, impact_idx)
    tilt_base = float(np.nanmedian(tilt[base_lo:base_hi])) if base_hi > base_lo else float(np.nanmedian(tilt))

    post_seg = heady[min(n - 1, impact_idx + W):min(n - 1, impact_idx + W + 15)]
    signY = np.sign(np.nanmedian(post_seg) - heady[impact_idx]) if len(post_seg) > 0 else 1.0
    if signY == 0:
        signY = 1.0

    # End 候補
    # (a) 頭部ドリフト絶対値CAP
    cap_idx_candidates = np.where(Cd_head >= HEAD_ABS_CAP)[0]
    cand_cap = int(cap_idx_candidates[0]) if len(cap_idx_candidates) > 0 else None

    # (b) 姿勢回復/インクリメント減衰（impactからTMAX_SEC以内）
    H = max(6, int(0.20 * FPS))
    time_cap_idx = min(n - 1, impact_idx + int(TMAX_SEC * FPS))
    cand_post = time_cap_idx
    for k in range(impact_idx + 1, time_cap_idx):
        low_back = (k + H <= n) and np.all(inc[k:k + H] < low_thr)
        mean_tilt = float(np.nanmean(tilt[k:k + H])) if k + H <= n else float(tilt[k])
        tilt_rec = (mean_tilt <= max(0.0, tilt_base - 5.0)) or (mean_tilt <= 0.7 * tilt_base)
        seg = heady[k:min(n, k + H)]
        dY = (seg[-1] - heady[k]) if len(seg) > 0 else 0.0
        same_dir = np.mean(np.sign(np.diff(seg))) if len(seg) > 1 else 0.0
        head_rise = (signY * dY > 20.0) and (same_dir * signY > 0.5)
        if low_back or tilt_rec or head_rise:
            cand_post = k
            break

    candidates = [cand for cand in [cand_cap, cand_post] if cand is not None]
    end_idx = min(candidates) if len(candidates) > 0 else time_cap_idx

    # (c) 開始から4秒上限
    cap4_idx = min(n - 1, start_idx + int(START_END_CAP_SEC * FPS))
    if cap4_idx < end_idx:
        end_idx = cap4_idx

    if end_idx <= start_idx:
        end_idx = min(n - 1, start_idx + 1)

    return {
        "t": t,
        "Cd_head": Cd_head,
        "Cd_hip": Cd_hip,
        "Cd_sum": Cd_sum,
        "inc": inc,
        "tilt": tilt,
        "heady": heady,
        "start_idx": int(start_idx),
        "impact_idx": int(impact_idx),
        "end_idx": int(end_idx),
    }

# =============================
# バッチ処理 & 出力
# =============================

def process_folder(input_dir: str, output_dir: str) -> Dict[str, Any]:
    # 実行時刻サブフォルダ（YYYYMMDD_HHMMSS）
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_root = os.path.join(output_dir, stamp)
    os.makedirs(out_root, exist_ok=True)

    import glob
    files = sorted(glob.glob(os.path.join(input_dir, '*.csv')))
    if not files:
        raise SystemExit(f'No CSV found in: {input_dir}')

    rows = []
    for path in files:
        base = os.path.splitext(os.path.basename(path))[0]
        df = pd.read_csv(path)
        r = detect_back(df)
        s, imp, e = r['start_idx'], r['impact_idx'], r['end_idx']

        # トリミング CSV
        trimmed = df.iloc[s:e+1].copy()
        out_csv = os.path.join(out_root, f'{base}_back_swing_only_v2.csv')
        trimmed.to_csv(out_csv, index=False)

        # プロット（3段）
        t = r['t']
        plt.figure(figsize=(12, 9))
        ax1 = plt.subplot(3, 1, 1)
        ax1.plot(t, r['Cd_head'], label='Head drift')
        ax1.plot(t, r['Cd_hip'], label='Hip drift')
        ax1.plot(t, r['Cd_sum'], label='Weighted sum')
        ax1.axhline(HEAD_ABS_CAP, linestyle='--', label=f'ABS Head cap={HEAD_ABS_CAP:g}')
        for x, ls in [(t[s], '--'), (t[imp], ':'), (t[e], '--')]:
            ax1.axvline(x, linestyle=ls)
        ax1.set_ylabel('Cum drift (px)'); ax1.legend()

        ax2 = plt.subplot(3, 1, 2, sharex=ax1)
        ax2.plot(t, r['inc'])
        for x, ls in [(t[s], '--'), (t[imp], ':'), (t[e], '--')]:
            ax2.axvline(x, linestyle=ls)
        ax2.set_ylabel('Increment')

        ax3 = plt.subplot(3, 1, 3, sharex=ax1)
        ax3.plot(t, r['tilt'], label='Tilt')
        ax3.plot(t, r['heady'], label='HeadY')
        for x, ls in [(t[s], '--'), (t[imp], ':'), (t[e], '--')]:
            ax3.axvline(x, linestyle=ls)
        ax3.legend(); ax3.set_xlabel('Time (s)')

        plt.tight_layout()
        out_png = os.path.join(out_root, f'{base}_back_plot.png')
        plt.savefig(out_png); plt.close()

        rows.append({
            'file': os.path.basename(path),
            'start_frame': int(s),
            'impact_frame': int(imp),
            'end_frame': int(e),
            'start_sec': float(t[s]),
            'impact_sec': float(t[imp]),
            'end_sec': float(t[e]),
            'duration_sec': float((e - s + 1) / FPS),
            'trimmed_csv': out_csv,
            'plot_png': out_png,
        })

    # サマリーCSV
    summary = pd.DataFrame(rows)
    summary_path = os.path.join(out_root, 'summary.csv')
    summary.to_csv(summary_path, index=False)

    return {
        'summary_csv': summary_path,
        'count': len(rows),
        'date_folder': out_root,
    }

# =============================
# CLI
# =============================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input_dir', type=str, default=DEFAULT_INPUT_DIR)
    ap.add_argument('--output_dir', type=str, default=DEFAULT_OUTPUT_DIR)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    result = process_folder(args.input_dir, args.output_dir)
    import json
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
