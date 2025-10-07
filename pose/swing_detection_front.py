from __future__ import annotations
import argparse
import json
import os
from typing import List, Dict, Any
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================
# 固定設定
# =============================
FPS: float = 30.0  # 固定
DEFAULT_INPUT_DIR  = r"C:\Users\htsumura\OneDrive - 同志社大学\デスクトップ\experiment_data_template\pose\input"
DEFAULT_OUTPUT_DIR = r"C:\Users\htsumura\OneDrive - 同志社大学\デスクトップ\experiment_data_template\pose\output"
# =============================
# ヘルパ
# =============================

def to_nan(s: pd.Series) -> pd.Series:
    s = s.copy()
    s[s == 0] = np.nan
    return s


def smooth(arr, win: int = 5):
    return pd.Series(arr).rolling(win, center=True, min_periods=1).mean().values


def load_wrist_xy(df: pd.DataFrame):
    Lx = to_nan(df.get("WristLeft_X", pd.Series([np.nan]*len(df))))
    Ly = to_nan(df.get("WristLeft_Y", pd.Series([np.nan]*len(df))))
    Rx = to_nan(df.get("WristRight_X", pd.Series([np.nan]*len(df))))
    Ry = to_nan(df.get("WristRight_Y", pd.Series([np.nan]*len(df))))
    # Fallback to hands if wrists missing
    if Lx.isna().all() or Ly.isna().all():
        Lx = to_nan(df.get("HandLeft_X", pd.Series([np.nan]*len(df))))
        Ly = to_nan(df.get("HandLeft_Y", pd.Series([np.nan]*len(df))))
    if Rx.isna().all() or Ry.isna().all():
        Rx = to_nan(df.get("HandRight_X", pd.Series([np.nan]*len(df))))
        Ry = to_nan(df.get("HandRight_Y", pd.Series([np.nan]*len(df))))
    # Interpolate and smooth
    Lx = Lx.interpolate(limit=10).bfill().ffill()
    Ly = Ly.interpolate(limit=10).bfill().ffill()
    Rx = Rx.interpolate(limit=10).bfill().ffill()
    Ry = Ry.interpolate(limit=10).bfill().ffill()
    return Lx.values, Ly.values, Rx.values, Ry.values


def detect_with_coordination_end(df: pd.DataFrame, fps: float = FPS):
    """v2 detector with coordination-loss end condition"""
    N = len(df)
    t_sec = (df["FrameID"]/fps).values if "FrameID" in df.columns else (np.arange(N)/fps)

    Lx, Ly, Rx, Ry = load_wrist_xy(df)
    Lx_s, Ly_s, Rx_s, Ry_s = map(lambda a: smooth(a, 5), [Lx, Ly, Rx, Ry])

    vLx = smooth(np.diff(Lx_s, prepend=Lx_s[0]), 3)
    vRx = smooth(np.diff(Rx_s, prepend=Rx_s[0]), 3)

    vLm = np.sqrt(np.diff(Lx_s, prepend=Lx_s[0])**2 + np.diff(Ly_s, prepend=Ly_s[0])**2)
    vRm = np.sqrt(np.diff(Rx_s, prepend=Rx_s[0])**2 + np.diff(Ry_s, prepend=Ry_s[0])**2)
    vMag = smooth(0.5*(smooth(vLm,3)+smooth(vRm,3)), 5)

    # Thresholds
    neg_thr = max(np.nanpercentile(np.abs(np.minimum(vLx,0)), 70), 0.2)
    pos_stop_thr = max(np.nanpercentile(np.abs(np.maximum(vLx,0)), 35), 0.1)

    K = max(2, int(0.10*fps))   # start sustain
    H = max(4, int(0.20*fps))   # stop sustain
    O = max(3, int(0.12*fps))   # opposite-direction sustain

    # Start: both negative for K frames
    start_idx = None
    for i in range(0, N-K):
        if np.all(vLx[i:i+K] < -neg_thr) and np.all(vRx[i:i+K] < -neg_thr):
            start_idx = i
            break
    if start_idx is None:
        start_idx = int(np.argmax(np.gradient(vMag)))

    # Zero-cross (neg->pos) for both wrists
    zero_idx = None
    for j in range(start_idx+1, N):
        if vLx[j-1] < 0 <= vLx[j] and vRx[j-1] < 0 <= vRx[j]:
            zero_idx = j
            break
    if zero_idx is None:
        ssum = vLx + vRx
        for j in range(start_idx+1, N):
            if ssum[j-1] < 0 <= ssum[j]:
                zero_idx = j
                break
    if zero_idx is None:
        zero_idx = min(start_idx + int(0.4*fps), N-1)

    # Impact: peak after zero within 1.5s
    horizon = int(1.5*fps)
    imp_end = min(N-1, zero_idx + horizon)
    impact_idx = zero_idx + int(np.argmax(vMag[zero_idx:imp_end+1]))

    # End: earliest of low_v / plateau / opposite-direction-sustain
    end_idx = None
    eps = np.nanpercentile(np.abs(vLx), 25) * 0.2 + 0.02

    for k in range(impact_idx+1, N-H):
        vpos = np.maximum(0.0, 0.5*(vLx[k:k+H] + vRx[k:k+H]))
        low_v = np.all(vpos < pos_stop_thr)
        plateau = np.sum(vpos) < eps*H
        opp = np.all((vLx[k:k+O] * vRx[k:k+O]) < 0) if k+O <= N else False
        if low_v or plateau or opp:
            end_idx = k
            break

    if end_idx is None:
        k0 = min(N-1, impact_idx + int(0.8*fps))
        post = vMag[k0:]
        end_idx = N-1 if len(post)==0 else k0 + int(np.argmin(post))

    # Duration guards
    min_len = int(0.5*fps); max_len = int(3.0*fps)
    if end_idx - start_idx + 1 < min_len:
        end_idx = min(N-1, start_idx + min_len)
    if end_idx - start_idx + 1 > max_len:
        end_idx = start_idx + max_len - 1
    if end_idx <= start_idx:
        end_idx = min(N-1, start_idx + min_len)

    return {
        "start_frame": int(start_idx),
        "zero_frame": int(zero_idx),
        "impact_frame": int(impact_idx),
        "end_frame": int(end_idx),
        "start_sec": float(t_sec[start_idx]),
        "zero_sec": float(t_sec[zero_idx]),
        "impact_sec": float(t_sec[impact_idx]),
        "end_sec": float(t_sec[end_idx]),
        "duration_sec": float((end_idx - start_idx + 1)/fps),
        "neg_thr": float(neg_thr),
        "pos_stop_thr": float(pos_stop_thr),
        "opp_frames": int(O)
    }, dict(t=t_sec, vLx=vLx, vRx=vRx, vMag=vMag)

# =============================
# メイン処理
# =============================

def process_folder(input_dir: str, output_dir: str) -> Dict[str, Any]:
    # 日付サブフォルダ（YYYYMMDD）
    date_tag = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_root = os.path.join(output_dir, date_tag)
    os.makedirs(out_root, exist_ok=True)

    import glob
    files = sorted(glob.glob(os.path.join(input_dir, "*.csv")))
    if not files:
        raise SystemExit(f"No CSV found in: {input_dir}")

    rows = []
    for path in files:
        df = pd.read_csv(path)
        seg, series = detect_with_coordination_end(df, FPS)
        s, e = seg["start_frame"], seg["end_frame"]
        trimmed = df.iloc[s:e+1].copy()
        base = os.path.splitext(os.path.basename(path))[0]
        out_csv = os.path.join(out_root, f"{base}_swing_only_v2.csv")
        trimmed.to_csv(out_csv, index=False)

        # vx plot
        plt.figure(figsize=(10,3.6))
        plt.plot(series["t"], series["vLx"], linewidth=1, label="Left vx")
        plt.plot(series["t"], series["vRx"], linewidth=1, label="Right vx")
        for key, ls in [("start_sec","--"), ("zero_sec",":"), ("impact_sec","-.") , ("end_sec","--")]:
            plt.axvline(seg[key], linestyle=ls, linewidth=1)
        plt.xlabel("Time (sec)"); plt.ylabel("X velocity (px/frame)")
        plt.title(f"{base}: start/zero/impact/end (v2 with coordination check)")
        plt.legend(); plt.tight_layout()
        fig_path = os.path.join(out_root, f"{base}_vx_plot_v2.png")
        plt.savefig(fig_path); plt.close()

        rows.append({"file": os.path.basename(path), **seg, "trimmed_csv": out_csv, "plot_png": fig_path})

     # サマリーCSV
    summary = pd.DataFrame(rows)
    summary_path = os.path.join(out_root, "summary.csv")
    summary.to_csv(summary_path, index=False)

    # オーバーレイ作成
    overlay_path = build_overlay_from_summary(summary, out_root, label="overlay_speed_profiles")

    return {
        "summary_csv": summary_path,
        "overlay_png": overlay_path,
        "count": len(rows),
        "date_folder": out_root
    }


def build_overlay_from_summary(summary_df: pd.DataFrame, outdir: str, label: str, M: int = 200) -> str:
    profiles = []
    labels = []
    for _, row in summary_df.iterrows():
        df = pd.read_csv(row["trimmed_csv"])  # トリミング済み
        Lx, Ly, Rx, Ry = load_wrist_xy(df)
        x = np.nanmean(np.vstack([Lx, Rx]), axis=0)
        y = np.nanmean(np.vstack([Ly, Ry]), axis=0)
        xs, ys = smooth(x,5), smooth(y,5)
        vx, vy = np.diff(xs,prepend=xs[0]), np.diff(ys,prepend=ys[0])
        vmag = smooth(np.sqrt(vx*vx+vy*vy),5)
        vmax = np.nanmax(vmag)
        if vmax<=0 or not np.isfinite(vmax):
            continue
        vnorm = vmag / vmax
        xi = np.linspace(0, len(vnorm)-1, num=len(vnorm))
        xo = np.linspace(0, len(vnorm)-1, num=M)
        vres = np.interp(xo, xi, vnorm)
        profiles.append(vres)
        labels.append(row["file"])

    profiles = np.array(profiles) if len(profiles) else np.empty((0, M))

    plt.figure(figsize=(12,6))
    t_norm = np.linspace(0,1,profiles.shape[1] if profiles.size else M)
    for i in range(len(profiles)):
        plt.plot(t_norm, profiles[i], linewidth=1, alpha=0.8, label=labels[i] if len(labels)<=12 else None)
    if profiles.size:
        median_profile = np.nanmedian(profiles,axis=0)
        plt.plot(t_norm, median_profile, linewidth=2.5, label="median template")
    plt.xlabel("Normalized time"); plt.ylabel("Normalized speed")
    plt.title("Overlay of swing speed profiles (folder)")
    if len(labels)<=12: plt.legend(fontsize=7,ncol=3)
    plt.tight_layout()

    os.makedirs(outdir, exist_ok=True)
    overlay_path = os.path.join(outdir, f"{label}.png")
    plt.savefig(overlay_path); plt.close()
    return overlay_path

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
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
