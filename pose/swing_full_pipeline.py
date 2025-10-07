#!/usr/bin/env python3
"""
Full Swing Pipeline (Front + Back) : detection -> teaching selection
-------------------------------------------------------------------
- 入力: 正面（前額面; front）と後方（矢状面; back）の CSV を含むディレクトリ
  - 方式A: --front_dir と --back_dir を別々に指定（推奨）
  - 方式B: --input_dir を1つ指定し、ファイル名のパターンで自動振り分け
           （'front' を含む → front、'back' を含む → back、それ以外は front 扱い）
- 処理: front/back のスイング検知 → トリミングCSV/可視化/サマリー → 教示文選定
- 出力: OUTPUT_DIR/PIPE_YYYYMMDD_HHMMSS/
    ├─ front/ ... （front検知の成果物）
    ├─ back/  ... （back検知の成果物）
    └─ teaching/ （教示文選定の成果物: features/scored/selected/png/summary）
- fps=30固定

Windows 既定パス（--front_dir/--back_dir/--input_dir/--output_dir で上書き可）:
  DEFAULT_INPUT_DIR  = r"C:\\Users\\htsumura\\OneDrive - 同志社大学\\デスクトップ\\experiment_data_template\\pose\\input"
  DEFAULT_OUTPUT_DIR = r"C:\\Users\\htsumura\\OneDrive - 同志社大学\\デスクトップ\\experiment_data_template\\pose\\output"

実行例（推奨: ディレクトリ分離）:
  python swing_full_pipeline.py \
    --front_dir "C:\\...\\pose\\input\\front" \
    --back_dir  "C:\\...\\pose\\input\\back" \
    --output_dir "C:\\...\\pose\\output" \
    --top_k 3

実行例（単一ディレクトリの自動振り分け）:
  python swing_full_pipeline.py \
    --input_dir  "C:\\...\\pose\\input" \
    --output_dir "C:\\...\\pose\\output"
"""
from __future__ import annotations
import os
import re
import json
import argparse
from datetime import datetime
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================
# 共通設定
# =============================
FPS: float = 30.0
# 固定パス（ユーザー指定の OneDrive 配下）
FIXED_FRONT_DIR = r"C:\Users\htsumura\OneDrive - 同志社大学\デスクトップ\experiment_data_template\pose\input\front"
FIXED_BACK_DIR  = r"C:\Users\htsumura\OneDrive - 同志社大学\デスクトップ\experiment_data_template\pose\input\back"
FIXED_OUTPUT_DIR = r"C:\Users\htsumura\OneDrive - 同志社大学\デスクトップ\experiment_data_template\pose\output"

# =============================
# 前方（front）検知ヘルパ
# =============================

def _to_nan(s: pd.Series) -> pd.Series:
    s = s.copy(); s[s == 0] = np.nan; return s

def _smooth(arr, win: int = 5):
    return pd.Series(arr).rolling(win, center=True, min_periods=1).mean().values

def _load_wrist_xy(df: pd.DataFrame):
    Lx = _to_nan(df.get("WristLeft_X", pd.Series([np.nan]*len(df))))
    Ly = _to_nan(df.get("WristLeft_Y", pd.Series([np.nan]*len(df))))
    Rx = _to_nan(df.get("WristRight_X", pd.Series([np.nan]*len(df))))
    Ry = _to_nan(df.get("WristRight_Y", pd.Series([np.nan]*len(df))))
    if Lx.isna().all() or Ly.isna().all():
        Lx = _to_nan(df.get("HandLeft_X", pd.Series([np.nan]*len(df))))
        Ly = _to_nan(df.get("HandLeft_Y", pd.Series([np.nan]*len(df))))
    if Rx.isna().all() or Ry.isna().all():
        Rx = _to_nan(df.get("HandRight_X", pd.Series([np.nan]*len(df))))
        Ry = _to_nan(df.get("HandRight_Y", pd.Series([np.nan]*len(df))))
    Lx = Lx.interpolate(limit=10).bfill().ffill()
    Ly = Ly.interpolate(limit=10).bfill().ffill()
    Rx = Rx.interpolate(limit=10).bfill().ffill()
    Ry = Ry.interpolate(limit=10).bfill().ffill()
    return Lx.values, Ly.values, Rx.values, Ry.values

def detect_front(df: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    N = len(df)
    t_sec = (df["FrameID"]/FPS).values if "FrameID" in df.columns else (np.arange(N)/FPS)
    Lx, Ly, Rx, Ry = _load_wrist_xy(df)
    Lx_s, Ly_s, Rx_s, Ry_s = map(lambda a: _smooth(a,5), [Lx, Ly, Rx, Ry])
    vLx = _smooth(np.diff(Lx_s, prepend=Lx_s[0]), 3)
    vRx = _smooth(np.diff(Rx_s, prepend=Rx_s[0]), 3)
    vLm = np.sqrt(np.diff(Lx_s, prepend=Lx_s[0])**2 + np.diff(Ly_s, prepend=Ly_s[0])**2)
    vRm = np.sqrt(np.diff(Rx_s, prepend=Rx_s[0])**2 + np.diff(Ry_s, prepend=Ry_s[0])**2)
    vMag = _smooth(0.5*(_smooth(vLm,3)+_smooth(vRm,3)), 5)
    neg_thr = max(np.nanpercentile(np.abs(np.minimum(vLx,0)), 70), 0.2)
    pos_stop_thr = max(np.nanpercentile(np.abs(np.maximum(vLx,0)), 35), 0.1)
    K = max(2, int(0.10*FPS)); H = max(4, int(0.20*FPS)); O = max(3, int(0.12*FPS))
    start_idx=None
    for i in range(0, N-K):
        if np.all(vLx[i:i+K] < -neg_thr) and np.all(vRx[i:i+K] < -neg_thr): start_idx=i; break
    if start_idx is None: start_idx=int(np.argmax(np.gradient(vMag)))
    zero_idx=None
    for j in range(start_idx+1, N):
        if vLx[j-1] < 0 <= vLx[j] and vRx[j-1] < 0 <= vRx[j]: zero_idx=j; break
    if zero_idx is None:
        ssum=vLx+vRx
        for j in range(start_idx+1, N):
            if ssum[j-1] < 0 <= ssum[j]: zero_idx=j; break
    if zero_idx is None: zero_idx=min(start_idx + int(0.4*FPS), N-1)
    horizon=int(1.5*FPS); imp_end=min(N-1, zero_idx+horizon)
    impact_idx= zero_idx + int(np.argmax(vMag[zero_idx:imp_end+1]))
    end_idx=None; eps=np.nanpercentile(np.abs(vLx),25)*0.2+0.02
    for k in range(impact_idx+1, N-H):
        vpos = np.maximum(0.0, 0.5*(vLx[k:k+H]+vRx[k:k+H]))
        low_v = np.all(vpos < pos_stop_thr)
        plateau = np.sum(vpos) < eps*H
        opp = np.all((vLx[k:k+O]*vRx[k:k+O])<0) if k+O<=N else False
        if low_v or plateau or opp: end_idx=k; break
    if end_idx is None:
        k0=min(N-1, impact_idx+int(0.8*FPS)); post=vMag[k0:]
        end_idx = N-1 if len(post)==0 else k0 + int(np.argmin(post))
    min_len=int(0.5*FPS); max_len=int(3.0*FPS)
    if end_idx - start_idx + 1 < min_len: end_idx=min(N-1, start_idx+min_len)
    if end_idx - start_idx + 1 > max_len: end_idx=start_idx+max_len-1
    if end_idx <= start_idx: end_idx=min(N-1, start_idx+min_len)
    seg={"start_idx":int(start_idx),"zero_idx":int(zero_idx),"impact_idx":int(impact_idx),"end_idx":int(end_idx),
         "start_sec":float(t_sec[start_idx]),"zero_sec":float(t_sec[zero_idx]),"impact_sec":float(t_sec[impact_idx]),"end_sec":float(t_sec[end_idx]),
         "duration_sec":float((end_idx-start_idx+1)/FPS)}
    series={"t":t_sec,"vLx":vLx,"vRx":vRx,"vMag":vMag}
    return seg, series

# =============================
# 後方（back）検知ヘルパ（前回答の detect_back を流用）
# =============================
TMAX_SEC: float = 1.8
HEAD_ABS_CAP: float = 35.0
START_END_CAP_SEC: float = 4.0

def _interp(s: pd.Series) -> pd.Series:
    return _to_nan(s).interpolate(limit=10).bfill().ffill()

def _get_col(df: pd.DataFrame, names: List[str]) -> pd.Series:
    for n in names:
        if n in df.columns: return _interp(df[n])
    return pd.Series([np.nan]*len(df))

def _cum_drift(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    dx=np.diff(x, prepend=x[0]); dy=np.diff(y, prepend=y[0]); return np.cumsum(np.sqrt(dx*dx+dy*dy))

def _rolling_inc(arr: np.ndarray, W:int) -> np.ndarray:
    inc=np.zeros_like(arr)
    for i in range(len(arr)):
        j=max(0,i-W); inc[i]=arr[i]-arr[j]
    return inc

def _forward_tilt_deg(sxC: np.ndarray, syC: np.ndarray, hxC: np.ndarray, hyC: np.ndarray) -> np.ndarray:
    dx=sxC-hxC; dy=syC-hyC; return np.degrees(np.arctan2(np.abs(dx), np.abs(dy)+1e-9))

def detect_back(df: pd.DataFrame) -> Dict[str, Any]:
    n=len(df); t=np.arange(n)/FPS
    sxL=_get_col(df,["ShoulderLeft_X","LeftShoulder_X","LShoulder_X"]).values
    syL=_get_col(df,["ShoulderLeft_Y","LeftShoulder_Y","LShoulder_Y"]).values
    sxR=_get_col(df,["ShoulderRight_X","RightShoulder_X","RShoulder_X"]).values
    syR=_get_col(df,["ShoulderRight_Y","RightShoulder_Y","RShoulder_Y"]).values
    hxL=_get_col(df,["HipLeft_X","LeftHip_X","LHip_X"]).values
    hyL=_get_col(df,["HipLeft_Y","LeftHip_Y","LHip_Y"]).values
    hxR=_get_col(df,["HipRight_X","RightHip_X","RHip_X"]).values
    hyR=_get_col(df,["HipRight_Y","RightHip_Y","RHip_Y"]).values
    sxC, syC=(sxL+sxR)/2.0, (syL+syR)/2.0
    hxC, hyC=(hxL+hxR)/2.0, (hyL+hyR)/2.0
    headx=_get_col(df,["Head_X","Nose_X","HeadTop_X"]).values
    heady=_get_col(df,["Head_Y","Nose_Y","HeadTop_Y"]).values
    Cd_head=_cum_drift(headx, heady); Cd_hip=_cum_drift(hxC, hyC); Cd_sum=0.7*Cd_hip+0.3*Cd_head
    W=max(5,int(0.15*FPS)); inc=_rolling_inc(Cd_sum,W)
    low_thr=np.nanpercentile(inc,35); high_thr=np.nanpercentile(inc,70)
    mid=n//2; win=max(W,int(0.4*FPS)); lo,hi=max(0,mid-win),min(n,mid+win)
    impact_idx= lo+int(np.nanargmax(inc[lo:hi])) if hi-lo>5 else int(np.nanargmax(inc))
    K=W; start_idx=0
    for i in range(impact_idx-1, K, -1):
        if np.all(inc[max(0,i-K):i] < low_thr) and np.all(inc[i:min(n,i+K)] > high_thr): start_idx=i; break
    tilt=_smooth(_forward_tilt_deg(sxC,syC,hxC,hyC),5)
    base_lo, base_hi=start_idx, max(start_idx+1, impact_idx)
    tilt_base=float(np.nanmedian(tilt[base_lo:base_hi])) if base_hi>base_lo else float(np.nanmedian(tilt))
    post_seg=heady[min(n-1,impact_idx+W):min(n-1,impact_idx+W+15)]
    signY=np.sign(np.nanmedian(post_seg)-heady[impact_idx]) if len(post_seg)>0 else 1.0
    if signY==0: signY=1.0
    cap_idx_candidates=np.where(Cd_head>=HEAD_ABS_CAP)[0]
    cand_cap=int(cap_idx_candidates[0]) if len(cap_idx_candidates)>0 else None
    H=max(6,int(0.20*FPS)); time_cap_idx=min(n-1, impact_idx+int(TMAX_SEC*FPS))
    cand_post=time_cap_idx
    for k in range(impact_idx+1, time_cap_idx):
        low_back=(k+H<=n) and np.all(inc[k:k+H] < low_thr)
        mean_tilt=float(np.nanmean(tilt[k:k+H])) if k+H<=n else float(tilt[k])
        tilt_rec=(mean_tilt <= max(0.0, tilt_base-5.0)) or (mean_tilt <= 0.7*tilt_base)
        seg=heady[k:min(n,k+H)]; dY=(seg[-1]-heady[k]) if len(seg)>0 else 0.0
        same_dir=np.mean(np.sign(np.diff(seg))) if len(seg)>1 else 0.0
        head_rise=(signY*dY>20.0) and (same_dir*signY>0.5)
        if low_back or tilt_rec or head_rise: cand_post=k; break
    candidates=[cand for cand in [cand_cap, cand_post] if cand is not None]
    end_idx=min(candidates) if len(candidates)>0 else time_cap_idx
    cap4_idx=min(n-1, start_idx+int(START_END_CAP_SEC*FPS))
    if cap4_idx < end_idx: end_idx=cap4_idx
    if end_idx <= start_idx: end_idx=min(n-1, start_idx+1)
    return {"t":t, "Cd_head":Cd_head, "Cd_hip":Cd_hip, "Cd_sum":Cd_sum, "inc":inc, "tilt":tilt, "heady":heady,
            "start_idx":int(start_idx), "impact_idx":int(impact_idx), "end_idx":int(end_idx)}

# =============================
# 可視化 & 出力ユーティリティ
# =============================

def _save_front_plot(series: Dict[str,np.ndarray], seg: Dict[str,Any], out_png: str, title: str) -> None:
    t=series['t']; plt.figure(figsize=(10,3.6))
    plt.plot(t, series['vLx'], label='Left vx'); plt.plot(t, series['vRx'], label='Right vx')
    for key,ls in [(seg['start_sec'],'--'),(seg['zero_sec'],':'),(seg['impact_sec'],'-.'),(seg['end_sec'],'--')]:
        plt.axvline(key, linestyle=ls, linewidth=1)
    plt.xlabel('Time (sec)'); plt.ylabel('X velocity (px/frame)'); plt.title(title)
    plt.legend(); plt.tight_layout(); os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png); plt.close()

def _save_back_plot(r: Dict[str,Any], out_png: str, title: str) -> None:
    t=r['t']; plt.figure(figsize=(12,9))
    ax1=plt.subplot(3,1,1)
    ax1.plot(t,r['Cd_head'],label='Head drift'); ax1.plot(t,r['Cd_hip'],label='Hip drift'); ax1.plot(t,r['Cd_sum'],label='Weighted sum')
    ax1.axhline(HEAD_ABS_CAP, linestyle='--', label=f'ABS Head cap={HEAD_ABS_CAP:g}')
    for x,ls in [(t[r['start_idx']],'--'),(t[r['impact_idx']],':'),(t[r['end_idx']],'--')]: ax1.axvline(x, linestyle=ls)
    ax1.set_ylabel('Cum drift (px)'); ax1.legend()
    ax2=plt.subplot(3,1,2, sharex=ax1); ax2.plot(t, r['inc'])
    for x,ls in [(t[r['start_idx']],'--'),(t[r['impact_idx']],':'),(t[r['end_idx']],'--')]: ax2.axvline(x, linestyle=ls)
    ax2.set_ylabel('Increment')
    ax3=plt.subplot(3,1,3, sharex=ax1); ax3.plot(t, r['tilt'], label='Tilt'); ax3.plot(t, r['heady'], label='HeadY')
    for x,ls in [(t[r['start_idx']],'--'),(t[r['impact_idx']],':'),(t[r['end_idx']],'--')]: ax3.axvline(x, linestyle=ls)
    ax3.legend(); ax3.set_xlabel('Time (s)')
    plt.tight_layout(); os.makedirs(os.path.dirname(out_png), exist_ok=True); plt.savefig(out_png); plt.close()

# =============================
# 教示文選定（先ほどの teaching_selection を内蔵・簡略化版）
# =============================
PAT_ADDR = re.compile(r"address|addr", re.IGNORECASE)
PAT_STROKE = re.compile(r"stroke|swing|swing_only|back_swing", re.IGNORECASE)

TEACHING_TEXT={
    '①':'肩・肘・手首で五角形を形成してください。',
    '②':'両肩のラインを地面と平行に保ってください。',
    '③':'手首の角度を維持したままストロークしてください。',
    '④':'ストローク中、腰の高さを一定に保ってください。',
    '⑤':'ストローク中、頭の高さを一定に保ってください。',
    '⑥':'ストローク中、上体を前傾姿勢に固定してください。',
    '⑦':'インパクト時に左肘の角度を90度近くにしてください。',
    '⑧':'パターヘッドの軌道を直線にしてください。',
    '⑨':'両肘の間隔を一定に保ってください。',
    '⑩':'肘を体の側面につけてください。',
}

from math import isnan

def _angle_between(v1, v2):
    n1=np.linalg.norm(v1,axis=-1); n2=np.linalg.norm(v2,axis=-1)
    denom=np.clip(n1*n2,1e-9,None); cos_t=np.sum(v1*v2,axis=-1)/denom; cos_t=np.clip(cos_t,-1.0,1.0)
    return np.degrees(np.arccos(cos_t))

def _point_line_distance_norm_to_torso(pt, shoulder, hip):
    torso_vec=hip-shoulder; torso_len=np.linalg.norm(torso_vec,axis=1); torso_len=np.clip(torso_len,1e-9,None)
    torso_dir=torso_vec/torso_len[:,None]; proj_len=np.sum((pt-shoulder)*torso_dir,axis=1)
    proj_pt=shoulder+proj_len[:,None]*torso_dir; dist=np.linalg.norm(pt-proj_pt,axis=1)
    return dist/torso_len

def _safe_std(a): a=np.asarray(a); return np.nan if a.size==0 else float(np.std(a))

def _safe_mean(a): a=np.asarray(a); return np.nan if a.size==0 else float(np.mean(a))

def extract_address_features(df):
    feats={}
    try:
        shoulderR=df[['ShoulderRight_X','ShoulderRight_Y']].values
        hipR=df[['HipRight_X','HipRight_Y']].values
        kneeR=df[['KneeRight_X','KneeRight_Y']].values
        torso_vec=shoulderR-hipR; thigh_vec=kneeR-hipR
        hip_angles=_angle_between(torso_vec, thigh_vec); feats['⑥']=_safe_mean(hip_angles)
    except Exception: feats['⑥']=np.nan
    try:
        elbowR=df[['ElbowRight_X','ElbowRight_Y']].values
        dist_norm=_point_line_distance_norm_to_torso(elbowR, shoulderR, hipR); feats['⑩']=_safe_mean(dist_norm)
    except Exception: feats['⑩']=np.nan
    try: feats['②']=_safe_mean(np.abs(df['ShoulderLeft_Y'].values-df['ShoulderRight_Y'].values))
    except Exception: feats['②']=np.nan
    try:
        wristR=df[['WristRight_X','WristRight_Y']].values; upper=shoulderR-elbowR; lower=wristR-elbowR
        elbow_angle=_angle_between(upper, lower); feats['①']=_safe_mean(elbow_angle)
    except Exception: feats['①']=np.nan
    return feats

def _angle_at_joint(a,b,c): return _angle_between(a-b, c-b)

def _linear_fit_r2(x,y):
    x=np.asarray(x).reshape(-1,1); y=np.asarray(y)
    if len(x)<3: return np.nan, np.nan
    from sklearn.linear_model import LinearRegression
    model=LinearRegression(); model.fit(x,y); y_pred=model.predict(x); r2=model.score(x,y)
    resid=y-y_pred; return r2, float(np.std(resid))

def _min_y_frame_index(y): return None if len(y)==0 else int(np.argmin(y))

def extract_stroke_features(df):
    feats={}
    try:
        elbowR=df[['ElbowRight_X','ElbowRight_Y']].values
        wristR=df[['WristRight_X','WristRight_Y']].values
        handR =df[['HandRight_X','HandRight_Y' ]].values
        wrist_angle=_angle_at_joint(elbowR, wristR, handR); feats['③']=_safe_std(wrist_angle)
    except Exception: feats['③']=np.nan
    try:
        hipL_y=df['HipLeft_Y'].values; hipR_y=df['HipRight_Y'].values; feats['④']=_safe_std((hipL_y+hipR_y)/2.0)
    except Exception: feats['④']=np.nan
    try: feats['⑤']=_safe_std(df['Head_Y'].values)
    except Exception: feats['⑤']=np.nan
    try:
        r2,sd=_linear_fit_r2(df['WristRight_X'].values, df['WristRight_Y'].values); feats['⑧_R2'],feats['⑧_SD']=r2,sd
    except Exception: feats['⑧_R2'],feats['⑧_SD']=np.nan,np.nan
    try:
        elbow_dist_x=df['ElbowRight_X'].values - df['ElbowLeft_X'].values; feats['⑨']=_safe_std(elbow_dist_x)
    except Exception: feats['⑨']=np.nan
    try:
        idx=_min_y_frame_index(df['WristRight_Y'].values)
        if idx is not None:
            shoulderL=df[['ShoulderLeft_X','ShoulderLeft_Y']].values
            elbowL   =df[['ElbowLeft_X','ElbowLeft_Y']].values
            wristL   =df[['WristLeft_X','WristLeft_Y']].values
            if np.any(np.isnan([shoulderL[idx,0],shoulderL[idx,1],elbowL[idx,0],elbowL[idx,1],wristL[idx,0],wristL[idx,1]])):
                shoulder=df[['ShoulderRight_X','ShoulderRight_Y']].values
                elbow   =df[['ElbowRight_X','ElbowRight_Y']].values
                wrist   =df[['WristRight_X','WristRight_Y']].values
                feats['⑦']=float(_angle_at_joint(shoulder[idx:idx+1], elbow[idx:idx+1], wrist[idx:idx+1])[0])
            else:
                feats['⑦']=float(_angle_at_joint(shoulderL[idx:idx+1], elbowL[idx:idx+1], wristL[idx:idx+1])[0])
    except Exception: feats['⑦']=np.nan
    return feats

DEFAULT_METRICS={
    '①': {'mean':155.0,'ideal':145.0,'sd':5.0,'direction':'min'},
    '②': {'mean':4.0,'ideal':2.0,'sd':1.5,'direction':'min'},
    '⑥': {'mean':165.0,'ideal':150.0,'sd':8.0,'direction':'min'},
    '⑩': {'mean':0.06,'ideal':0.03,'sd':0.02,'direction':'min'},
    '③': {'mean':4.87,'ideal':2.84,'sd':0.98,'direction':'min'},
    '④': {'mean':6.77,'ideal':3.37,'sd':3.14,'direction':'min'},
    '⑤': {'mean':8.62,'ideal':4.61,'sd':4.25,'direction':'min'},
    '⑧_R2': {'mean':0.29,'ideal':0.884,'sd':0.35,'direction':'max'},
    '⑧_SD': {'mean':5.04,'ideal':2.60,'sd':4.26,'direction':'min'},
    '⑨': {'mean':5.0,'ideal':3.0,'sd':2.0,'direction':'min'},
    '⑦': {'mean':90.0,'ideal':90.0,'sd':10.0,'direction':'min'},
}

def score_items(values_dict, metric_definitions):
    rows=[]
    for code,val in values_dict.items():
        if code not in metric_definitions: continue
        cfg=metric_definitions[code]; mu,sd=cfg['mean'], (cfg['sd'] if cfg['sd'] else 1e-9)
        ideal, direction = cfg['ideal'], cfg.get('direction','min')
        if direction=='min': z=(val-mu)/sd; dist=max(0.0, val-ideal)/sd
        else: z=(mu-val)/sd; dist=max(0.0, ideal-val)/sd
        rows.append({'教示コード':code,'教示文':TEACHING_TEXT.get(code,''),'実測値':round(float(val),3) if val==val else np.nan,
                     '理想値':round(float(ideal),3),'差分':round(float(val-ideal),3) if val==val else np.nan,
                     'Zスコア':round(float(z),3) if z==z else np.nan,'距離スコア':round(float(dist),3) if dist==dist else np.nan})
    return pd.DataFrame(rows)

def select_instructions(scored_df, top_k=3):
    return scored_df.sort_values('距離スコア', ascending=False).head(top_k)

# =============================
# 第五層（Layer-5）ペイロード生成ユーティリティ
# =============================
L5_ID_MAP = {
    "①": "I-01",
    "②": "I-02",
    "③": "I-03",
    "④": "I-04",
    "⑤": "I-05",
    "⑥": "I-06",
    "⑦": "I-07",
    "⑧_R2": "I-08a",
    "⑧_SD": "I-08b",
    "⑨": "I-09",
    "⑩": "I-10",
}

L5_INSTR_MAP = {
    "①": "肩・肘・手首で五角形を形成する",
    "②": "両肩のラインを地面と平行に保つ",
    "③": "手首の角度を維持したままストロークする",
    "④": "ストローク中は腰の高さを一定に保つ",
    "⑤": "ストローク中は頭の高さを一定に保つ",
    "⑥": "上体の前傾を固定する",
    "⑦": "インパクト時の左肘角を90度に近づける",
    "⑧_R2": "パターヘッドの軌道を直線に近づける（R2）",
    "⑧_SD": "パターヘッド軌道のばらつきを減らす（残差SD）",
    "⑨": "両肘の間隔を一定に保つ",
    "⑩": "肘を体の側面につける",
}

def _bounded_distance_score(dist: float) -> float:
    if dist is None or (isinstance(dist, float) and np.isnan(dist)):
        return np.nan
    if dist < 0:
        dist = 0.0
    return float(1.0 - np.exp(-dist))

_DEF_DIR_MIN = set(["①","②","③","④","⑤","⑥","⑩","⑧_SD","⑨","⑦"])  # 小さいほど良い
_DEF_DIR_MAX = set(["⑧_R2"])  # 大きいほど良い

_LABEL_MAP = {
    "⑥": "股関節角", "⑩": "肘-体幹距離", "②": "肩ライン差", "①": "肘角（アドレス）",
    "③": "手首角ばらつき", "④": "腰高さばらつき", "⑤": "頭高さばらつき",
    "⑧_R2": "軌道直線性R2", "⑧_SD": "軌道残差SD", "⑨": "両肘間隔ばらつき", "⑦": "インパクト肘角偏差"
}

def _delta_note_text(code: str, prev_val: float | None, now_val: float | None) -> str | None:
    if prev_val is None or (isinstance(prev_val, float) and np.isnan(prev_val)) or \
       now_val is None or (isinstance(now_val, float) and np.isnan(now_val)):
        return None
    delta = now_val - prev_val
    if code in _DEF_DIR_MIN:
        direction_word = "改善" if delta < 0 else ("悪化" if delta > 0 else "変化なし")
    elif code in _DEF_DIR_MAX:
        direction_word = "改善" if delta > 0 else ("悪化" if delta < 0 else "変化なし")
    else:
        direction_word = "変化"
    label = _LABEL_MAP.get(code, code)
    return f"{label} {delta:+.2f} ({direction_word})"


def build_layer5_payload_from_scored(scored_df: pd.DataFrame,
                                     feature_values: dict,
                                     metric_defs: dict,
                                     prev_feature_values: dict | None = None,
                                     key: str | None = None) -> pd.DataFrame:
    rows = []
    for _, r in scored_df.iterrows():
        code = str(r.get("教示コード"))
        if not code:
            continue
        id_ = L5_ID_MAP.get(code, code)
        instr = L5_INSTR_MAP.get(code, str(r.get("教示文", "")))
        ideal = metric_defs.get(code, {}).get("ideal", np.nan)
        actual = feature_values.get(code, np.nan)
        diff = actual - ideal if (pd.notna(actual) and pd.notna(ideal)) else np.nan
        z = r.get("Zスコア", np.nan)
        raw_dist = r.get("距離スコア", np.nan)
        dscore = _bounded_distance_score(raw_dist if pd.notna(raw_dist) else np.nan)
        prev_val = (prev_feature_values or {}).get(code, np.nan)
        delta_note = _delta_note_text(code, prev_val, actual)
        rows.append({
            "sample_key": key,
            "id": id_,
            "instruction": instr,
            "delta_note": delta_note,
            "ideal_value": round(float(ideal), 3) if pd.notna(ideal) else np.nan,
            "actual_value": round(float(actual), 3) if pd.notna(actual) else np.nan,
            "difference": round(float(diff), 3) if pd.notna(diff) else np.nan,
            "z_score": round(float(z), 3) if pd.notna(z) else np.nan,
            "distance_score": round(float(dscore), 3) if pd.notna(dscore) else np.nan,
        })
    return pd.DataFrame(rows)

# =============================
# バッチ実行
# =============================

def _list_csv(dirpath: str) -> List[str]:
    import glob
    return sorted(glob.glob(os.path.join(dirpath, '*.csv'))) if dirpath and os.path.isdir(dirpath) else []


def run_front_folder(input_dir: str, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    files=_list_csv(input_dir)
    rows=[]
    for path in files:
        base=os.path.splitext(os.path.basename(path))[0]
        df=pd.read_csv(path)
        seg, series = detect_front(df)
        s,e=seg['start_idx'], seg['end_idx']
        trimmed=df.iloc[s:e+1].copy()
        out_csv=os.path.join(out_dir, f'{base}_swing_only_v2.csv')
        trimmed.to_csv(out_csv, index=False)
        out_png=os.path.join(out_dir, f'{base}_vx_plot_v2.png')
        _save_front_plot(series, seg, out_png, f'{base}: start/zero/impact/end')
        rows.append({'file':os.path.basename(path), 'start_frame':int(s),'zero_frame':seg['zero_idx'],'impact_frame':seg['impact_idx'],'end_frame':int(e),
                     'start_sec':seg['start_sec'],'zero_sec':seg['zero_sec'],'impact_sec':seg['impact_sec'],'end_sec':seg['end_sec'],
                     'duration_sec':seg['duration_sec'],'trimmed_csv':out_csv,'plot_png':out_png})
    summary=pd.DataFrame(rows); summary.to_csv(os.path.join(out_dir,'summary.csv'), index=False)
    return out_dir


def run_back_folder(input_dir: str, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    files=_list_csv(input_dir)
    rows=[]
    for path in files:
        base=os.path.splitext(os.path.basename(path))[0]
        df=pd.read_csv(path); r=detect_back(df)
        s,imp,e=r['start_idx'], r['impact_idx'], r['end_idx']
        trimmed=df.iloc[s:e+1].copy(); out_csv=os.path.join(out_dir, f'{base}_back_swing_only_v2.csv'); trimmed.to_csv(out_csv, index=False)
        out_png=os.path.join(out_dir, f'{base}_back_plot.png'); _save_back_plot(r, out_png, f'{base} (back)')
        t=r['t']
        rows.append({'file':os.path.basename(path),'start_frame':int(s),'impact_frame':int(imp),'end_frame':int(e),
                     'start_sec':float(t[s]),'impact_sec':float(t[imp]),'end_sec':float(t[e]),
                     'duration_sec':float((e-s+1)/FPS),'trimmed_csv':out_csv,'plot_png':out_png})
    summary=pd.DataFrame(rows); summary.to_csv(os.path.join(out_dir,'summary.csv'), index=False)
    return out_dir


def _pair_address_stroke(files: List[str]) -> Dict[str, Dict[str,str]]:
    groups: Dict[str, Dict[str,str]]={}
    for p in files:
        base=os.path.splitext(os.path.basename(p))[0]
        key=re.sub(r'(address|addr|stroke|swing_only|back_swing|back_plot|vx_plot_v2)', '', base, flags=re.IGNORECASE)
        role='address' if PAT_ADDR.search(base) else ('stroke' if PAT_STROKE.search(base) else 'unknown')
        g=groups.setdefault(key,{}); g[role]=p
    return groups


def _split_address_from_stroke(df: pd.DataFrame, addr_seconds: float = 0.3) -> Tuple[pd.DataFrame, pd.DataFrame]:
    n=len(df); m=max(1,int(addr_seconds*FPS)); m=min(m,n); return df.iloc[:m].copy(), df.copy()


def run_teaching_on_trimmed(trimmed_root: str, out_dir: str, top_k:int=3, addr_seconds:float=0.3) -> str:
    os.makedirs(out_dir, exist_ok=True)
    front_csv=_list_csv(os.path.join(trimmed_root, 'front'))
    back_csv =_list_csv(os.path.join(trimmed_root, 'back'))
    files=list(set(front_csv+back_csv))
    if not files:
        files=_list_csv(trimmed_root)
    groups=_pair_address_stroke(files)

    rows=[]
    l5_all_rows = []
    for key,g in groups.items():
        addr_path=g.get('address'); stroke_path=g.get('stroke') or g.get('unknown')
        if not stroke_path: continue
        stroke_df=pd.read_csv(stroke_path)
        if addr_path and os.path.exists(addr_path): address_df=pd.read_csv(addr_path)
        else: address_df, stroke_df = _split_address_from_stroke(stroke_df, addr_seconds=addr_seconds)
        # 特徴抽出
        addr_feats=extract_address_features(address_df)
        strk_feats=extract_stroke_features(stroke_df)
        if not np.isnan(strk_feats.get('⑦', np.nan)):
            strk_feats['⑦']=abs(strk_feats['⑦']-90.0)
        feats={**addr_feats, **strk_feats}
        scored=score_items(feats, DEFAULT_METRICS)
        selected=select_instructions(scored, top_k=top_k)
        # 保存
        base_out = re.sub(r'\W+', '_', key).strip('_') or 'sample'
        feats_path=os.path.join(out_dir, f'{base_out}_features.json')
        scored_path=os.path.join(out_dir, f'{base_out}_scored.csv')
        selected_path=os.path.join(out_dir, f'{base_out}_selected_top{top_k}.csv')
        with open(feats_path,'w',encoding='utf-8') as f: json.dump(feats,f,ensure_ascii=False,indent=2)
        scored.to_csv(scored_path,index=False); selected.to_csv(selected_path,index=False)
        rows.append({'key':key,'features_json':feats_path,'scored_csv':scored_path,'selected_csv':selected_path,
                     'top1_教示コード': selected.iloc[0]['教示コード'] if len(selected)>0 else None,
                     'top1_教示文':   selected.iloc[0]['教示文']   if len(selected)>0 else None})
        # ▼ Layer-5 ペイロード（サンプル別）
        prev_vals = None  # 過去比較があればここに dict を入れる
        l5_df = build_layer5_payload_from_scored(scored, feats, DEFAULT_METRICS, prev_vals, key=key)
        l5_path = os.path.join(out_dir, f'{base_out}_layer5_payload.csv')
        l5_df.to_csv(l5_path, index=False)
        l5_all_rows.append(l5_df)

    summary=pd.DataFrame(rows)
    summary.to_csv(os.path.join(out_dir,'summary.csv'), index=False)

    # ▼ すべてのサンプルを縦結合した Layer-5 ペイロード（集約）
    if l5_all_rows:
        l5_all = pd.concat(l5_all_rows, axis=0, ignore_index=True)
        l5_all.to_csv(os.path.join(out_dir, 'layer5_payload_all.csv'), index=False)
    else:
        # 何も無い場合でも空ファイルを出しておく
        pd.DataFrame(columns=["sample_key","id","instruction","delta_note","ideal_value","actual_value","difference","z_score","distance_score"]).to_csv(
            os.path.join(out_dir, 'layer5_payload_all.csv'), index=False
        )

    return out_dir

# =============================
# 入口
# =============================

def run_teaching_on_trimmed_v2(trimmed_root: str, out_dir: str, addr_seconds:float=0.3):
    os.makedirs(out_dir, exist_ok=True)
    front_csv=_list_csv(os.path.join(trimmed_root, 'front'))
    back_csv =_list_csv(os.path.join(trimmed_root, 'back'))
    files=list(set(front_csv+back_csv))
    if not files:
        files=_list_csv(trimmed_root)
    groups=_pair_address_stroke(files)

    rows=[]
    scored_medians = {}
    feature_rows = []

    for key,g in groups.items():
        addr_path=g.get('address'); stroke_path=g.get('stroke') or g.get('unknown')
        if not stroke_path: continue
        stroke_df=pd.read_csv(stroke_path)
        if addr_path and os.path.exists(addr_path): address_df=pd.read_csv(addr_path)
        else: address_df, stroke_df = _split_address_from_stroke(stroke_df, addr_seconds=addr_seconds)
        # 特徴抽出
        addr_feats=extract_address_features(address_df)
        strk_feats=extract_stroke_features(stroke_df)
        if not np.isnan(strk_feats.get('⑦', np.nan)):
            strk_feats['⑦']=abs(strk_feats['⑦']-90.0)
        feats={**addr_feats, **strk_feats}
        feature_rows.append(feats)

        scored=score_items(feats, DEFAULT_METRICS)
        selected=select_instructions(scored, top_k=3)
        # 保存（個別）
        base_out = re.sub('[^A-Za-z0-9_]+', '_', key).strip('_') or 'sample'
        feats_path=os.path.join(out_dir, f'{base_out}_features.json')
        scored_path=os.path.join(out_dir, f'{base_out}_scored.csv')
        selected_path=os.path.join(out_dir, f'{base_out}_selected_top3.csv')
        with open(feats_path,'w',encoding='utf-8') as f: json.dump(feats,f,ensure_ascii=False,indent=2)
        scored.to_csv(scored_path,index=False); selected.to_csv(selected_path,index=False)
        rows.append({'key':key,'features_json':feats_path,'scored_csv':scored_path,'selected_csv':selected_path,
                     'top1_教示コード': selected.iloc[0]['教示コード'] if len(selected)>0 else None,
                     'top1_教示文':   selected.iloc[0]['教示文']   if len(selected)>0 else None})
        # 距離スコアの収集
        for _, r in scored.iterrows():
            code = str(r['教示コード'])
            d = r.get('距離スコア', np.nan)
            if code not in scored_medians: scored_medians[code] = []
            if pd.notna(d): scored_medians[code].append(float(d))

    summary=pd.DataFrame(rows)
    summary.to_csv(os.path.join(out_dir,'summary.csv'), index=False)

    # 代表（median）を作成
    feat_df = pd.DataFrame(feature_rows) if feature_rows else pd.DataFrame()
    rep_features_median = {}
    if not feat_df.empty:
        for col in feat_df.columns:
            rep_features_median[col] = float(pd.to_numeric(feat_df[col], errors='coerce').median())

    # 距離スコアの中央値で Top3 教示を決定
    med_dist = []
    for code, vals in scored_medians.items():
        if len(vals)==0: continue
        med = float(np.median(np.array(vals)))
        med_dist.append({'教示コード': code, 'median_距離スコア': med})
    med_df = pd.DataFrame(med_dist).sort_values('median_距離スコア', ascending=False).head(3)

    return out_dir, med_df, rep_features_median


def build_block_payload(teaching_dir: str, med_top3_df: pd.DataFrame, rep_features_median: dict, prev_teaching_dir: str | None):
    prev_rep = None
    if prev_teaching_dir:
        p = os.path.join(prev_teaching_dir, 'block_representative.json')
        if os.path.exists(p):
            try:
                with open(p, 'r', encoding='utf-8') as f:
                    prev_rep = json.load(f)
            except Exception:
                prev_rep = None
    prev_feat = (prev_rep or {}).get('features_median', {})

    rep_scored = score_items(rep_features_median, DEFAULT_METRICS)
    rep_scored = rep_scored.set_index('教示コード') if not rep_scored.empty else pd.DataFrame()

    rows=[]
    for _, rr in (med_top3_df if isinstance(med_top3_df, pd.DataFrame) else pd.DataFrame()).iterrows():
        code = str(rr['教示コード'])
        id_ = L5_ID_MAP.get(code, code)
        instr = L5_INSTR_MAP.get(code, TEACHING_TEXT.get(code, ''))
        actual = rep_features_median.get(code, np.nan)
        if not rep_scored.empty and code in rep_scored.index:
            ideal = rep_scored.loc[code, '理想値']
            diff  = rep_scored.loc[code, '差分']
            z     = rep_scored.loc[code, 'Zスコア']
        else:
            ideal = DEFAULT_METRICS.get(code, {}).get('ideal', np.nan)
            diff = (actual - ideal) if (pd.notna(actual) and pd.notna(ideal)) else np.nan
            z = np.nan
        d_med = float(rr['median_距離スコア']) if pd.notna(rr['median_距離スコア']) else np.nan
        d01 = _bounded_distance_score(d_med)
        pv = prev_feat.get(code, np.nan)
        if pd.notna(pv) and pd.notna(actual):
            delta = float(actual) - float(pv)
            if code in _DEF_DIR_MIN:
                direction = '改善' if delta < 0 else ('悪化' if delta > 0 else '変化なし')
            elif code in _DEF_DIR_MAX:
                direction = '改善' if delta > 0 else ('悪化' if delta < 0 else '変化なし')
            else:
                direction = '変化'
            label = _LABEL_MAP.get(code, code)
            delta_note = f"{label} {delta:+.2f} ({direction})"
        else:
            delta_note = None
        rows.append({
            'id': id_,
            'instruction': instr,
            'delta_note': delta_note,
            'ideal_value': round(float(ideal),3) if pd.notna(ideal) else np.nan,
            'actual_value': round(float(actual),3) if pd.notna(actual) else np.nan,
            'difference': round(float(diff),3) if pd.notna(diff) else np.nan,
            'z_score': round(float(z),3) if pd.notna(z) else np.nan,
            'distance_score': round(float(d01),3) if pd.notna(d01) else np.nan,
        })
    df_out = pd.DataFrame(rows)
    df_out.to_csv(os.path.join(teaching_dir, 'layer5_payload_block.csv'), index=False)
    return df_out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--block_id', type=str, default=None, help='ブロック識別子（例: pre, block1 など）')
    ap.add_argument('--subject', type=str, default=None, help='被験者ID（例: 1 や S01）')
    ap.add_argument('--day', type=str, default=None, help='何日目（例: 1, 2）')
    ap.add_argument('--prev_teaching_dir', type=str, default=None, help='前回ブロックの teaching フォルダ（比較用）')
    ap.add_argument('--addr_seconds', type=float, default=0.3)
    args=ap.parse_args()

    # ==== 出力ルート名（括弧なし・英数字/ハイフンのみの拡張部）====
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    s = (args.subject or 'NA')
    d = (args.day or 'NA')
    b = (args.block_id or 'NA')
    stamp = f"PIPE_{ts}__{s}-{d}-{b}"

    out_root = os.path.join(FIXED_OUTPUT_DIR, stamp)
    block_dir = os.path.join(out_root, f"block_{args.block_id}" if args.block_id else "block")
    out_front = os.path.join(block_dir, 'front')
    out_back  = os.path.join(block_dir, 'back')
    out_teach = os.path.join(block_dir, 'teaching')
    os.makedirs(block_dir, exist_ok=True)

    # ==== 実行ログ（最小）====
    print(f"[SwingPipeline] start -> {stamp}")
    print(f"  front_dir = {FIXED_FRONT_DIR}")
    print(f"  back_dir  = {FIXED_BACK_DIR}")
    print(f"  out_root  = {out_root}")

    # ==== front/back 実行（存在する場合のみ）====
    if os.path.isdir(FIXED_FRONT_DIR):
        run_front_folder(FIXED_FRONT_DIR, out_front)
    else:
        print("  [warn] front input dir not found -> skip")
    if os.path.isdir(FIXED_BACK_DIR):
        run_back_folder(FIXED_BACK_DIR, out_back)
    else:
        print("  [warn] back input dir not found -> skip")

    # ==== 教示選定（front/backのトリミング成果をまとめて評価）====
    _, med_top3_df, rep_features_median = run_teaching_on_trimmed_v2(block_dir, out_teach, addr_seconds=args.addr_seconds)

    # 代表メタ JSON
    rep_meta = {
        'block_id': args.block_id,
        'subject': args.subject,
        'day': args.day,
        'n_samples': int(len(_list_csv(out_front)) + len(_list_csv(out_back))),
        'features_median': rep_features_median,
        'top3_median_distance': med_top3_df.to_dict(orient='records') if isinstance(med_top3_df, pd.DataFrame) else [],
    }
    os.makedirs(out_teach, exist_ok=True)
    with open(os.path.join(out_teach, 'block_representative.json'), 'w', encoding='utf-8') as f:
        json.dump(rep_meta, f, ensure_ascii=False, indent=2)

    # 第五層ペイロード（代表Top3のみ）
    build_block_payload(out_teach, med_top3_df, rep_features_median, args.prev_teaching_dir)

    result={
        "output_root": out_root,
        "block_dir": block_dir,
        "front": out_front if os.path.isdir(out_front) else None,
        "back": out_back if os.path.isdir(out_back) else None,
        "teaching": out_teach,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("[SwingPipeline] done.")

if __name__=='__main__':
    main()
