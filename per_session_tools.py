# per_session_tools.py
# Usage examples:
#   from per_session_tools import summarize_session
#   df_summary = summarize_session("S001D01", base_dir=".")
#
#   # Or CLI:
#   # python -m per_session_tools S001D01

from __future__ import annotations
from pathlib import Path
import sys
import pandas as pd

def _read_csv_safe(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)

def _numeric_mean(df: pd.DataFrame, exclude: list[str] | None = None) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=float)
    ex = set(exclude or [])
    cols = [c for c in df.columns if c not in ex]
    return df[cols].mean(numeric_only=True)

def locate_session_paths(session_id: str, base_dir: str | Path = ".") -> dict:
    base = Path(base_dir)
    master = pd.read_csv(base/"master_sessions.csv")
    row = master.loc[master["session_id"] == session_id]
    if row.empty:
        raise ValueError(f"session_id '{session_id}' not found in master_sessions.csv")
    rec = row.iloc[0].to_dict()
    # Resolve relative file paths
    def r(pcol):
        p = Path(rec.get(pcol, "")) if rec.get(pcol) else Path("")
        return (base/p).resolve()
    return {
        "session": rec,
        "gaais": r("gaais_csv_path"),
        "lw": r("lw_csv_path"),
        "ilog": r("instruction_log_path"),
        "pose": r("pose_csv_path"),
        "base": base.resolve()
    }

def load_session(session_id: str, base_dir: str | Path = ".") -> dict[str, pd.DataFrame | dict]:
    paths = locate_session_paths(session_id, base_dir=base_dir)
    sess_meta = paths["session"]

    gaais = _read_csv_safe(paths["gaais"])
    lw    = _read_csv_safe(paths["lw"])
    ilog  = _read_csv_safe(paths["ilog"])
    pose  = _read_csv_safe(paths["pose"])

    # Filter to this session_id if the files contain multiple sessions
    def only_sid(df):
        if df.empty or "session_id" not in df.columns:
            return df
        return df[df["session_id"] == session_id].copy()
    gaais = only_sid(gaais)
    lw    = only_sid(lw)
    ilog  = only_sid(ilog)
    # pose files are per-session by convention

    return {"meta": sess_meta, "gaais": gaais, "lw": lw, "instructions": ilog, "pose": pose, "paths": paths}

def summarize_session(session_id: str, base_dir: str | Path = ".") -> pd.DataFrame:
    data = load_session(session_id, base_dir=base_dir)
    meta = data["meta"]
    gaais = data["gaais"]
    lw    = data["lw"]
    ilog  = data["instructions"]
    pose  = data["pose"]

    # Scalars from master
    summary = {
        "session_id": session_id,
        "participant_id": meta.get("participant_id", ""),
        "session_date": meta.get("session_date", ""),
        "day_index": meta.get("day_index", ""),
        "pre_score": meta.get("pre_score", ""),
        "post_score": meta.get("post_score", ""),
    }
    # Improvements
    try:
        pre = float(meta.get("pre_score"))
        post = float(meta.get("post_score"))
        summary["improvement"] = post - pre
        summary["improvement_rate"] = (post - pre) / pre if pre else None
    except Exception:
        summary["improvement"] = None
        summary["improvement_rate"] = None

    # GAAIS and LW aggregates (if present)
    if not gaais.empty:
        gitems = [c for c in gaais.columns if c.startswith("gaais_")]
        if gitems:
            summary["gaais_total"] = float(gaais[gitems].sum(axis=1).iloc[0])
            summary["gaais_mean"]  = float(gaais[gitems].mean(axis=1).iloc[0])
    if not lw.empty:
        litems = [c for c in lw.columns if c.startswith("lw_")]
        if litems:
            summary["lw_mean"] = float(lw[litems].mean(axis=1).iloc[0])

    # Instruction counts
    if not ilog.empty:
        summary["instruction_count"] = int(ilog["instruction_id"].count()) if "instruction_id" in ilog.columns else int(len(ilog))
        summary["unique_instructions"] = int(ilog["instruction_id"].nunique()) if "instruction_id" in ilog.columns else None

    # Pose quick means
    if not pose.empty:
        means = _numeric_mean(pose, exclude=["frame"]).to_dict()
        for k, v in means.items():
            summary[f"pose_mean__{k}"] = float(v)

    df = pd.DataFrame([summary])

    # Save
    base = Path(base_dir)
    out = base/"outputs"/f"{session_id}_summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m per_session_tools <SESSION_ID> [BASE_DIR='.']")
        sys.exit(1)
    sid = sys.argv[1]
    base_dir = sys.argv[2] if len(sys.argv) > 2 else "."
    df = summarize_session(sid, base_dir=base_dir)
    print(df.to_string(index=False))