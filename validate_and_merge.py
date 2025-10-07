from pathlib import Path
import pandas as pd
if __name__ == "__main__":
    base = Path(__file__).parent
    master = pd.read_csv(base/"master_sessions.csv")
    master["improvement"] = master["post_score"] - master["pre_score"]
    master["improvement_rate"] = (master["improvement"] / master["pre_score"]).round(4)
    # GAAIS
    gaais = pd.read_csv(base/"questionnaires/GAAIS.csv")
    g_items = [c for c in gaais.columns if c.startswith("gaais_")]
    gaais["gaais_total"] = gaais[g_items].sum(axis=1)
    gaais["gaais_mean"]  = gaais[g_items].mean(axis=1)
    # LW
    lw = pd.read_csv(base/"questionnaires/LewthwaiteWulf.csv")
    l_items = [c for c in lw.columns if c.startswith("lw_")]
    lw["lw_mean"] = lw[l_items].mean(axis=1)
    # Instructions
    import glob
    instr_paths = glob.glob(str(base/"instruction_logs/*_instructions.csv"))
    instr = pd.concat([pd.read_csv(p) for p in instr_paths], ignore_index=True)
    instr_agg = (instr.groupby("session_id")
                 .agg(instruction_count=("instruction_id","count"),
                      unique_instructions=("instruction_id","nunique"))
                 .reset_index())
    # Pose
    pose_paths = glob.glob(str(base/"pose/*_pose.csv"))
    rows = []
    for p in pose_paths:
        sid = Path(p).name.split("_pose.csv")[0]
        df = pd.read_csv(p)
        cols_mean = [c for c in df.columns if c != "frame"]
        s = df[cols_mean].mean(numeric_only=True).to_dict()
        s["session_id"] = sid
        rows.append(s)
    pose = pd.DataFrame(rows)
    merged = master.merge(gaais[["session_id","gaais_total","gaais_mean"]], on="session_id", how="left")
    merged = merged.merge(lw[["session_id","lw_mean"]], on="session_id", how="left")
    merged = merged.merge(instr_agg, on="session_id", how="left")
    merged = merged.merge(pose, on="session_id", how="left")
    out = base/"outputs"/"analysis_table.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out, index=False)
    print(f"Saved merged table: {out}")