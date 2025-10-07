
import argparse
import os
import re
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


def extract_numeric(value):
    # Extract leading integer from strings like '7 非常によく当てはまる'
    if pd.isna(value):
        return np.nan
    m = re.match(r"\s*(\d+)", str(value))
    return int(m.group(1)) if m else np.nan


# Mapping: Japanese question headers -> English short names
COL_MAPPING = {
    "この課題を行うのは楽しかった。": "Fun",
    "この課題は興味深かった。": "Interesting",
    "またこの課題をやってみたいと思う。": "WantToDoAgain",
    "自分はこの課題をうまくこなせたと思う。": "Skill",
    "自分のパフォーマンスには満足している。": "Satisfaction",
    "他の人と比べて自分はよくできたと思う。": "RelativePerformance",
    "この課題には多くの努力を注いだ。": "Effort",
    "この課題は要求度が高かった。": "Demand",
    "この課題をしている間、緊張を感じた。": "Tension",
    "この課題中、不安を感じた。": "Anxiety",
    "課題後に達成感を感じた。": "Achievement",
}

# Scales definition (you can edit)
SCALES = {
    "Motivation": ["Fun", "WantToDoAgain", "Interesting"],
    "SelfEfficacy": ["Skill", "Satisfaction", "RelativePerformance", "Effort", "Achievement"],
    "PsychologicalBurden": ["Demand", "Tension", "Anxiety"],
}


def autodetect_session_column(columns):
    cands = [c for c in columns if "セッション" in c]
    if not cands:
        raise KeyError("セッション列が見つかりませんでした（ヘッダに 'セッション' を含む列が必要です）。")
    # Prefer the longest name to avoid partial matches
    return sorted(cands, key=len, reverse=True)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to Google Forms CSV")
    parser.add_argument("--outdir", required=True, help="Directory to save outputs")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # 1) Load
    df = pd.read_csv(args.input)

    # 2) Numeric conversion for Likert items
    df_num = df.copy()
    # Detect candidate Likert columns as ones present in the mapping OR typical wording patterns
    candidates = set(COL_MAPPING.keys())
    # Also include other columns that look like Likert (contain common Japanese phrases)
    patterns = ["当てはま", "満足", "努力", "要求度", "緊張", "不安", "達成感", "興味", "楽しかった"]
    auto_cols = [c for c in df_num.columns if any(p in c for p in patterns)]
    for col in set(list(candidates) + auto_cols):
        if col in df_num.columns:
            df_num[col] = df_num[col].apply(extract_numeric)

    # 3) Rename selected columns to English short names
    df_num = df_num.rename(columns=COL_MAPPING)

    # 4) Add session column (numeric)
    session_col = autodetect_session_column(df.columns.tolist())
    df_num["Session"] = pd.to_numeric(df[session_col], errors="coerce")

    # 5) Build scale columns
    for scale, cols in SCALES.items():
        exist = [c for c in cols if c in df_num.columns]
        if not exist:
            continue
        df_num[scale] = df_num[exist].mean(axis=1)

    # Save cleaned
    cleaned_path = os.path.join(args.outdir, "cleaned.csv")
    df_num.to_csv(cleaned_path, index=False, encoding="utf-8-sig")

    # 6) Aggregates
    # Per-question (only numeric)
    question_cols = [c for c in COL_MAPPING.values() if c in df_num.columns]
    session_means_q = df_num.groupby("Session")[question_cols].mean().sort_index()
    session_means_q_path = os.path.join(args.outdir, "session_means_by_question.csv")
    session_means_q.to_csv(session_means_q_path, encoding="utf-8-sig")

    # Per-scale
    scale_cols = [s for s in SCALES.keys() if s in df_num.columns]
    session_means_s = df_num.groupby("Session")[scale_cols].mean().sort_index()
    session_means_s_path = os.path.join(args.outdir, "session_means_by_scale.csv")
    session_means_s.to_csv(session_means_s_path, encoding="utf-8-sig")

    # 7) Plots (no explicit colors; separate figures; single axes per plot)
    # Questions plot
    if len(session_means_q.columns) > 0 and len(session_means_q) > 0:
        plt.figure(figsize=(12, 6))
        for col in session_means_q.columns:
            plt.plot(session_means_q.index, session_means_q[col], marker="o", label=col)
        plt.title("Session-wise Average Scores by Question")
        plt.xlabel("Session")
        plt.ylabel("Average Score (1-7)")
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        qplot_path = os.path.join(args.outdir, "plot_session_questions.png")
        plt.savefig(qplot_path, dpi=150)
        plt.close()

    # Scales plot
    if len(session_means_s.columns) > 0 and len(session_means_s) > 0:
        plt.figure(figsize=(10, 6))
        for col in session_means_s.columns:
            plt.plot(session_means_s.index, session_means_s[col], marker="o", label=col)
        plt.title("Session-wise Average Scores by Scale")
        plt.xlabel("Session")
        plt.ylabel("Average Score (1-7)")
        plt.legend()
        plt.tight_layout()
        splot_path = os.path.join(args.outdir, "plot_session_scales.png")
        plt.savefig(splot_path, dpi=150)
        plt.close()

    # 8) Optional: paired t-tests for scales (first vs last session)
    ttest_path = os.path.join(args.outdir, "ttest_scales_first_vs_last.txt")
    with open(ttest_path, "w", encoding="utf-8") as f:
        sessions_sorted = sorted(df_num["Session"].dropna().unique())
        if len(sessions_sorted) >= 2:
            first_sess, last_sess = sessions_sorted[0], sessions_sorted[-1]
            f.write(f"Paired t-tests (first session={first_sess}, last session={last_sess})\n")
            for scale in scale_cols:
                # Pair by ID if available
                id_col = None
                for name in ["ID", "IDを入力してください"]:
                    if name in df_num.columns:
                        id_col = name
                        break
                if id_col is not None:
                    g1 = df_num.loc[df_num["Session"] == first_sess].groupby(id_col)[scale].mean()
                    gL = df_num.loc[df_num["Session"] == last_sess].groupby(id_col)[scale].mean()
                    common = g1.index.intersection(gL.index)
                    if len(common) >= 2:
                        x = g1.loc[common]
                        y = gL.loc[common]
                        t, p = stats.ttest_rel(x, y, nan_policy="omit")
                        f.write(f"{scale}: n={len(common)} t={t:.3f} p={p:.4f}\n")
                    else:
                        f.write(f"{scale}: not enough paired data (n<2)\n")
                else:
                    s1 = df_num.loc[df_num["Session"] == first_sess, scale].dropna()
                    sL = df_num.loc[df_num["Session"] == last_sess, scale].dropna()
                    if len(s1) >= 2 and len(sL) >= 2:
                        t, p = stats.ttest_ind(s1, sL, equal_var=False, nan_policy="omit")
                        f.write(f"{scale}: unpaired Welch t-test t={t:.3f} p={p:.4f}\n")
                    else:
                        f.write(f"{scale}: not enough data for unpaired test\n")
        else:
            f.write("Not enough distinct sessions to run t-tests.\n")

    print("DONE")
    print("OUTPUTS:")
    print(cleaned_path)
    print(session_means_q_path)
    print(session_means_s_path)
    if 'qplot_path' in locals():
        print(qplot_path)
    if 'splot_path' in locals():
        print(splot_path)
    print(ttest_path)


if __name__ == "__main__":
    main()
