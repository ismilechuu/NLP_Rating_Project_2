# model_detector.py
"""
Runner สำหรับโมเดลที่เทรนเอง (ไม่ใช้ rule-based)
+ คำนวณ rating ด้วย rating_utils.rate_video()

Flow:
    input.txt
      -> preprocessing.py -> transcript_clean.csv
      -> infer.py         -> model_full.csv + model_flagged.csv
      -> rate_video       -> คำนวณ rating
      -> flagged.txt      -> FINAL RATING + flagged segments
"""

import argparse
import os
import subprocess
from pathlib import Path
import pandas as pd

from detoxify_detector import seconds_to_hms, _to_seconds   
import rating_utils   # ← ใช้ rate_video จากไฟล์นี้


def write_flagged_txt_with_rating(flag_csv_path, rating_result, out_txt_path, input_stem):
    df = pd.read_csv(flag_csv_path).fillna("")

    rating, reason, detailed_reason, debug = rating_result

    total_flagged = len(df)  # ← นับจำนวน segment ที่โดน flag

    lines = []
    lines.append("=========== MODEL-ONLY DETECTION ==========")
    lines.append(f"INPUT FILE: {input_stem}")
    lines.append(f"OVERALL RATING: {rating}")
    lines.append(f"REASON: {reason}")
    lines.append(f"TOTAL FLAGGED SEGMENTS: {total_flagged}")  # ← เพิ่มบรรทัดนี้
    lines.append("-------------------------------------------")
    lines.append("=========== FLAGGED SEGMENTS ==============")

    for _, row in df.iterrows():
        tags = []
        if row.get("profanity", 0) == 1:
            tags.append("PROFANITY")
        if row.get("sexual", 0) == 1:
            tags.append("SEXUAL")
        if row.get("violence", 0) == 1:
            tags.append("VIOLENCE")
        if row.get("hate", 0) == 1:
            tags.append("HATE")

        raw_start = row.get("start_time", row.get("start", 0))
        raw_end   = row.get("end_time", row.get("end", 0))

        sec_start = _to_seconds(raw_start)
        sec_end   = _to_seconds(raw_end)

        start = seconds_to_hms(sec_start)
        end   = seconds_to_hms(sec_end)

        text = str(row.get("text", "")).strip()
        lines.append(f"[{start} - {end}] [{', '.join(tags)}] {text}")

    lines.append("================================================")

    os.makedirs(os.path.dirname(out_txt_path), exist_ok=True)
    with open(out_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"✅ Saved flagged txt: {out_txt_path}")



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    args = ap.parse_args()

    # ค่า fix ไว้
    MODEL_DIR = "tox_ft/best_model"
    PRE_CSV = "outputs/transcripts/transcript_clean.csv"

    input_txt = Path(args.input)

    # STEP 1 — run preprocessing
    subprocess.run(
        ["python", "preprocessing.py", "--input", str(input_txt), "--out", PRE_CSV],
        check=True,
    )

    # STEP 2 — run infer.py (โมเดล)
    out_dir = Path("outputs/model_only")
    out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir / f"{input_txt.stem}_model_full.csv"
    flag_csv = out_dir / f"{input_txt.stem}_model_flagged.csv"

    subprocess.run(
        [
            "python",
            "model/infer.py",
            "--model_dir", MODEL_DIR,
            "--csv", PRE_CSV,
            "--out", str(out_csv),
            "--flag_out", str(flag_csv),
        ],
        check=True,
    )

    # STEP 3 — คำนวณ Rating ใช้ rate_video()
    rating_result = rating_utils.rate_video(str(out_csv))

    # STEP 4 — เขียน TXT
    out_txt = out_dir / f"{input_txt.stem}_model_flagged.txt"
    write_flagged_txt_with_rating(str(flag_csv), rating_result, str(out_txt), input_txt.stem)

    
    # STEP 5 — แสดงสรุปแบบกระชับ
    print("======================================")
    print(f"🎬 INPUT FILE     : {input_txt.name}")
    print(f"⭐ FINAL RATING   : {rating_result[0]}")
    print(f"🔢 FLAGGED COUNT  : {len(pd.read_csv(flag_csv))}")
    print(f"📁 MODEL DIR      : {MODEL_DIR}")
    print(f"📄 CLEAN CSV      : {PRE_CSV}")
    print(f"📄 SCORES CSV     : {out_csv}")
    print(f"📄 FLAGGED CSV    : {flag_csv}")
    print(f"📝 RATING OUTPUT  : {out_txt}")
    print("======================================")


if __name__ == "__main__":
    main()
