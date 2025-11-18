import re
import argparse
from datetime import datetime, timedelta
import os

import pandas as pd

# =========================
# 1) Profanity / URL / LEET helpers
# =========================

# Leet speak mapping: convert leet to normal letters (COMPLETE)
LEET_MAP = str.maketrans({
    "@": "a",
    "4": "a",
    "$": "s",
    "5": "s",
    "!": "i",
    "1": "i",
    "|": "i",
    "3": "e",
    "0": "o",
    "7": "t",
    "#": "h",
})

PROFANITY_PATTERNS = [
    # fuck - all variants
    (r"f[\W_]*u[\W_]*c[\W_]*k+", "fuck"),
    (r"f+[\W_]*\*+[\W_]*k+", "fuck"),
    (r"f\*+c[\W_]*k", "fuck"),  # f*ck, f**ck, f***ck variants
    (r"fv[\W_]*c[\W_]*k", "fuck"),
    (r"fuck[\W_]+(ing|i[\W_]*n[\W_]*g)", "fucking"),  # fuck-ing, fuck-i-n-g
    (r"f[\W_]*u[\W_]*c[\W_]*k[\W_]*(ing|i[\W_]*n[\W_]*g)", "fucking"),  # f-u-c-k-ing
    (r"f\*+c[\W_]*k[\W_]*(ing)?", "fucking"),  # f*cking, f**cking
    
    # shit
    (r"s[\W_]*h[\W_]*i[\W_]*t+", "shit"),
    # bitch
    (r"b[\W_]*i[\W_]*t[\W_]*c[\W_]*h+", "bitch"),
    # ass / asshole - with word boundary to prevent "was such" matching
    (r"\bas[\W_]*s(?:[\W_]*h[\W_]*o[\W_]*l[\W_]*e)?\b", "ass"),
    # damn
    (r"d[\W_]*a[\W_]*m[\W_]*n+", "damn"),
    # porn
    (r"p[\W_]*o[\W_]*r[\W_]*n+", "porn"),
]

URL_RE = re.compile(r"http\S+|www\.\S+")


# =========================
# 2) ฟังก์ชัน clean ข้อความ
# =========================

def clean_text(s: str) -> str:
    if pd.isna(s):
        return s

    s = str(s)

    # 1) normalize smart quotes → ปกติ
    s = s.replace(""", '"').replace(""", '"')
    s = s.replace("'", "'").replace("'", "'")

    # 2) strip space
    s = s.strip()

    # 3) ตัด quote ซ้อน "" "" '' ''
    while (
        len(s) >= 2
        and ((s[0] == s[-1] == '"') or (s[0] == s[-1] == "'"))
    ):
        s = s[1:-1].strip()

    # 4) lowercase
    s = s.lower()

    # 5) remove URL
    s = URL_RE.sub(" ", s)

    # 6) leet transform (only letters) - ENABLED & COMPLETE
    s = s.translate(LEET_MAP)

    # 7) remove emoji / unicode
    s = re.sub(r"[\U00010000-\U0010ffff]", " ", s)

    # 8) ตัด possessive 's เช่น night's → night
    s = re.sub(r"\b(\w+)'s\b", r"\1", s)

    # 9) decensor profanity - WITH CASE INSENSITIVE FLAG (BEFORE removing censor markers)
    for pat, repl in PROFANITY_PATTERNS:
        s = re.sub(pat, repl, s, flags=re.IGNORECASE)

    # 10) remove censor patterns f***, b.i.t.c.h (AFTER profanity patterns)
    s = re.sub(r"(?<=\w)[\*\._]+(?=\w)", "", s)

    # 11) remove ellipsis: … or ... 
    s = re.sub(r"[.…]+", " ", s)

    # 12) replace punctuation with space: ! ? , and dashes (-, –, —)
    # Use space instead of empty string to prevent word concatenation
    s = re.sub(r"[!?,\-–—]", " ", s)

    # 13) normalize space - MUST BE LAST (collapses multiple spaces to one)
    s = re.sub(r"\s+", " ", s).strip()

    return s


# =========================
# 3) ฟังก์ชันช่วยจัดการเวลา (ตอนอ่านจาก TXT)
# =========================

def norm_time_str(t: str) -> str:
    """รับ 'HH:MM:SS' หรือ 'HH:MM:SS.xxx' หรือ 'HH:MM' -> คืน 'HH:MM:SS'"""
    t = t.strip()
    
    # Determine format based on number of colons
    if t.count(":") == 2:  # HH:MM:SS or HH:MM:SS.xxx
        fmt = "%H:%M:%S.%f" if "." in t else "%H:%M:%S"
    else:  # HH:MM
        fmt = "%H:%M"
    
    dt = datetime.strptime(t, fmt)
    return dt.strftime("%H:%M:%S")


def add_seconds_str(t: str, sec: int) -> str:
    """เพิ่มวินาทีให้เวลา (string)"""
    t = t.strip()
    
    # Determine format based on number of colons
    if t.count(":") == 2:  # HH:MM:SS or HH:MM:SS.xxx
        fmt = "%H:%M:%S.%f" if "." in t else "%H:%M:%S"
    else:  # HH:MM
        fmt = "%H:%M"
    
    dt = datetime.strptime(t, fmt)
    dt2 = dt + timedelta(seconds=sec)
    return dt2.strftime("%H:%M:%S")


# =========================
# 4) อ่าน TXT → rows + clean text
# =========================

def parse_txt_to_rows(input_path: str):
    """
    รองรับรูปแบบเวลา:
    - 00:00:00 - 00:00:05 text
    - 00:00 - 00:05 text
    - [00:00:00] text
    - [00:00] text
    - 00:00:00 text
    - 00:00 text
    แล้วคืน list ของ dict {start_time, end_time, text}
    """

    # 00:00:00 - 00:00:05 text (รองรับ '-', '–', '—')
    range_pat_hms = re.compile(
        r"^\s*"
        r"(\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?)"
        r"\s*[-–—]\s*"
        r"(\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?)"
        r"\s+(.+)$"
    )

    # 00:00 - 00:05 text
    range_pat_hm = re.compile(
        r"^\s*"
        r"(\d{2}:\d{2})"
        r"\s*[-–—]\s*"
        r"(\d{2}:\d{2})"
        r"\s+(.+)$"
    )

    # [00:00:00] text
    bracket_pat_hms = re.compile(
        r"^\s*\[(\d{2}:\d{2}:\d{2})\]\s*(.+)$"
    )

    # [00:00] text
    bracket_pat_hm = re.compile(
        r"^\s*\[(\d{2}:\d{2})\]\s*(.+)$"
    )

    # 00:00:00 text
    plain_pat_hms = re.compile(
        r"^\s*(\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?)\s+(.+)$"
    )

    # 00:00 text
    plain_pat_hm = re.compile(
        r"^\s*(\d{2}:\d{2})\s+(.+)$"
    )

    rows = []

    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue

            # Try matching in order: range_pat_hms, range_pat_hm, bracket_pat_hms, bracket_pat_hm, plain_pat_hms, plain_pat_hm
            m_range_hms = range_pat_hms.match(line)
            m_range_hm = range_pat_hm.match(line)
            m_br_hms = bracket_pat_hms.match(line)
            m_br_hm = bracket_pat_hm.match(line)
            m_plain_hms = plain_pat_hms.match(line)
            m_plain_hm = plain_pat_hm.match(line)

            if m_range_hms:
                start_raw, end_raw, text = m_range_hms.groups()
                start = norm_time_str(start_raw)
                end = norm_time_str(end_raw)

                # กันเคส end <= start หรือ 00:00:00
                if end <= start or end == "00:00:00":
                    end = None

                rows.append({
                    "start_time": start,
                    "end_time": end,
                    "text": clean_text(text),
                })

            elif m_range_hm:
                start_raw, end_raw, text = m_range_hm.groups()
                start = norm_time_str(start_raw)
                end = norm_time_str(end_raw)

                # กันเคส end <= start หรือ 00:00:00
                if end <= start or end == "00:00:00":
                    end = None

                rows.append({
                    "start_time": start,
                    "end_time": end,
                    "text": clean_text(text),
                })

            elif m_br_hms:
                start_raw, text = m_br_hms.groups()
                start = norm_time_str(start_raw)

                rows.append({
                    "start_time": start,
                    "end_time": None,
                    "text": clean_text(text),
                })

            elif m_br_hm:
                start_raw, text = m_br_hm.groups()
                start = norm_time_str(start_raw)

                rows.append({
                    "start_time": start,
                    "end_time": None,
                    "text": clean_text(text),
                })

            elif m_plain_hms:
                start_raw, text = m_plain_hms.groups()
                start = norm_time_str(start_raw)

                rows.append({
                    "start_time": start,
                    "end_time": None,
                    "text": clean_text(text),
                })

            elif m_plain_hm:
                start_raw, text = m_plain_hm.groups()
                start = norm_time_str(start_raw)

                rows.append({
                    "start_time": start,
                    "end_time": None,
                    "text": clean_text(text),
                })

            else:
                # format เพี้ยนมาก ข้ามบรรทัดนั้นไป
                continue

    # เติม end_time ที่ว่างด้วย start ของบรรทัดถัดไป หรือ +3 วิ
    for i, row in enumerate(rows):
        if row["end_time"] is None:
            if i < len(rows) - 1:
                row["end_time"] = rows[i + 1]["start_time"]
            else:
                row["end_time"] = add_seconds_str(row["start_time"], 3)

    return rows


# =========================
# 5) main logic: รับได้ทั้ง TXT และ CSV
# =========================

def process_file(input_path: str, output_path: str):
    ext = os.path.splitext(input_path)[1].lower()

    if ext == ".txt":
        # 1) แปลง TXT → rows + clean text
        rows = parse_txt_to_rows(input_path)
        if not rows:
            print("⚠️ ไม่พบบรรทัดที่เป็น transcript ในไฟล์:", input_path)
            df = pd.DataFrame(columns=["start_time", "end_time", "text"])
        else:
            df = pd.DataFrame(rows, columns=["start_time", "end_time", "text"])
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"✅ clean text แล้ว: {output_path}")

    else:
        # assume เป็น CSV: อ่านแล้ว clean เฉพาะ column text
        df = pd.read_csv(input_path)
        if "text" not in df.columns:
            print("⚠️ ไม่พบคอลัมน์ 'text' ใน CSV จะไม่แก้อะไร")
        else:
            df["text"] = df["text"].apply(clean_text)
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"✅ Clean text ใน CSV เสร็จแล้ว: {output_path}")


# =========================
# 6) CLI
# =========================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="รับไฟล์ .txt หรือ .csv แล้วแปลง/clean text ให้พร้อมใช้กับโมเดล"
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=True,
        help="พาธไฟล์ .txt หรือ .csv ต้นฉบับ",
    )
    parser.add_argument(
        "--out",
        "-o",
        type=str,
        required=False,
        default="outputs/transcripts/transcript_clean.csv",
        help="พาธไฟล์ .csv ปลายทาง (default: outputs/transcripts/transcript_clean.csv)",
    )
    args = parser.parse_args()

    process_file(args.input, args.out)