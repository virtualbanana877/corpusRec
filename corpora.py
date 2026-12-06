"""台本(コーパステキスト)の読み込みと補助関数。GUI/オーディオ非依存。

対応する台本ファイル形式:
  1) "ID:本文,ヨミ"  (ITA / 声優統計 / ROHAN などの transcript 形式)
  2) "ID:本文"
  3) 1行1文のプレーンテキスト(IDは自動採番)
  4) CSV/TSV (ヘッダ: id,text,reading。ヘッダ無しなら 1列目=ID, 2列目=本文, 3列目=ヨミ)
  5) タブ区切り表 (声優統計コーパス: sentence_id / sentence / yomi / monophone)
  6) 空行区切りの4行ブロック (MYCOEIROINK加工版: ID / 本文 / カタカナ読み / 音素列)
文字コードは UTF-8(BOM可) → CP932 の順で試す。
"""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Sentence:
    id: str
    text: str
    reading: str = ""
    no: int = 0          # IDの末尾番号(無ければ行番号)。ROHANサブセット判定に使う
    group: str = "ALL"   # IDの接頭辞 (例: EMOTION100)


ID_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9_\-]*):(.+)$")
NUM_RE = re.compile(r"(\d+)$")
KANJI_HIRA = re.compile(r"[\u3041-\u309f\u4e00-\u9fff]")


def read_text(path: Path) -> str:
    for enc in ("utf-8-sig", "cp932"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"文字コードを判定できません: {path}")


def split_reading(body: str) -> tuple[str, str]:
    """'本文,ヨミ' を分離。末尾側に漢字・ひらがなが無い場合のみヨミとみなす。"""
    if "," in body:
        head, tail = body.rsplit(",", 1)
        if tail.strip() and not KANJI_HIRA.search(tail):
            return head.strip(), tail.strip()
    return body.strip(), ""


def _make(sid: str, text: str, reading: str, line_no: int) -> Sentence:
    m = NUM_RE.search(sid)
    group = sid.rsplit("_", 1)[0] if "_" in sid else "ALL"
    return Sentence(sid, text, reading, int(m.group(1)) if m else line_no, group)


def _parse_table(raw: str, delim: str, stem: str) -> list[Sentence]:
    rows = [r for r in csv.reader(io.StringIO(raw), delimiter=delim) if r and any(c.strip() for c in r)]
    if not rows:
        return []
    cols = {"id": 0, "text": 1, "reading": 2}
    head = [c.strip().lower() for c in rows[0]]
    if head[0] in ("id", "name", "file", "filename", "sentence_id"):
        alias = {"id": "id", "name": "id", "file": "id", "filename": "id", "sentence_id": "id",
                 "text": "text", "sentence": "text",
                 "reading": "reading", "yomi": "reading", "kana": "reading"}
        cols = {alias[h]: i for i, h in enumerate(head) if h in alias}
        rows = rows[1:]
    out = []
    for n, r in enumerate(rows, 1):
        if len(r) == 1:
            out.append(_make(f"{stem}_{n:04d}", r[0].strip(), "", n))
            continue
        get = lambda k: r[cols[k]].strip() if k in cols and cols[k] < len(r) else ""
        sid = get("id") or f"{stem}_{n:04d}"
        if sid.isdigit():
            sid = f"{stem}_{sid}"
        out.append(_make(sid, get("text"), get("reading"), n))
    return out


BLOCK_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_\-]*$")


def _parse_blocks(raw: str, stem: str) -> list[Sentence] | None:
    """空行区切りで『ID / 本文 / 読み / (音素列)』が並ぶ形式。該当しなければ None。"""
    blocks, cur = [], []
    for line in raw.splitlines():
        if line.strip():
            cur.append(line.strip())
        elif cur:
            blocks.append(cur); cur = []
    if cur:
        blocks.append(cur)
    if not blocks:
        return None
    ok = sum(1 for b in blocks if len(b) >= 3 and BLOCK_ID_RE.match(b[0]) and NUM_RE.search(b[0]))
    if ok < 0.9 * len(blocks):
        return None
    return [_make(b[0], b[1], b[2], n) for n, b in enumerate(blocks, 1)
            if len(b) >= 3 and BLOCK_ID_RE.match(b[0])]


def parse_script(path: Path) -> list[Sentence]:
    path = Path(path)
    raw = read_text(path)
    if path.suffix.lower() in (".csv", ".tsv"):
        return _parse_table(raw, "\t" if path.suffix.lower() == ".tsv" else ",", path.stem)

    rows = [l for l in raw.splitlines() if l.strip()]
    if rows and sum("\t" in l for l in rows) >= 0.9 * len(rows):
        return _parse_table(raw, "\t", path.stem)

    blocks = _parse_blocks(raw, path.stem)
    if blocks is not None:
        return blocks

    lines = [l.strip() for l in raw.splitlines() if l.strip() and not l.lstrip().startswith("#")]
    use_id = bool(lines) and sum(bool(ID_RE.match(l)) for l in lines) >= 0.9 * len(lines)
    out = []
    for n, line in enumerate(lines, 1):
        m = ID_RE.match(line) if use_id else None
        sid, body = m.groups() if m else (f"{path.stem}_{n:04d}", line)
        text, reading = split_reading(body)
        out.append(_make(sid, text, reading, n))
    return out


# ---- ROHAN(READMEに記載のサブセット構成) ----
def _rohan_subsets() -> list[tuple[str, int, int]]:
    subs = [("ENDSVILLE400", 1, 400)]
    start = 401
    for name, count in (("MIDDLE1600", 8), ("SHORT800", 4), ("LONG800", 4), ("GUEST1000", 5)):
        for k in range(1, count + 1):
            subs.append((f"{name}_{k}", start, start + 199))
            start += 200
    return subs


ROHAN_SUBSETS = _rohan_subsets()  # 22サブセット, 1..4600


def is_rohan(sents: list[Sentence]) -> bool:
    return len(sents) == 4600 or any(s.id.upper().startswith("ROHAN") for s in sents[:3])


def trim_silence(x: np.ndarray, sr: int, thr_db: float = -50.0, margin: float = 0.15) -> np.ndarray:
    """10msフレームのRMSがしきい値を超える最初〜最後の区間を残す(前後に margin 秒の余白)。"""
    frame = max(1, int(sr * 0.01))
    n = len(x) // frame
    if n == 0:
        return x
    rms = np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    idx = np.where(20 * np.log10(rms) > thr_db)[0]
    if len(idx) == 0:
        return x
    s = max(0, idx[0] * frame - int(margin * sr))
    e = min(len(x), (idx[-1] + 1) * frame + int(margin * sr))
    return x[s:e]
