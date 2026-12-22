"""Label Spotify transcript turns of a two-host episode as Einat / Yuval / unsure from text cues.

Text-only heuristic (no audio): first-person gendered verbs ("אני חושבת" vs "אני חושב") and
calling the other host by name. A turn gets a label only when its cues all point one way.
Usage: python scripts/label_speakers.py <show_dir> <episode_id>... > labels.jsonl
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from podcast_skill.chunking import parse_turns  # noqa: E402

# (feminine, masculine) first-person present forms that differ by gender
VERBS = [
    ("חושבת", "חושב"), ("יודעת", "יודע"), ("מרגישה", "מרגיש"), ("אומרת", "אומר"),
    ("מדברת", "מדבר"), ("זוכרת", "זוכר"), ("מבינה", "מבין"), ("אוהבת", "אוהב"),
    ("מסכימה", "מסכים"), ("צריכה", "צריך"), ("יכולה", "יכול"), ("בטוחה", "בטוח"),
    ("מתכוונת", "מתכוון"), ("מכירה", "מכיר"), ("ממליצה", "ממליץ"), ("הולכת", "הולך"),
    ("אשמה", "אשם"), ("מצטערת", "מצטער"), ("רגילה", "רגיל"), ("מאמינה", "מאמין"),
    ("שומעת", "שומע"), ("רואה", None), ("מנסה", None), ("לא בטוחה", "לא בטוח"),
    ("עייפה", "עייף"), ("כועסת", "כועס"), ("מפחדת", "מפחד"), ("נזכרת", "נזכר"),
    ("מודה", None), ("שמחה", "שמח"), ("מקשיבה", "מקשיב"), ("מסתכלת", "מסתכל"),
    ("אמא", "אבא"), ("עונה", None), ("מבקשת", "מבקש"), ("חוזרת", "חוזר"),
]
FEM = {f for f, m in VERBS if f}
MASC = {m for f, m in VERBS if m}
FILLER = r"(?:לא |גם |עוד |ממש |באמת |פשוט |כן |תמיד |כבר |דווקא |נורא |מאוד |קצת |רק )*"
FIRST_PERSON = re.compile(r"(?:^|[\s,.!?\"'])(?:אני|אנוכי|כאני)\s+" + FILLER + r"([א-ת]+)")
QUOTE_INTRO = re.compile(r"(?:^|\s)(?:אומר|אומרת|אומרים|אמר|אמרה|אמרו|שואל|שואלת|שאל|שאלה|כאילו|נגיד)\s*[:,]?\s*$")
CALLS_YUVAL = re.compile(r"(?:^|[\s,.!?])יובל(?:[,.!?]|\s*$)")
CALLS_EINAT = re.compile(r"(?:^|[\s,.!?])עינת(?:[,.!?]|\s*$)")


def cues(text: str) -> tuple[int, int, list[str]]:
    e = y = 0
    why = []
    for m in FIRST_PERSON.finditer(text):
        before = text[max(0, m.start() - 25):m.start()]
        if QUOTE_INTRO.search(before):  # quoted speech ("הוא אומר אני צריך...") is not the host
            continue
        w = m.group(1)
        if w in FEM:
            e += 1; why.append(f"אני..{w}")
        elif w in MASC:
            y += 1; why.append(f"אני..{w}")
    if CALLS_YUVAL.search(text):
        e += 1; why.append("פונה ליובל")
    if CALLS_EINAT.search(text):
        y += 1; why.append("פונה לעינת")
    return e, y, why


def label(text: str) -> tuple[str, list[str]]:
    e, y, why = cues(text)
    if e and not y:
        return "einat", why
    if y and not e:
        return "yuval", why
    return ("conflict" if e and y else "unsure"), why


def main() -> None:
    show = Path(sys.argv[1])
    for ep in sys.argv[2:]:
        text = (show / "transcripts" / f"{int(ep):03d}.txt").read_text(encoding="utf-8")
        for t, lines in parse_turns(text):
            body = " ".join(lines)
            lab, why = label(body)
            print(json.dumps({"ep": int(ep), "t": t, "label": lab, "why": why, "text": body}, ensure_ascii=False))


if __name__ == "__main__":
    main()
