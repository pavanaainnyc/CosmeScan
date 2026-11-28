import difflib
import re
from pathlib import Path

from kb import KB, CONCERNS, CODE, CONCERN_TEXT, RISK_NAMES
from model import IngredientNet, encode

LOOKUP = {}
for n, al, risk, codes in KB:
    for v in [n] + al: LOOKUP[v] = (n, risk, [CODE[c] for c in codes])
_net = None
MODEL_PATH = Path(__file__).resolve().with_name("model.pt")
if MODEL_PATH.exists():
    import torch

    _net = IngredientNet()
    _net.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    _net.eval()
MODE = "deep-learning (ResNet1D + BiLSTM)" if _net else "fallback (fuzzy KB match) - run train.py to enable the DL model"

def clean(x):
    x = re.sub(r"\(.*?\)", "", x); x = re.sub(r"[\d.]+\s*%", "", x)
    return re.sub(r"\s+", " ", x).strip(" .:;*-").lower()


def _database_match(name):
    if name in LOOKUP:
        return name
    matches = difflib.get_close_matches(name, list(LOOKUP), 1, 0.84)
    return matches[0] if matches else None


def parse_ingredients(text):
    text = re.sub(r"(?i)\b(?:https?://|www\.)\S+", " ", str(text or ""))
    text = re.sub(r"(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", " ", text)
    text = re.sub(
        r"(?i)\b(?:batch|lot|sku|product\s*code|serial(?:\s*(?:no|number))?|"
        r"ref(?:erence)?)\s*[:#-]?\s*[a-z0-9][a-z0-9/-]*",
        " ",
        text,
    )
    m = re.search(r"(?:ingredients?(?:\s+list)?|inci)\s*[:\-]?", text, re.I)
    if m: text = text[m.end():]
    parts = re.split(r"[,;\u2022\u00b7\n]+", text)
    out = []
    for part in parts:
        name = clean(part)
        if not 2 <= len(name) <= 60 or not re.fullmatch(r"[a-z][a-z0-9\s./'-]*", name):
            continue
        match = _database_match(name)
        if re.search(r"\d{4,}", name) or not match:
            continue
        if match not in out:
            out.append(match)
    return out

def _model(name):
    import torch
    with torch.no_grad():
        r, c = _net(torch.tensor([encode(name)]))
    pr = torch.softmax(r, 1)[0]; pc = torch.sigmoid(c)[0]
    risk = int(pr.argmax()); return risk, float(pr.max()), [CONCERNS[i] for i in range(9) if pc[i] > .5]

def _fallback(name):
    match = _database_match(name)
    if not match: return None
    n, risk, cs = LOOKUP[match]
    return risk, difflib.SequenceMatcher(None, name, match).ratio(), cs

def analyze(names):
    items, penalty, found, analyzed_count = [], 0, {}, 0
    for n in names:
        match = _database_match(n)
        if not match:
            items.append({"input": n, "matched": None, "risk": "unknown", "confidence": 0.0, "concerns": []})
            continue
        if _net:
            risk, conf, cs = _model(n)
        else:
            risk, conf, cs = _fallback(n)
        items.append({"input": n, "matched": LOOKUP[match][0],
                      "risk": RISK_NAMES[risk], "confidence": round(conf, 2),
                      "concerns": [{"id": c, "text": CONCERN_TEXT[c]} for c in cs]})
        penalty += {0: 0, 1: 2, 2: 8, 3: 18}[risk]
        analyzed_count += 1
        for c in cs: found.setdefault(c, []).append(n)
    score = max(0, 100 - penalty) if analyzed_count else None
    grade = ("Good" if score >= 80 else "Fair" if score >= 60 else "Poor" if score >= 40 else "Avoid") if score is not None else "Unrated"
    return {"mode": MODE, "score": score, "grade": grade, "unknown_count": len(names) - analyzed_count, "ingredients": items,
            "concern_summary": [{"id": c, "text": CONCERN_TEXT[c], "caused_by": v} for c, v in found.items()],
            "concern_categories": [{"id": c, "text": CONCERN_TEXT[c]} for c in CONCERNS]}
