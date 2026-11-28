import importlib.util
import os
from pathlib import Path

import numpy as np
import cv2
from ingredient_text import is_ingredient_heading, is_section_end
from ocr_charset import I2C, H
_net = None
_easy_reader = None
MODEL_PATH = Path(__file__).resolve().with_name("ocr.pt")


def available(): return MODEL_PATH.exists()


def selected_engine():
    engine = os.environ.get("COSMESCAN_OCR_ENGINE", "auto").strip().lower()
    if engine == "auto":
        return "easyocr" if importlib.util.find_spec("easyocr") else "custom"
    if engine not in {"easyocr", "custom"}:
        raise ValueError("COSMESCAN_OCR_ENGINE must be 'auto', 'easyocr', or 'custom'")
    return engine


def _load():
    global _net
    if _net is None:
        if not available(): raise RuntimeError("OCR model not trained yet. Run: python train_ocr.py")
        import torch; from ocr_model import CRNN
        _net = CRNN(); _net.load_state_dict(torch.load(MODEL_PATH, map_location="cpu")); _net.eval()
    return _net


def _easy_reader_instance():
    global _easy_reader
    if _easy_reader is None:
        try:
            import easyocr
        except ImportError as exc:
            raise RuntimeError(
                "EasyOCR is selected but not installed. Install project dependencies with: "
                "pip install -r requirements.txt"
            ) from exc
        _easy_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _easy_reader


def _easyocr_rows(detections):
    rows = []
    for box, text, confidence in detections:
        text = str(text).strip()
        if not text or confidence < 0.15:
            continue
        points = np.asarray(box, dtype=float)
        x0, y0 = points.min(axis=0)
        _, y1 = points.max(axis=0)
        center = (y0 + y1) / 2
        height = max(1.0, y1 - y0)
        row = min(
            rows,
            key=lambda item: abs(item["center"] - center),
            default=None,
        )
        if row is None or abs(row["center"] - center) > max(10, 0.6 * max(row["height"], height)):
            rows.append({
                "center": center,
                "height": height,
                "top": y0,
                "bottom": y1,
                "centers": [center],
                "items": [(x0, text)],
            })
        else:
            row["items"].append((x0, text))
            row["centers"].append(center)
            row["center"] = sum(row["centers"]) / len(row["centers"])
            row["height"] = max(row["height"], height)
            row["top"] = min(row["top"], y0)
            row["bottom"] = max(row["bottom"], y1)
    rows.sort(key=lambda item: item["center"])
    return rows


def _rows_to_lines(rows):
    return [" ".join(text for _, text in sorted(row["items"])) for row in rows]


def _group_easyocr_detections(detections):
    return _rows_to_lines(_easyocr_rows(detections))


def _read_easyocr_lines(img):
    reader = _easy_reader_instance()
    rows = _easyocr_rows(reader.readtext(img, detail=1, paragraph=False))
    lines = _rows_to_lines(rows)
    heading_index = next((i for i, line in enumerate(lines) if is_ingredient_heading(line)), None)
    if heading_index is None:
        return lines

    top = max(0, int(rows[heading_index]["top"] - rows[heading_index]["height"] * 0.5))
    end_index = next(
        (i for i in range(heading_index + 1, len(lines)) if is_section_end(lines[i])),
        None,
    )
    bottom = img.shape[0]
    if end_index is not None:
        bottom = min(bottom, int(rows[end_index]["bottom"]))
    if bottom <= top:
        return lines

    focused = img[top:bottom, :]
    focused_rows = _easyocr_rows(reader.readtext(focused, detail=1, paragraph=False))
    return _rows_to_lines(focused_rows) or lines


def decode_ids(ids):
    out, prev = [], 0
    for i in ids:
        if i != prev and i != 0: out.append(I2C[int(i)])
        prev = i
    return "".join(out)
def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[-1]
def segment_lines(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if np.median(g) < 110: g = 255 - g                      # light-on-dark -> dark-on-light
    ink = cv2.adaptiveThreshold(cv2.GaussianBlur(g, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 12)
    h, w = g.shape; act = (ink > 0).sum(1) > max(3, 0.01 * w)
    runs, s = [], None
    for y, a in enumerate(list(act) + [False]):
        if a and s is None: s = y
        if not a and s is not None: runs.append([s, y]); s = None
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < 3: merged[-1][1] = r[1]
        else: merged.append(r)
    lines = []
    for y0, y1 in merged:
        if y1 - y0 < 10: continue
        p = max(2, int(.2 * (y1 - y0))); lines.append(g[max(0, y0 - p):min(h, y1 + p)])
    return lines
def to_chunks(line, maxw=600):
    l = cv2.resize(line, (max(8, int(line.shape[1] * H / line.shape[0])), H), interpolation=cv2.INTER_AREA)
    chunks, dark = [], (255 - l.astype(np.int32)).sum(0)
    while l.shape[1] > maxw:
        cut = int(maxw * .5) + int(np.argmin(dark[int(maxw * .5):maxw]))
        chunks.append(l[:, :cut]); l, dark = l[:, cut:], dark[cut:]
    return chunks + [l]
def recognize(chunk):
    import torch
    net = _load(); w = chunk.shape[1] // 4 * 4 or 4
    x = torch.tensor((chunk[:, :w].astype(np.float32) / 255 - .5) / .5)[None, None]
    with torch.no_grad(): ids = net(x)[0].argmax(-1).tolist()
    return decode_ids(ids)


def _read_custom_lines(img):
    _load(); parts = []
    for line in segment_lines(img):
        text = " ".join(p.strip() for p in (recognize(c) for c in to_chunks(line)) if p.strip())
        if text:
            parts.append(text)
    return parts


def read_lines(img, engine=None):
    engine = engine or selected_engine()
    if engine == "easyocr":
        return _read_easyocr_lines(img)
    if engine == "custom":
        return _read_custom_lines(img)
    raise ValueError("OCR engine must be 'easyocr' or 'custom'")


def read_text(img):
    return " ".join(_read_custom_lines(img))
