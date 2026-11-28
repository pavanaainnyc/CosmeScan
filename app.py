import cv2, json, os, sqlite3, datetime as dt, numpy as np
from flask import Flask, request, jsonify, send_from_directory
from ingredient_text import extract_ingredient_section
from predictor import parse_ingredients, analyze, MODE
app = Flask(__name__, static_folder="static"); app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scans.db")
def db():
    c = sqlite3.connect(DB); c.row_factory = sqlite3.Row
    c.execute("""CREATE TABLE IF NOT EXISTS products(id INTEGER PRIMARY KEY, name TEXT, brand TEXT, created TEXT,
                 on_shelf INT DEFAULT 0, opened TEXT, pao INT, analysis TEXT)"""); return c

import ocr_infer

def ocr(data):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None: raise ValueError("Unreadable image")
    m = max(img.shape[:2])
    if m > 2400: img = cv2.resize(img, None, fx=2400 / m, fy=2400 / m, interpolation=cv2.INTER_AREA)
    elif m < 900: img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return extract_ingredient_section(ocr_infer.read_lines(img))

def row(r):
    d = dict(r); d["analysis"] = a = json.loads(d["analysis"]); d["score"] = a["score"]; d["grade"] = a["grade"]
    d["days_left"] = None
    if d["on_shelf"] and d["opened"] and d["pao"]:
        exp = dt.date.fromisoformat(d["opened"]) + dt.timedelta(days=30 * d["pao"])
        d["days_left"] = (exp - dt.date.today()).days
    return d

def save(text, name, brand):
    names = parse_ingredients(text)
    if not names: return None
    res = analyze(names) | {"ocr_text": text, "names": names}
    c = db(); cur = c.execute("INSERT INTO products(name,brand,created,analysis) VALUES(?,?,?,?)",
        (name or "Scan " + dt.datetime.now().strftime("%d %b %H:%M"), brand or "", dt.date.today().isoformat(), json.dumps(res)))
    c.commit(); return row(c.execute("SELECT * FROM products WHERE id=?", (cur.lastrowid,)).fetchone())

@app.get("/")
def index(): return send_from_directory("static", "index.html")
@app.get("/api/health")
def health(): return jsonify(status="ok", model=MODE, ocr_trained=ocr_infer.available(), ocr_engine=ocr_infer.selected_engine())

@app.post("/api/scan")
def scan():
    f = request.files.get("image")
    if not f: return jsonify(error="Send an image in field 'image'"), 400
    try: text = ocr(f.read())
    except (ValueError, RuntimeError) as e:
        return jsonify(error=str(e)), 503 if isinstance(e, RuntimeError) else 400
    p = save(text, request.form.get("name"), request.form.get("brand"))
    if not p:
        return jsonify(
            error="Unable to identify the ingredient list",
            code="no_ingredients",
            message="We detected text on the product label, but it did not appear to contain recognizable cosmetic ingredients. Please upload a clear image of the ingredient section.",
        ), 422
    return jsonify(p)

@app.post("/api/analyze")
def analyze_text():
    j = request.get_json(silent=True) or {}
    p = save(j.get("text", ""), j.get("name"), j.get("brand"))
    return jsonify(p) if p else (jsonify(
        error="Unable to identify the ingredient list",
        code="no_ingredients",
        message="No recognizable cosmetic ingredients were found. Check the names and try again.",
    ), 422)

@app.get("/api/products")
def products():
    shelf = request.args.get("shelf") == "1"
    q = "SELECT * FROM products" + (" WHERE on_shelf=1" if shelf else "") + " ORDER BY id DESC"
    return jsonify([row(r) for r in db().execute(q)])

@app.patch("/api/products/<int:pid>")
def update(pid):
    j = request.get_json(silent=True) or {}; c = db()
    for k in ("name", "brand", "on_shelf", "opened", "pao"):
        if k in j: c.execute(f"UPDATE products SET {k}=? WHERE id=?", (j[k], pid))
    c.commit(); r = c.execute("SELECT * FROM products WHERE id=?", (pid,)).fetchone()
    return jsonify(row(r)) if r else (jsonify(error="not found"), 404)

@app.delete("/api/products/<int:pid>")
def delete(pid):
    c = db(); c.execute("DELETE FROM products WHERE id=?", (pid,)); c.commit(); return jsonify(ok=True)

@app.get("/api/compare")
def compare():
    c = db(); a, b = [c.execute("SELECT * FROM products WHERE id=?", (request.args.get(k),)).fetchone() for k in ("a", "b")]
    if not a or not b: return jsonify(error="product not found"), 404
    key = lambda r: {
        i["matched"] for i in json.loads(r["analysis"])["ingredients"]
        if i.get("matched") and i.get("risk") != "unknown"
    }
    A, B = key(a), key(b); u = A | B
    pct = round(100 * len(A & B) / len(u)) if u else 0
    label = "Near-identical lists" if pct >= 80 else "Similar formulas" if pct >= 50 else "Different formulas"
    return jsonify(a=row(a), b=row(b), match=pct, label=label, shared=sorted(A & B), only_a=sorted(A - B), only_b=sorted(B - A))

if __name__ == "__main__": app.run(host="0.0.0.0", port=8000)
