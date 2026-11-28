"""Synthetic text-line images (rendered with system fonts + augmentation) for training the OCR from scratch."""
import os, random, string, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from kb import KB
from ocr_charset import CHARS, H
EXTRA = ["sodium chloride","cetyl palmitate","polysorbate 20","sorbitan olivate","helianthus annuus seed oil","caprylyl glycol",
 "aqua (water)","glyceryl stearate","isopropyl palmitate","sodium polyacrylate","magnesium stearate","calcium carbonate","mica",
 "ci 77491","ci 77492","ci 77499","silica","kaolin","urea","dextrin","lecithin","sorbitol","cellulose gum","menthol","camphor",
 "rosa canina fruit oil","simmondsia chinensis seed oil","argania spinosa kernel oil","vitis vinifera seed oil","bisabolol",
 "sodium cocoyl isethionate","cocamidopropyl betaine","behentrimonium chloride","polyquaternium-10","hydroxyethylcellulose",
 "sodium gluconate","trisodium ethylenediamine disuccinate","tetrasodium edta","potassium hydroxide","benzoic acid","sorbic acid",
 "may contain","(and)","paraffin","beeswax","cera alba","lanolin","oleic acid","palmitic acid","myristic acid","glycol distearate"]
NAMES = sorted({v for n, al, _, _ in KB for v in [n] + al} | set(EXTRA))
_BAD = ("symbol","dings","emoji","webd","wingd","marlett","icon","awesome","holo","extra","bookshelf","italic","oblique")
def find_fonts():
    dirs = [r"C:\Windows\Fonts","/usr/share/fonts","/usr/local/share/fonts","/System/Library/Fonts","/Library/Fonts",
            os.path.expanduser("~/Library/Fonts"),os.path.expanduser("~/.fonts")]
    out = []
    for d in dirs:
        for root, _, fs in os.walk(d):
            out += [os.path.join(root, f) for f in fs if f.lower().endswith((".ttf",".otf")) and not any(b in f.lower() for b in _BAD)]
    return out
def _usable(p):
    try:
        f = ImageFont.truetype(p, 32); masks = set()
        for ch in "aeBg3,":
            im = Image.new("L", (60, 60), 0); ImageDraw.Draw(im).text((5, 5), ch, font=f, fill=255); masks.add(im.tobytes())
        return len(masks) == 6          # tofu/symbol fonts draw identical boxes for every letter
    except Exception: return False
FONTS = [p for p in find_fonts() if _usable(p)]; _cache = {}
def get_font(size):
    for _ in range(5):
        p = random.choice(FONTS) if FONTS else None
        try:
            key = (p, size)
            if key not in _cache: _cache[key] = ImageFont.truetype(p, size) if p else ImageFont.load_default(size=size)
            return _cache[key]
        except Exception: continue
    return ImageFont.load_default(size=size)
def sample_text(maxc=48):
    if random.random() < .15:
        s = "".join(random.choice(string.ascii_lowercase if random.random() < .8 else string.digits) for _ in range(random.randint(3, 14)))
    else:
        s = random.choice([", ", ", ", ", ", ","," ; "]).join(random.choice(NAMES) for _ in range(random.randint(1, 7)))
        if random.random() < .1: s += random.choice([".", ","])
    r = random.random(); s = s.upper() if r < .3 else s.title() if r < .6 else s
    s = "".join(c for c in s[:maxc] if c in CHARS).strip()
    return s or "aqua"
def render(text):
    font = get_font(random.randint(20, 44)); l, t, r, b = font.getbbox(text); pad = random.randint(2, 8)
    bg, fg = random.randint(170, 255), random.randint(0, 90)
    if random.random() < .1: bg, fg = fg, bg
    im = Image.new("L", (r - l + 2 * pad, b - t + 2 * pad), bg)
    ImageDraw.Draw(im).text((pad - l, pad - t), text, font=font, fill=fg)
    a = np.array(im); h, w = a.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-1.5, 1.5), 1)
    a = cv2.warpAffine(a, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if random.random() < .3: a = cv2.resize(cv2.resize(a, None, fx=random.uniform(.5, .8), fy=random.uniform(.5, .8)), (w, h))
    if random.random() < .6: a = cv2.GaussianBlur(a, (0, 0), random.uniform(.3, 1.3))
    a = a.astype(np.float32)
    if random.random() < .4: a += np.linspace(0, random.uniform(-30, 30), w)[None, :]
    a += np.random.normal(0, random.uniform(0, 8), a.shape)
    a = np.clip(a, 0, 255).astype(np.uint8)
    return cv2.resize(a, (max(8, int(w * H / h)), H), interpolation=cv2.INTER_AREA)
def sample(maxw=640):
    mc = 48
    for _ in range(6):
        text = sample_text(mc); img = render(text)
        if img.shape[1] <= maxw: return text, img
        mc = max(8, mc - 8)
    return text, img[:, :maxw]
