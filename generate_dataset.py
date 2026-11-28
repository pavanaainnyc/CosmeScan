"""Generates dataset.csv: OCR-noisy ingredient strings -> risk level + 9 health-concern labels."""
import random, pandas as pd
from kb import KB, CONCERNS, CODE, RISK_NAMES
random.seed(42)
CONF = {"o":"0","0":"o","l":"1","1":"l","i":"l","l":"i","m":"rn","e":"c","c":"e","s":"5","5":"s","a":"o","u":"v","b":"6"}
def noise(s):
    s = list(s)
    for _ in range(random.choice([1,1,2,3])):
        if not s: break
        i = random.randrange(len(s)); op = random.random()
        if op < .5 and s[i].lower() in CONF: s[i] = CONF[s[i].lower()]
        elif op < .7: del s[i]
        elif op < .85: s.insert(i, s[i])
        else: s[i] = random.choice("abcdefghijklmnopqrstuvwxyz")
    return "".join(s)
def style(s):
    r = random.random()
    return s.upper() if r < .3 else s.title() if r < .6 else s
rows, PER = [], 170
for name, aliases, risk, codes in KB:
    labels = {c: 0 for c in CONCERNS}
    for ch in codes: labels[CODE[ch]] = 1
    variants = [name] + aliases
    for _ in range(PER):
        t = style(random.choice(variants))
        if random.random() < .55: t = noise(t)
        if random.random() < .1: t += random.choice([".",",",";"," "])
        if random.random() < .08: t = f"{t} ({random.choice([0.1,0.5,1,2,5])}%)"
        rows.append({"ingredient_text": t, "canonical_name": name, "risk_level": risk,
                     "risk_name": RISK_NAMES[risk], **labels})
df = pd.DataFrame(rows).sample(frac=1, random_state=1).reset_index(drop=True)
df.insert(0, "id", range(1, len(df)+1))
df.to_csv("dataset.csv", index=False)
print(len(df), "rows;", df.canonical_name.nunique(), "ingredients")
