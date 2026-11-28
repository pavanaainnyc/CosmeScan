"""Trains the OCR (CRNN + CTC) from scratch on synthetic label-line images. Writes ocr.pt."""
import random, numpy as np, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from ocr_model import CRNN
from ocr_charset import C2I
from ocr_data import sample
from ocr_infer import decode_ids, edit_distance
EPOCHS, PER_EPOCH, BATCH = 15, 8000, 48     # lower EPOCHS / PER_EPOCH for a faster (less accurate) run
class Syn(Dataset):
    def __init__(s, n, seed): s.n, s.seed = n, seed
    def __len__(s): return s.n
    def __getitem__(s, i):
        random.seed(s.seed + i); np.random.seed((s.seed + i) % 2**32); t, im = sample(); return im, t
def collate(b):
    ws = [im.shape[1] // 4 * 4 for im, _ in b]; W = max(ws); x = torch.zeros(len(b), 1, 32, W)
    for k, (im, _) in enumerate(b): x[k, 0, :, :ws[k]] = torch.tensor((im[:, :ws[k]].astype(np.float32) / 255 - .5) / .5)
    tg = [[C2I[c] for c in t] for _, t in b]
    return x, torch.tensor(sum(tg, [])), torch.tensor([len(t) for t in tg]), torch.tensor([w // 4 for w in ws]), [t for _, t in b]
dev = "cuda" if torch.cuda.is_available() else "cpu"
net = CRNN().to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS); ctc = nn.CTCLoss(zero_infinity=True)
val = DataLoader(Syn(600, 10**9), BATCH, collate_fn=collate)
def cer():
    net.eval(); err = tot = 0
    with torch.no_grad():
        for x, _, _, il, txt in val:
            ids = net(x.to(dev)).argmax(-1).cpu().tolist()
            for k, t in enumerate(txt): err += edit_distance(decode_ids(ids[k][:il[k]]), t); tot += len(t)
    return err / tot
best = 9
for ep in range(EPOCHS):
    net.train(); tot = 0
    for x, y, tl, il, _ in DataLoader(Syn(PER_EPOCH, ep * 10**6), BATCH, collate_fn=collate):
        lp = net(x.to(dev)).log_softmax(-1).transpose(0, 1)
        loss = ctc(lp, y, il, tl); opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); tot += loss.item()
    sched.step(); c = cer(); print(f"epoch {ep+1:02d} ctc-loss {tot/(PER_EPOCH/BATCH):.3f} val char-error-rate {c:.3f}")
    if c < best: best = c; torch.save(net.state_dict(), "ocr.pt")
print(f"best validation character error rate: {best:.3f}  (saved ocr.pt)")
