import string, torch, torch.nn as nn, torch.nn.functional as F
ALPHABET = string.ascii_lowercase + string.digits + " -/().,%+'"
PAD, UNK, MAXLEN = 0, 1, 48
C2I = {c: i + 2 for i, c in enumerate(ALPHABET)}
def encode(text, maxlen=MAXLEN):
    ids = [C2I.get(c, UNK) for c in text.lower()[:maxlen]]
    return ids + [PAD] * (maxlen - len(ids))

class ResBlock(nn.Module):               # ResNet-style 1D residual block
    def __init__(s, ch, k=3):
        super().__init__()
        s.c1 = nn.Conv1d(ch, ch, k, padding=k // 2); s.b1 = nn.BatchNorm1d(ch)
        s.c2 = nn.Conv1d(ch, ch, k, padding=k // 2); s.b2 = nn.BatchNorm1d(ch)
    def forward(s, x):
        y = F.relu(s.b1(s.c1(x))); y = s.b2(s.c2(y))
        return F.relu(x + y)

class IngredientNet(nn.Module):
    """char-Embedding -> CNN stem -> 3 ResBlocks -> BiLSTM -> attention -> (risk, concerns)"""
    def __init__(s, n_concerns=9, n_risk=4, emb=64, ch=128, hid=96):
        super().__init__()
        s.emb = nn.Embedding(len(ALPHABET) + 2, emb, padding_idx=PAD)
        s.stem = nn.Sequential(nn.Conv1d(emb, ch, 3, padding=1), nn.BatchNorm1d(ch), nn.ReLU())
        s.res = nn.Sequential(ResBlock(ch), ResBlock(ch), ResBlock(ch))
        s.lstm = nn.LSTM(ch, hid, batch_first=True, bidirectional=True)
        s.att = nn.Linear(2 * hid, 1); s.drop = nn.Dropout(0.3)
        s.risk = nn.Linear(2 * hid, n_risk); s.concern = nn.Linear(2 * hid, n_concerns)
    def forward(s, ids):
        mask = ids != PAD
        x = s.emb(ids).transpose(1, 2)
        x = s.res(s.stem(x)).transpose(1, 2)
        h, _ = s.lstm(x)
        w = s.att(h).squeeze(-1).masked_fill(~mask, -1e9)
        w = torch.softmax(w, 1).unsqueeze(-1)
        ctx = s.drop((h * w).sum(1))
        return s.risk(ctx), s.concern(ctx)
