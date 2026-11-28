"""CRNN text-line recognizer trained from scratch: CNN + ResNet blocks -> BiLSTM -> CTC."""
import torch.nn as nn, torch.nn.functional as F
from ocr_charset import CHARS
class Res2d(nn.Module):
    def __init__(s, ch):
        super().__init__()
        s.a = nn.Conv2d(ch, ch, 3, padding=1, bias=False); s.ba = nn.BatchNorm2d(ch)
        s.b = nn.Conv2d(ch, ch, 3, padding=1, bias=False); s.bb = nn.BatchNorm2d(ch)
    def forward(s, x):
        y = F.relu(s.ba(s.a(x))); y = s.bb(s.b(y)); return F.relu(x + y)
def cv(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
class CRNN(nn.Module):
    def __init__(s):
        super().__init__()
        s.cnn = nn.Sequential(cv(1, 32), nn.MaxPool2d(2, 2), Res2d(32),      # 16 x W/2
                              cv(32, 64), nn.MaxPool2d(2, 2), Res2d(64),     # 8 x W/4
                              cv(64, 128), nn.MaxPool2d((2, 1)), Res2d(128), # 4 x W/4
                              cv(128, 128), nn.MaxPool2d((2, 1)))            # 2 x W/4
        s.rnn = nn.LSTM(256, 128, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        s.fc = nn.Linear(256, len(CHARS) + 1)
    def forward(s, x):                      # x: (B,1,32,W) -> (B, W/4, classes)
        f = s.cnn(x); b, c, h, w = f.shape
        o, _ = s.rnn(f.permute(0, 3, 1, 2).reshape(b, w, c * h))
        return s.fc(o)
