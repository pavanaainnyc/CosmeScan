import string
CHARS = string.ascii_letters + string.digits + " ,.-/()%:;'&+"
C2I = {c: i + 1 for i, c in enumerate(CHARS)}   # 0 = CTC blank
I2C = {i + 1: c for i, c in enumerate(CHARS)}
H = 32
