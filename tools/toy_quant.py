import numpy as np
rng = np.random.default_rng(0)

def q_u8(v, lo, hi):                       # uint8 asymmetric affine 왕복
    sc = (hi - lo) / 255; zp = np.round(-lo / sc)
    return (np.clip(np.round(v / sc) + zp, 0, 255) - zp) * sc

def q_i16(v, amax):                        # int16 dynamic fixed point 왕복
    fl = int(np.floor(np.log2(32767 / amax)))
    return np.clip(np.round(v * 2**fl), -32768, 32767) / 2**fl, fl

def cos(a, b): return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))

x = rng.normal(0, 0.5, 1024)               # 보통 값: 대부분 ±1
x_out = x.copy(); x_out[7] = 600.0         # 한 칸만 600으로 튐 (massive activation)
W = rng.normal(0, 0.03, (1024, 1024))

m = np.arange(1024) != 7                   # 튀는 칸을 뺀 "보통 값" 1023개
for name, v in (("고른 텐서", x), ("튀는 칸 1개", x_out)):
    a = q_u8(v, v.min(), v.max())          # 범위를 본 값 전체로 (넓게)
    b = q_u8(v, -3, 3)                     # 범위를 ±3으로 (좁게, 600은 잘림)
    c, fl = q_i16(v, np.abs(v).max())
    print(f"{name}")
    for t, z in (("uint8 넓게", a), ("uint8 좁게", b), (f"int16 fl={fl}", c)):
        print(f"  {t:12s} 보통 값 cos {cos(z[m], v[m]):.4f} | 튀는 칸 {z[7]:8.2f} (원래 {v[7]:.2f}) | 출력 W@x cos {cos(W@z, W@v):.4f}")
