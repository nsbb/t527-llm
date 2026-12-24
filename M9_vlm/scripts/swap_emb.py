"""vq.bin 의 이미지 임베딩을 보드 이미지 인코더 출력으로 교체 (질문 3개씩 사진 순서). usage: python swap_emb.py IN_vq.bin EMB_PATTERN OUT_vq.bin
EMB_PATTERN 예: work/vis_test/home%d_o16.f32"""
import sys, struct, numpy as np
src = open(sys.argv[1], 'rb').read(); pat = sys.argv[2]
nq = struct.unpack_from('i', src, 0)[0]; off = 4; out = [struct.pack('i', nq)]
for qi in range(nq):
    n, ni, d = struct.unpack_from('3i', src, off); hl = 12 + 16 * n; hdr = src[off:off + hl]; off += hl
    e = np.fromfile(pat % (qi // 3 + 1), np.float32); assert e.size == ni * d, (e.size, ni, d)
    out.append(hdr + e.tobytes()); off += 4 * ni * d
assert off == len(src); open(sys.argv[3], 'wb').write(b''.join(out)); print('ok', nq)
