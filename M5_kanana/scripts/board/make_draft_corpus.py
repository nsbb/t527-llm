"""추측 검증용 초안 corpus: SFT 교사 응답(NLU 학습 발화 기반, 르엘 근접 중복 제거됨)을 Kanana 토큰으로 → draft.bin (int32 n + ids)
usage (Docker qwen35-env): python3 make_draft_corpus.py /m6/work/sft/train.json /m5/work/board/draft.bin"""
import json, sys
import numpy as np
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/m5/work/models/kanana-2-o-1.3b", trust_remote_code=True)
ans = sorted({r["answer"] for r in json.load(open(sys.argv[1]))})
ids = []
for a in ans:
    ids += tok(a, add_special_tokens=False).input_ids + [128010]
np.concatenate([[len(ids)], ids]).astype(np.int32).tofile(sys.argv[2])
print("answers", len(ans), "tokens", len(ids))
