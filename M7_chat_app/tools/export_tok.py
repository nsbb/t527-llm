"""HF tokenizer.json -> 앱용 간단 토크나이저 파일 tok.txt (+ 검증용 HF 기준 ids)
usage (Docker qwen35-env:v1): python3 export_tok.py <hf_model_dir> <out_dir>
tok.txt 형식(문자열은 UTF-8 hex):
  R <regex hex>     문장 쪼개기 정규식 (ByteLevel use_regex면 GPT-2 정규식)
  F <nfc 0/1> <ignore_merges 0/1>
  V <n> / 줄마다 "id hex"     (vocab, byte-level 문자열)
  M <n> / 줄마다 "hexA hexB"  (merge 순위 = 줄 순서)
  A <n> / 줄마다 "id hex"     (added/special 토큰: 텍스트에서 먼저 통째로 매칭)"""
import json, sys
from pathlib import Path
from transformers import AutoTokenizer
src, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
t = json.load(open(Path(src) / "tokenizer.json"))
GPT2 = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
pre = t["pre_tokenizer"]; rx = None
for p in (pre.get("pretokenizers") or [pre]):
    if p["type"] == "Split":
        rx = p["pattern"]["Regex"]
    if p["type"] == "ByteLevel" and p.get("use_regex"):
        rx = GPT2
assert rx, pre
nfc = int((t.get("normalizer") or {}).get("type") == "NFC")
assert t.get("normalizer") in (None,) or nfc, t.get("normalizer")
H = lambda s: s.encode("utf-8").hex()
m = t["model"]
with open(out / "tok.txt", "w") as f:
    f.write(f"R {H(rx)}\nF {nfc} {int(bool(m.get('ignore_merges')))}\nV {len(m['vocab'])}\n")
    for k, v in m["vocab"].items():
        f.write(f"{v} {H(k)}\n")
    f.write(f"M {len(m['merges'])}\n")
    for mg in m["merges"]:
        a, b = mg if isinstance(mg, list) else mg.split(" ", 1)
        f.write(f"{H(a)} {H(b)}\n")
    f.write(f"A {len(t['added_tokens'])}\n")
    for a in t["added_tokens"]:
        f.write(f"{a['id']} {H(a['content'])}\n")
# 검증용: 르엘 220 + 새 시험셋 + 채팅 템플릿 문장
tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
S = [r["utt"] for r in json.load(open("/m5/results/leel/rows.json"))] + [r["utt"] for r in json.load(open("/m6/work/heldout/rows.json"))]
S += [r["exp"] for r in json.load(open("/m5/results/leel/rows.json")) if r.get("exp")]
S += ["<|im_start|>user\n안녕 반가워<|im_end|>\n<|im_start|>assistant\n", "Hello, World!  123 4567 it's  \n\n 🙂 ㅋㅋ 가나다라", "  leading  spaces\tand\ttabs\r\nCRLF"]
json.dump([dict(s=s, ids=tok(s, add_special_tokens=False).input_ids) for s in S], open(out / "tok_ref.json", "w"), ensure_ascii=False)
print(out, "vocab", len(m["vocab"]), "merges", len(m["merges"]), "added", len(t["added_tokens"]), "ref", len(S), "regex", rx[:60])
