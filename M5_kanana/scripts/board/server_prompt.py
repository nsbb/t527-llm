"""르엘 서버(단지서버 LLM) 시스템 프롬프트 — 날짜만 변수로.

- server_prompt_date.txt : 날짜 줄 템플릿 ({today} {tomorrow} {day_after} {last_month} {last_year_month})
- server_prompt_rules.txt: 날짜 뒤의 고정 규칙 (서버 원문 그대로)

render(date)                : 서버 원문 순서 (날짜 줄이 맨 앞)
render(date, date_last=True): 보드용 순서 (고정 규칙을 앞에, 날짜 줄을 맨 뒤에)
  → 앞부분이 매일 같으므로 그 KV를 한 번 미리 계산해 두고(prefix cache) 재사용할 수 있다.
    날짜가 맨 앞이면 하루마다 전체(약 5.6k~6.8k 토큰)를 다시 계산해야 한다.

usage: python3 server_prompt.py [YYYY-MM-DD] [--date-last]
"""
import datetime as dt
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATE_T = (HERE / "server_prompt_date.txt").read_text().strip()
RULES = (HERE / "server_prompt_rules.txt").read_text().strip()


def _ymd(d):
    return f"{d.year}년 {d.month}월 {d.day}일"


def _ym(y, m):
    return f"{y}년 {m}월"


def date_vars(today=None):
    d = today or dt.date.today()          # 보드/서버의 현지 날짜
    lm_y, lm_m = (d.year - 1, 12) if d.month == 1 else (d.year, d.month - 1)
    return dict(today=_ymd(d), tomorrow=_ymd(d + dt.timedelta(days=1)), day_after=_ymd(d + dt.timedelta(days=2)),
                last_month=_ym(lm_y, lm_m), last_year_month=_ym(d.year - 1, d.month))


def date_line(today=None):
    return DATE_T.format(**date_vars(today))


def render(today=None, date_last=False):
    return (RULES + "\n\n" + date_line(today)) if date_last else (date_line(today) + "\n\n" + RULES)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    d = dt.date.fromisoformat(a[0]) if a else None
    print(render(d, date_last="--date-last" in sys.argv))
