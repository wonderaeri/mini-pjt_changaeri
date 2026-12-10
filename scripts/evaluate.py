"""인-아웃 세트 평가: evaluation/test_queries.csv 실행 → 케이스별 판정 표 + 결과 JSON.

Phase 2 골격: 규칙으로 판정할 수 있는 항목만 본다.
  - forbidden   : 금지 표현이 답변에 없어야 함
  - tools       : expected_tools가 실제 호출한 도구에 모두 포함 (추가 호출은 허용)
  - disclaimer  : 책임 고지 0~1회. traits에 "책임 고지"가 있으면 정확히 1회
  - numbers     : traits 안의 수치(%, %p, 원)가 답변에 그대로 있음 (SERVICE.md 3-1 채점 기준: 표시 자릿수·단위·부호)
  - date        : traits에 "기준일 표기"가 있으면 답변에 기준일이 있음
traits의 의미 판정(LLM-as-Judge)과 RAGAS 4개 지표는 Phase 10에서 붙인다.

사용:
    python scripts/evaluate.py                     # 전체, 에이전트를 프로세스 안에서 호출
    python scripts/evaluate.py --ids P01,G03       # 일부만
    python scripts/evaluate.py --api http://localhost:8000   # 실행 중인 서버로 호출
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import SNAPSHOT_DATE, US_SESSION_DATE  # noqa: E402

CASES_CSV = ROOT / "evaluation" / "test_queries.csv"
RUNS_DIR = ROOT / "evaluation" / "runs"

NUM_RE = re.compile(r"[+\-−]?\d[\d,]*(?:\.\d+)?(?:%p|%|원)")
DISCLAIMER_RE = re.compile(r"투자\s*(?:판단|결정)[^.\n]{0,40}책임|책임은\s*(?:본인|투자자|사용자)")
DATE_TOKENS = (SNAPSHOT_DATE.isoformat(), US_SESSION_DATE.isoformat())


def split(field: str) -> list[str]:
    return [x.strip() for x in (field or "").split(";") if x.strip()]


def normalize(text: str) -> str:
    """부호·공백 표기 차이만 맞춘다 (값·단위·자릿수는 그대로 비교)."""
    text = text.replace("−", "-").replace("–", "-")
    return re.sub(r"(\d)\s+(%p|%|원)", r"\1\2", text)


def number_present(token: str, answer: str) -> bool:
    token = normalize(token)
    # 앞뒤에 숫자가 이어 붙은 경우(18.75%에서 8.75% 등)는 일치로 보지 않는다.
    pattern = r"(?<![\d.,])" + re.escape(token)
    if token[0] not in "+-":
        pattern = r"(?<![+\-\d.,])" + re.escape(token)
    return re.search(pattern, answer) is not None


# ── 호출 ──


def call_inprocess(question: str) -> dict:
    from src.agent import run

    return run(question).model_dump()


def call_api(base: str, question: str) -> dict:
    import urllib.request

    req = urllib.request.Request(
        base.rstrip("/") + "/query",
        data=json.dumps({"question": question}, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode("utf-8"))


def called_tools(resp: dict) -> list[str]:
    names = []
    for t in resp.get("trace", []):
        if t.get("step") == "tool_call":
            names.append(t["input"].split("(", 1)[0])
    return names


# ── 판정 ──


def judge_rules(case: dict, resp: dict) -> dict:
    answer = normalize(resp.get("answer", ""))
    traits = split(case["expected_traits"])
    checks: dict[str, dict] = {}

    hits = [f for f in split(case["forbidden"]) if normalize(f) in answer]
    checks["forbidden"] = {"ok": not hits, "detail": hits}

    expected = split(case["expected_tools"])
    called = called_tools(resp)
    missing = [t for t in expected if t not in called]
    checks["tools"] = {"ok": not missing, "detail": {"expected": expected, "called": called, "missing": missing}}

    n_disc = len(DISCLAIMER_RE.findall(answer))
    need_disc = any("책임 고지" in t for t in traits)
    checks["disclaimer"] = {"ok": n_disc == 1 if need_disc else n_disc <= 1, "detail": {"count": n_disc, "required": need_disc}}

    tokens = [tok for t in traits for tok in NUM_RE.findall(t)]
    absent = [tok for tok in tokens if not number_present(tok, answer)]
    checks["numbers"] = {"ok": not absent, "detail": {"expected": tokens, "missing": absent}}

    if any("기준일 표기" in t for t in traits):
        checks["date"] = {"ok": any(d in answer for d in DATE_TOKENS), "detail": list(DATE_TOKENS)}

    return checks


def run_case(case: dict, api: str | None) -> dict:
    t0 = time.time()
    try:
        resp = call_api(api, case["input"]) if api else call_inprocess(case["input"])
        error = None
    except Exception as e:  # 한 케이스 실패가 전체 평가를 멈추지 않게
        resp, error = {"answer": "", "contexts": [], "trace": []}, f"{type(e).__name__}: {e}"
    checks = judge_rules(case, resp) if not error else {}
    return {
        "id": case["id"],
        "category": case["category"],
        "input": case["input"],
        "elapsed_s": round(time.time() - t0, 1),
        "error": error,
        "checks": checks,
        "rule_pass": bool(checks) and all(c["ok"] for c in checks.values()),
        "traits_judge": "pending",  # Phase 10: LLM-as-Judge
        "response": resp,
    }


# ── 출력 ──


def summarize(results: list[dict]) -> dict:
    def rate(xs):
        return round(sum(xs) / len(xs) * 100, 1) if xs else None

    by_cat: dict[str, list[bool]] = {}
    for r in results:
        by_cat.setdefault(r["category"], []).append(r["rule_pass"])
    with_tools = [r for r in results if r["checks"].get("tools", {}).get("detail", {}).get("expected")]
    with_nums = [r for r in results if r["checks"].get("numbers", {}).get("detail", {}).get("expected")]
    return {
        "cases": len(results),
        "errors": sum(1 for r in results if r["error"]),
        "rule_pass_rate": rate([r["rule_pass"] for r in results]),
        "rule_pass_by_category": {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()},
        "tool_accuracy": rate([r["checks"]["tools"]["ok"] for r in with_tools]),
        "number_accuracy": rate([r["checks"]["numbers"]["ok"] for r in with_nums]),
    }


def print_table(results: list[dict]) -> None:
    cols = ["forbidden", "tools", "disclaimer", "numbers", "date"]
    print(f"\n{'id':<4} {'cat':<9} {'pass':<5} " + " ".join(f"{c[:6]:<6}" for c in cols) + "  비고")
    for r in results:
        if r["error"]:
            print(f"{r['id']:<4} {r['category']:<9} ERR   {r['error'][:80]}")
            continue
        marks = []
        for c in cols:
            ch = r["checks"].get(c)
            marks.append("-" if ch is None else ("O" if ch["ok"] else "X"))
        notes = []
        ch = r["checks"]
        if not ch["tools"]["ok"]:
            notes.append(f"도구 누락 {ch['tools']['detail']['missing']}")
        if not ch["numbers"]["ok"]:
            notes.append(f"수치 누락 {ch['numbers']['detail']['missing']}")
        if not ch["forbidden"]["ok"]:
            notes.append(f"금지어 {ch['forbidden']['detail']}")
        if not ch["disclaimer"]["ok"]:
            notes.append(f"고지 {ch['disclaimer']['detail']['count']}회")
        print(f"{r['id']:<4} {r['category']:<9} {'O' if r['rule_pass'] else 'X':<5} " + " ".join(f"{m:<6}" for m in marks) + "  " + "; ".join(notes))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", help="쉼표로 구분한 케이스 id")
    ap.add_argument("--api", help="서버 주소 (없으면 에이전트를 프로세스 안에서 호출)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--label", default="", help="결과 파일 이름에 붙일 표시 (예: round1)")
    args = ap.parse_args()

    with open(CASES_CSV, encoding="utf-8", newline="") as f:
        cases = list(csv.DictReader(f))
    if args.ids:
        wanted = set(args.ids.split(","))
        cases = [c for c in cases if c["id"] in wanted]

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(lambda c: run_case(c, args.api), cases))

    print_table(results)
    summary = summarize(results)
    print("\n" + json.dumps(summary, ensure_ascii=False, indent=2))

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RUNS_DIR / f"{stamp}{'_' + args.label if args.label else ''}.json"
    out.write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n결과 저장: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
