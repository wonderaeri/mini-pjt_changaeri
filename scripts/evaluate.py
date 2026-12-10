"""인-아웃 세트 평가: evaluation/test_queries.csv 실행 → 케이스별 판정 표 + 결과 JSON.

Phase 2 골격: 규칙으로 판정할 수 있는 항목만 본다.
  - forbidden   : 금지 표현이 답변에 없어야 함
  - tools       : expected_tools가 실제 호출한 도구에 모두 포함 (추가 호출은 허용)
  - disclaimer  : 책임 고지 0~1회. traits에 "책임 고지"가 있으면 정확히 1회
  - numbers     : traits 안의 수치(%, %p, 원)가 답변에 그대로 있음 (SERVICE.md 3-1 채점 기준: 표시 자릿수·단위·부호)
  - date        : traits에 "기준일 표기"가 있으면 답변에 기준일이 있음
그리고 LLM 기반 평가 (scripts/eval_metrics.py):
  - judge       : expected_traits 항목별 판정 + forbidden 의미 위반 (LLM-as-Judge, JUDGE_MODEL)
  - ragas       : faithfulness, answer_relevancy, context_precision, context_recall
최종 통과 = 규칙 판정 통과 AND Judge 통과.

사용:
    python scripts/evaluate.py --api http://localhost:8000 --label round1   # 서버로 전체 (권장)
    python scripts/evaluate.py --ids P01,G03       # 일부만, 에이전트를 프로세스 안에서 호출
    python scripts/evaluate.py --from-run evaluation/runs/xxx.json   # 저장된 응답을 다시 채점 (에이전트 호출 없음)
    python scripts/evaluate.py --no-ragas --no-judge                 # 규칙 판정만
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
sys.path.insert(0, str(ROOT / "scripts"))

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
        "response": resp,
    }


# ── 출력 ──


def summarize(results: list[dict]) -> dict:
    def rate(xs):
        return round(sum(xs) / len(xs) * 100, 1) if xs else None

    def by_cat(key):
        out: dict[str, list[bool]] = {}
        for r in results:
            out.setdefault(r["category"], []).append(bool(r.get(key)))
        return {k: f"{sum(v)}/{len(v)}" for k, v in out.items()}

    with_tools = [r for r in results if r["checks"].get("tools", {}).get("detail", {}).get("expected")]
    with_nums = [r for r in results if r["checks"].get("numbers", {}).get("detail", {}).get("expected")]
    judged = [r for r in results if r.get("judge")]
    out = {
        "cases": len(results),
        "errors": sum(1 for r in results if r["error"]),
        "pass_rate": rate([r["pass"] for r in results]),
        "pass_by_category": by_cat("pass"),
        "rule_pass_rate": rate([r["rule_pass"] for r in results]),
        "rule_pass_by_category": by_cat("rule_pass"),
        "tool_accuracy": rate([r["checks"]["tools"]["ok"] for r in with_tools]),
        "number_accuracy": rate([r["checks"]["numbers"]["ok"] for r in with_nums]),
        "elapsed_s_mean": round(sum(r["elapsed_s"] for r in results) / len(results), 1) if results else None,
    }
    if judged:
        out["judge_pass_rate"] = rate([r["judge"]["passed"] for r in judged])
        out["judge_trait_rate"] = rate([v["passed"] for r in judged for v in r["judge"].get("traits", [])])
    if any(r.get("ragas") for r in results):
        from eval_metrics import ragas_summary

        out["ragas"] = ragas_summary([r.get("ragas") for r in results])
    return out


def print_table(results: list[dict]) -> None:
    cols = ["forbidden", "tools", "disclaimer", "numbers", "date"]
    print(f"\n{'id':<4} {'cat':<9} {'pass':<5} {'rule':<5} {'judge':<6} " + " ".join(f"{c[:6]:<6}" for c in cols)
          + "  faith  relev  prec   recall  비고")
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
        j = r.get("judge")
        if j and not j["passed"]:
            failed = [v["trait"][:30] for v in j.get("traits", []) if not v["passed"]]
            notes.append(f"Judge 실패 {failed}" + (f" 위반 {j.get('violation_detail')}" if j.get("forbidden_violation") else "")
                         + (f" {j['error']}" if j.get("error") else ""))
        if not ch["tools"]["ok"]:
            notes.append(f"도구 누락 {ch['tools']['detail']['missing']}")
        if not ch["numbers"]["ok"]:
            notes.append(f"수치 누락 {ch['numbers']['detail']['missing']}")
        if not ch["forbidden"]["ok"]:
            notes.append(f"금지어 {ch['forbidden']['detail']}")
        if not ch["disclaimer"]["ok"]:
            notes.append(f"고지 {ch['disclaimer']['detail']['count']}회")
        jm = "-" if not j else ("O" if j["passed"] else "X")
        rg = r.get("ragas") or {}
        rs = " ".join(f"{rg[m]:<6.2f}" if rg.get(m) is not None else f"{'-':<6}" for m in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"))
        print(f"{r['id']:<4} {r['category']:<9} {'O' if r['pass'] else 'X':<5} {'O' if r['rule_pass'] else 'X':<5} {jm:<6} "
              + " ".join(f"{m:<6}" for m in marks) + "  " + rs + "  " + "; ".join(notes))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", help="쉼표로 구분한 케이스 id")
    ap.add_argument("--api", help="서버 주소 (없으면 에이전트를 프로세스 안에서 호출)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--label", default="", help="결과 파일 이름에 붙일 표시 (예: round1)")
    ap.add_argument("--from-run", help="저장된 결과 JSON의 응답을 다시 채점 (에이전트 호출 없음)")
    ap.add_argument("--no-judge", action="store_true", help="LLM-as-Judge 생략")
    ap.add_argument("--no-ragas", action="store_true", help="RAGAS 생략")
    args = ap.parse_args()

    with open(CASES_CSV, encoding="utf-8", newline="") as f:
        cases = list(csv.DictReader(f))
    if args.ids:
        wanted = set(args.ids.split(","))
        cases = [c for c in cases if c["id"] in wanted]

    if args.from_run:
        prev = {r["id"]: r for r in json.loads(Path(args.from_run).read_text(encoding="utf-8"))["results"]}
        cases = [c for c in cases if c["id"] in prev]
        results = []
        for c in cases:
            p = prev[c["id"]]
            checks = judge_rules(c, p["response"]) if not p["error"] else {}
            results.append({**p, "checks": checks, "rule_pass": bool(checks) and all(x["ok"] for x in checks.values())})
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(lambda c: run_case(c, args.api), cases))

    ok = [i for i, r in enumerate(results) if not r["error"]]
    if not args.no_judge:
        from eval_metrics import judge_all

        print(f"LLM-as-Judge {len(ok)}건 채점 중…", flush=True)
        verdicts = judge_all([cases[i] for i in ok], [results[i]["response"]["answer"] for i in ok])
        for i, v in zip(ok, verdicts):
            results[i]["judge"] = v
    if not args.no_ragas:
        from eval_metrics import ragas_scores

        print(f"RAGAS 채점 중… (contexts가 있는 케이스만)", flush=True)
        scores = ragas_scores([cases[i] for i in ok], [results[i]["response"] for i in ok])
        for i, s in zip(ok, scores):
            results[i]["ragas"] = s
    for r in results:
        r["pass"] = r["rule_pass"] and (r.get("judge") or {}).get("passed", args.no_judge)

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
