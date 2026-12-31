"""Score a VoiceBench response JSONL using VoiceBench's OWN scorers (imported/executed verbatim).

For open/qa subsets: run their `api_judge.py` (unmodified) as a subprocess with the OpenAI client env
pointed at the judge endpoint (a local judge is served under their hard-coded `gpt-4o-mini` alias), producing the
`result-*.jsonl` with per-item judge `score`. Then instantiate their `evaluator_mapping[evaluator]` and call
`.evaluate()`. Rule-based subsets skip the judge. The scoring logic is 100% theirs — we only import and invoke it.
The judge runs under ``voicebench_judge_usage.py``, which records each call's tokens: ``judge_usage`` in the summary.
A judged summary without ``judge_usage`` predates the counter (same grading; no reader keys on it).
A judged summary records the model that really graded (``--judge_model``) as ``judge_model``; one written before
that key existed was graded by OpenAI's gpt-4o-mini (no reader keys on it: ``ResultNotify`` copies the summary).
"""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import sys


def _load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, help="VoiceBench repo checkout (pinned commit)")
    p.add_argument("--responses", required=True, help="our {model}-{subset}-test-audio.jsonl")
    p.add_argument("--evaluator", required=True)
    p.add_argument("--out_summary", required=True)
    p.add_argument("--run_judge", action="store_true")
    p.add_argument("--judge_base_url", default=None)
    p.add_argument("--judge_model", default="gpt-4o-mini", help="the model that grades (written to the summary)")
    args = p.parse_args()

    sys.path.insert(0, args.repo)  # noqa: TID251  an upstream checkout, not a package

    if args.run_judge:
        # Run their api_judge.py verbatim. It writes 'result-'+src_file in cwd, so stage the responses under a local
        # basename in a directory of this job's own (two judged scores at once shared one file inside the clone job's
        # output) and point the OpenAI client at our judge via env.
        env = {**os.environ}
        # Upstream mode (no --judge_base_url) must grade at OpenAI, as the summary says: drop any endpoint override
        # the client would honour from the caller's environment.
        for var in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
            env.pop(var, None)
        if args.judge_base_url:
            env["OPENAI_BASE_URL"] = args.judge_base_url
            env.setdefault("OPENAI_API_KEY", "EMPTY")
        work = tempfile.mkdtemp(prefix="vb_judge_", dir=os.getcwd())
        local = "vb_resp.jsonl"
        shutil.copy(args.responses, os.path.join(work, local))
        judge = os.path.join(args.repo, "api_judge.py")
        usage = os.path.join(work, "judge_usage.jsonl")
        launcher = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voicebench_judge_usage.py")
        subprocess.run([sys.executable, launcher, usage, judge, "--src_file", local], cwd=work, env=env, check=True)
        data = _load(os.path.join(work, f"result-{local}"))
        calls = _load(usage) if os.path.exists(usage) else []
        judge_usage = {
            "calls": len(calls),
            "failed_calls": sum(not c["ok"] for c in calls),
            "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
            "completion_tokens": sum(c["completion_tokens"] for c in calls),
        }
    else:
        data = _load(args.responses)

    # Their evaluator, unchanged.
    from src.evaluator import evaluator_mapping

    evaluator = evaluator_mapping[args.evaluator]()
    result = evaluator.evaluate(data)

    summary = {"evaluator": args.evaluator, "n": len(data), "result": result}
    if args.run_judge:
        summary["judge_model"] = args.judge_model
        summary["judge_usage"] = judge_usage
    with open(args.out_summary, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print("VB_SCORE", json.dumps(summary, default=str), flush=True)


if __name__ == "__main__":
    main()
