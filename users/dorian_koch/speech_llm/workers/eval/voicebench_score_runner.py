"""Score a VoiceBench response JSONL using VoiceBench's OWN scorers (imported/executed verbatim).

For open/qa subsets: run their `api_judge.py` (unmodified) as a subprocess with the OpenAI client env
pointed at the judge endpoint (a local judge is served under their hard-coded `gpt-4o-mini` alias), producing the
`result-*.jsonl` with per-item judge `score`. Then instantiate their `evaluator_mapping[evaluator]` and call
`.evaluate()`. Rule-based subsets skip the judge. The scoring logic is 100% theirs — we only import and invoke it.
A judged summary records the model that really graded (``--judge_model``) as ``judge_model``; one written before
that key existed was graded by OpenAI's gpt-4o-mini (no reader keys on it: ``ResultNotify`` copies the summary).
"""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import tempfile
import sys


def _load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _writable_copy(package):
    """Import ``package`` from a copy in this job's directory.

    qa_metrics' ``PEDANT()`` (their qa evaluator) downloads its classifier into its own package directory, which in a
    squashfs job venv is read-only (``os.makedirs`` -> OSError errno 38). The copy runs the same code, unchanged.
    """
    spec = importlib.util.find_spec(package)
    if spec is None or spec.origin is None:
        return
    site = tempfile.mkdtemp(prefix=f"vb_{package}_", dir=os.getcwd())
    dst = os.path.join(site, package)
    shutil.copytree(os.path.dirname(spec.origin), dst, copy_function=shutil.copyfile)
    for d, _, _ in os.walk(dst):  # a read-only install can carry read-only modes too
        os.chmod(d, 0o755)
    sys.path.insert(0, site)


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

    sys.path.insert(0, args.repo)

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
        subprocess.run([sys.executable, judge, "--src_file", local], cwd=work, env=env, check=True)
        data = _load(os.path.join(work, f"result-{local}"))
    else:
        data = _load(args.responses)

    # Their evaluator, unchanged.
    _writable_copy("qa_metrics")
    from src.evaluator import evaluator_mapping

    evaluator = evaluator_mapping[args.evaluator]()
    result = evaluator.evaluate(data)

    summary = {"evaluator": args.evaluator, "n": len(data), "result": result}
    if args.run_judge:
        summary["judge_model"] = args.judge_model
    with open(args.out_summary, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print("VB_SCORE", json.dumps(summary, default=str), flush=True)


if __name__ == "__main__":
    main()
