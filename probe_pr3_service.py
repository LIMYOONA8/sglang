"""Record deterministic SGLang model outputs for Host/Direct comparison."""

import argparse
import concurrent.futures
import json
import math
import time
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--input-ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--min-context", type=int, default=4097)
    parser.add_argument("--concurrency", type=int, default=1)
    args = parser.parse_args()
    prompts = json.loads(args.input_ids.read_text())
    if prompts and isinstance(prompts[0], int):
        prompts = [prompts]
    if not prompts or any(
        not isinstance(p, list)
        or len(p) < args.min_context
        or any(type(i) is not int or i < 0 for i in p)
        for p in prompts
    ):
        parser.error("Expected token ID lists long enough to exceed the hot buffer")
    if args.max_new_tokens <= 0 or args.concurrency <= 0:
        parser.error("Expected positive generation length and concurrency")
    config = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": 0,
        "ignore_eos": True,
    }

    def generate(ids):
        req = urllib.request.Request(
            args.url.rstrip("/") + "/generate",
            json.dumps(
                {"input_ids": ids, "sampling_params": config, "return_logprob": True}
            ).encode(),
            {"Content-Type": "application/json"},
        )
        start = time.monotonic()
        with urllib.request.urlopen(req, timeout=1800) as response:
            result = json.load(response)
        if len(result.get("output_ids", [])) != args.max_new_tokens:
            raise RuntimeError(f"Unexpected output length: {result.get('meta_info')}")
        return {"elapsed_s": time.monotonic() - start, "result": result}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(generate, prompts))
    report = {"prompts": prompts, "sampling_params": config, "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    if args.baseline:
        base = json.loads(args.baseline.read_text())
        if base["prompts"] != prompts or base["sampling_params"] != config:
            raise RuntimeError("Baseline inputs or sampling differ")
        for i, (a, b) in enumerate(zip(base["results"], results, strict=True)):
            aa, bb = a["result"], b["result"]
            if aa["output_ids"] != bb["output_ids"]:
                raise RuntimeError(
                    f"Token mismatch for request {i}; both raw outputs retained"
                )
            pa = aa["meta_info"].get("output_token_logprobs", [])
            pb = bb["meta_info"].get("output_token_logprobs", [])
            if len(pa) != len(aa["output_ids"]) or len(pb) != len(bb["output_ids"]):
                raise RuntimeError(f"Logprob count mismatch for request {i}")
            if [x[1] for x in pa] != aa["output_ids"] or [x[1] for x in pb] != bb["output_ids"]:
                raise RuntimeError(f"Logprob token IDs mismatch for request {i}")
            delta = [abs(x[0] - y[0]) for x, y in zip(pa, pb, strict=True)]
            if any(not math.isfinite(x) for x in delta):
                raise RuntimeError(f"Nonfinite logprob delta for request {i}")
            print(
                f"Request {i}: identical tokens, max sampled-token logprob delta {max(delta):.6g}"
            )
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
