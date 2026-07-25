"""Latency benchmark for the DocuSense /query endpoint.

Fires N requests (sequentially by default) and prints min / mean / p50 / p95 /
p99 / max latency in milliseconds. Use this to back the resume claim of
"sub-second retrieval latency on a 10K+ chunk index" with a real number.

Usage:
    python scripts/benchmark.py                            # 50 reqs, built-in questions
    python scripts/benchmark.py --n 200 --concurrency 4    # higher load
    python scripts/benchmark.py --questions q.txt          # one question per line

Notes:
    * Measures wall-clock end-to-end latency from the client's perspective —
      includes network, FastAPI, embedding call, Pinecone retrieval, and LLM.
    * Run a few warmup requests first (default 3) so connection pools and
      Pinecone caches are warm before the measured run.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time
from pathlib import Path

import httpx

DEFAULT_QUESTIONS = [
    "What is the main topic of this corpus?",
    "Summarise the key findings.",
    "What methodology is described?",
    "List any constraints or limitations mentioned.",
    "What are the recommended next steps?",
    "Who are the intended audiences?",
    "What metrics or KPIs are discussed?",
    "Are there any risks called out?",
]


def percentile(values: list[float], p: float) -> float:
    """Return the p-th percentile (0-100) of `values` using linear interpolation."""
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


async def _one_request(client: httpx.AsyncClient, url: str, question: str, top_k: int) -> tuple[float, int]:
    """Issue one POST /query, return (latency_ms, status_code)."""
    start = time.perf_counter()
    resp = await client.post(url, json={"question": question, "top_k": top_k})
    elapsed_ms = (time.perf_counter() - start) * 1000
    return elapsed_ms, resp.status_code


async def _run(base_url: str, questions: list[str], n: int, concurrency: int, top_k: int, warmup: int) -> None:
    """Drive the benchmark — warmup, measured run, then print the summary table."""
    url = f"{base_url.rstrip('/')}/query"
    timeout = httpx.Timeout(30.0, connect=5.0)

    async with httpx.AsyncClient(timeout=timeout) as client:
        # --- Warmup ---
        if warmup > 0:
            print(f"Warming up with {warmup} request(s)...")
            for i in range(warmup):
                await _one_request(client, url, questions[i % len(questions)], top_k)

        # --- Measured run ---
        print(f"Running {n} request(s) with concurrency={concurrency}...\n")
        sem = asyncio.Semaphore(concurrency)
        latencies: list[float] = []
        statuses: dict[int, int] = {}

        async def _bounded(i: int) -> None:
            async with sem:
                q = questions[i % len(questions)]
                latency_ms, status = await _one_request(client, url, q, top_k)
                latencies.append(latency_ms)
                statuses[status] = statuses.get(status, 0) + 1

        wall_start = time.perf_counter()
        await asyncio.gather(*(_bounded(i) for i in range(n)))
        wall_elapsed = time.perf_counter() - wall_start

    # --- Report ---
    ok = statuses.get(200, 0)
    rps = n / wall_elapsed if wall_elapsed > 0 else 0.0

    print("=" * 56)
    print(f"  requests:      {n}  (ok={ok}, errors={n - ok})")
    print(f"  concurrency:   {concurrency}")
    print(f"  wall time:     {wall_elapsed:.2f} s")
    print(f"  throughput:    {rps:.2f} req/s")
    print("-" * 56)
    print(f"  min:   {min(latencies):8.1f} ms")
    print(f"  mean:  {statistics.mean(latencies):8.1f} ms")
    print(f"  p50:   {percentile(latencies, 50):8.1f} ms")
    print(f"  p95:   {percentile(latencies, 95):8.1f} ms")
    print(f"  p99:   {percentile(latencies, 99):8.1f} ms")
    print(f"  max:   {max(latencies):8.1f} ms")
    print("=" * 56)

    if statuses and set(statuses.keys()) != {200}:
        print(f"  status breakdown: {statuses}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark DocuSense /query latency.")
    p.add_argument("--base-url", default="http://localhost:8000", help="DocuSense service base URL.")
    p.add_argument("--n", type=int, default=50, help="Number of measured requests.")
    p.add_argument("--concurrency", type=int, default=1, help="Concurrent in-flight requests.")
    p.add_argument("--top-k", type=int, default=5, help="top_k passed to /query.")
    p.add_argument("--warmup", type=int, default=3, help="Warmup requests before measuring.")
    p.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="Optional path to a text file with one question per line.",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    if args.questions:
        questions = [
            line.strip() for line in args.questions.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not questions:
            raise SystemExit(f"No questions found in {args.questions}")
    else:
        questions = DEFAULT_QUESTIONS

    asyncio.run(_run(
        base_url=args.base_url,
        questions=questions,
        n=args.n,
        concurrency=args.concurrency,
        top_k=args.top_k,
        warmup=args.warmup,
    ))


if __name__ == "__main__":
    main()
