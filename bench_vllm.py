"""Benchmark an OpenAI-compatible vLLM server for TTFT, ITL, and throughput vs. concurrency."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path

import aiohttp


PROMPTS = [
    "Explain what gravity is in two simple sentences.",
    "Give me three practical tips to focus while studying.",
    "Describe how photosynthesis converts sunlight into energy.",
    "What is the difference between RAM and storage on a computer?",
    "Summarize why clean drinking water is important for public health.",
    "Explain how a binary search algorithm works on a sorted list.",
    "List four ways to reduce household electricity consumption.",
    "What causes ocean tides on Earth?",
]


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return s[idx]


async def _one_request(
    session: aiohttp.ClientSession,
    url: str,
    headers: dict[str, str],
    model: str,
    prompt: str,
    max_tokens: int,
) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    token_times: list[float] = []
    chunks_text: list[str] = []
    completion_tokens = 0

    async with session.post(url, headers=headers, json=payload) as resp:
        resp.raise_for_status()
        async for raw_line in resp.content:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            data = json.loads(data_str)
            if data.get("usage") and data["usage"].get("completion_tokens") is not None:
                completion_tokens = int(data["usage"]["completion_tokens"])
            choices = data.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    token_times.append(now)
                    chunks_text.append(content)

    t_end = time.perf_counter()
    if completion_tokens == 0:
        completion_tokens = len(token_times)
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else ((t_end - t0) * 1000.0)
    decode_sec = max(1e-6, t_end - (first_tok_t or t_end))
    itl_ms = (decode_sec * 1000.0 / max(1, completion_tokens - 1)) if completion_tokens > 1 else 0.0
    return {
        "ttft_ms": ttft_ms,
        "itl_ms": itl_ms,
        "latency_s": t_end - t0,
        "completion_tokens": completion_tokens,
        "text": "".join(chunks_text),
    }


async def benchmark_concurrency(
    base_url: str,
    api_key: str,
    model: str,
    concurrency: int,
    num_requests: int,
    max_tokens: int,
) -> dict:
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    sem = asyncio.Semaphore(concurrency)
    connector = aiohttp.TCPConnector(limit=max(64, concurrency * 2))
    async with aiohttp.ClientSession(connector=connector) as session:
        async def run_one(idx: int) -> dict:
            async with sem:
                return await _one_request(
                    session, url, headers, model, PROMPTS[idx % len(PROMPTS)], max_tokens
                )

        t0 = time.perf_counter()
        results = await asyncio.gather(*(run_one(i) for i in range(num_requests)))
        wall_s = max(1e-6, time.perf_counter() - t0)

    ttfts = [r["ttft_ms"] for r in results]
    itls = [r["itl_ms"] for r in results if r["completion_tokens"] > 1]
    total_tokens = sum(r["completion_tokens"] for r in results)
    return {
        "concurrency": concurrency,
        "requests": num_requests,
        "wall_sec": round(wall_s, 3),
        "total_output_tokens": total_tokens,
        "throughput_tok_per_sec": round(total_tokens / wall_s, 1),
        "req_per_sec": round(num_requests / wall_s, 2),
        "ttft_ms_p50": round(_percentile(ttfts, 50), 2),
        "ttft_ms_p95": round(_percentile(ttfts, 95), 2),
        "itl_ms_mean": round(statistics.mean(itls), 2) if itls else 0.0,
        "itl_ms_p95": round(_percentile(itls, 95), 2) if itls else 0.0,
    }


async def run_suite(
    base_url: str,
    api_key: str,
    model: str,
    concurrencies: list[int],
    requests_per_level: int,
    max_tokens: int,
    out_path: Path,
) -> dict:
    # Warm-up request (measures cold/first-use vs warm)
    connector = aiohttp.TCPConnector()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    url = f"{base_url.rstrip('/')}/chat/completions"

    async with aiohttp.ClientSession(connector=connector) as session:
        warmup = await _one_request(session, url, headers, model, PROMPTS[0], max_tokens)
        second = await _one_request(session, url, headers, model, PROMPTS[0], max_tokens)

    rows = []
    for c in concurrencies:
        n_req = max(c * 2, requests_per_level)
        row = await benchmark_concurrency(base_url, api_key, model, c, n_req, max_tokens)
        print(
            f"c={c:2d} | reqs={n_req:3d} | TTFT p50={row['ttft_ms_p50']:6.1f}ms p95={row['ttft_ms_p95']:6.1f}ms | "
            f"ITL={row['itl_ms_mean']:5.2f}ms | throughput={row['throughput_tok_per_sec']:8.1f} tok/s",
            flush=True,
        )
        rows.append(row)

    report = {
        "model": model,
        "max_tokens": max_tokens,
        "first_request": {
            "ttft_ms": round(warmup["ttft_ms"], 2),
            "itl_ms": round(warmup["itl_ms"], 2),
            "tokens": warmup["completion_tokens"],
            "sample_text": warmup["text"][:300],
        },
        "warm_single_request": {
            "ttft_ms": round(second["ttft_ms"], 2),
            "itl_ms": round(second["itl_ms"], 2),
            "tokens": second["completion_tokens"],
        },
        "concurrency_sweep": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark OpenAI-compatible vLLM server.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key-env", default="VLLM_API_KEY")
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrencies", nargs="+", type=int, default=[1, 4, 16, 32, 64])
    parser.add_argument("--requests-per-level", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--out", type=Path, default=Path("artifacts/bench_vllm.json"))
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env, "")
    report = asyncio.run(
        run_suite(
            base_url=args.base_url,
            api_key=api_key,
            model=args.model,
            concurrencies=args.concurrencies,
            requests_per_level=args.requests_per_level,
            max_tokens=args.max_tokens,
            out_path=args.out,
        )
    )
    print(json.dumps(report, indent=2))
