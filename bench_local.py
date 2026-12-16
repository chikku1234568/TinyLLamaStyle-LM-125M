"""Benchmark local Ollama serving (CPU-only vs. local RTX 3060 GPU) for TTFT, ITL, and throughput."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import aiohttp

from bench_vllm import PROMPTS, _percentile


async def _ollama_chat_stream(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    num_gpu: int,
) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "options": {
            "num_gpu": num_gpu,
            "num_predict": max_tokens,
            "temperature": 0.0,
        },
    }
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    eval_count = 0
    eval_duration_ns = 0
    prompt_eval_duration_ns = 0

    async with session.post(url, json=payload) as resp:
        resp.raise_for_status()
        async for raw_line in resp.content:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            data = json.loads(line)
            msg = data.get("message") or {}
            if msg.get("content") and first_tok_t is None:
                first_tok_t = time.perf_counter()
            if data.get("done"):
                eval_count = int(data.get("eval_count") or 0)
                eval_duration_ns = int(data.get("eval_duration") or 0)
                prompt_eval_duration_ns = int(data.get("prompt_eval_duration") or 0)
                break

    t_end = time.perf_counter()
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else ((t_end - t0) * 1000.0)
    decode_s = max(1e-6, eval_duration_ns / 1e9) if eval_duration_ns > 0 else max(1e-6, t_end - (first_tok_t or t0))
    itl_ms = (decode_s * 1000.0 / max(1, eval_count)) if eval_count > 0 else 0.0
    return {
        "ttft_ms": ttft_ms,
        "prompt_eval_ms": prompt_eval_duration_ns / 1e6,
        "itl_ms": itl_ms,
        "completion_tokens": eval_count,
    }


async def benchmark_ollama_mode(
    base_url: str,
    model: str,
    num_gpu: int,
    label: str,
    concurrencies: list[int],
    requests_per_level: int,
    max_tokens: int,
) -> dict:
    url = f"{base_url.rstrip('/')}/api/chat"
    connector = aiohttp.TCPConnector(limit=32)

    async with aiohttp.ClientSession(connector=connector) as session:
        # Warm-up (loads model onto CPU or GPU)
        warm = await _ollama_chat_stream(session, url, model, PROMPTS[0], max_tokens, num_gpu)

        rows = []
        for c in concurrencies:
            n_req = max(c * 2, requests_per_level)
            sem = asyncio.Semaphore(c)

            async def run_one(idx: int) -> dict:
                async with sem:
                    return await _ollama_chat_stream(
                        session, url, model, PROMPTS[idx % len(PROMPTS)], max_tokens, num_gpu
                    )

            t0 = time.perf_counter()
            results = await asyncio.gather(*(run_one(i) for i in range(n_req)))
            wall_s = max(1e-6, time.perf_counter() - t0)

            ttfts = [r["ttft_ms"] for r in results]
            itls = [r["itl_ms"] for r in results if r["completion_tokens"] > 1]
            total_toks = sum(r["completion_tokens"] for r in results)
            row = {
                "concurrency": c,
                "requests": n_req,
                "wall_sec": round(wall_s, 3),
                "total_output_tokens": total_toks,
                "throughput_tok_per_sec": round(total_toks / wall_s, 1),
                "req_per_sec": round(n_req / wall_s, 2),
                "ttft_ms_p50": round(_percentile(ttfts, 50), 2),
                "ttft_ms_p95": round(_percentile(ttfts, 95), 2),
                "itl_ms_mean": round(statistics.mean(itls), 2) if itls else 0.0,
                "itl_ms_p95": round(_percentile(itls, 95), 2) if itls else 0.0,
            }
            print(
                f"[{label}] c={c:2d} | reqs={n_req:2d} | TTFT p50={row['ttft_ms_p50']:6.1f}ms | "
                f"ITL={row['itl_ms_mean']:5.2f}ms | throughput={row['throughput_tok_per_sec']:7.1f} tok/s",
                flush=True,
            )
            rows.append(row)

    return {
        "label": label,
        "num_gpu": num_gpu,
        "warmup_ttft_ms": round(warm["ttft_ms"], 2),
        "concurrency_sweep": rows,
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark local Ollama CPU vs GPU serving.")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="tinyllama-dpo")
    parser.add_argument("--concurrencies", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument("--requests-per-level", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--out", type=Path, default=Path("artifacts/bench_local.json"))
    args = parser.parse_args()

    cpu_res = await benchmark_ollama_mode(
        args.base_url, args.model, num_gpu=0, label="ollama_cpu",
        concurrencies=args.concurrencies, requests_per_level=args.requests_per_level, max_tokens=args.max_tokens,
    )
    gpu_res = await benchmark_ollama_mode(
        args.base_url, args.model, num_gpu=99, label="ollama_rtx3060",
        concurrencies=args.concurrencies, requests_per_level=args.requests_per_level, max_tokens=args.max_tokens,
    )
    report = {
        "model": args.model,
        "gguf": "artifacts/tinyllama-dpo-f16.gguf",
        "max_tokens": args.max_tokens,
        "modes": {
            "ollama_cpu": cpu_res,
            "ollama_rtx3060": gpu_res,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
