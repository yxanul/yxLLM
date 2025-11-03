#!/usr/bin/env python3
"""
yxLLM benchmark - compatible with llama.cpp benchmark format
Tests:
  - pp512: Prompt processing (prefill) with 512 tokens
  - tg128: Text generation (decode) with 128 tokens
"""

import os
import time
import torch
from yxllm import LLM, SamplingParams
from transformers import AutoTokenizer


def create_prompt_with_n_tokens(tokenizer, target_tokens=512):
    """Create a prompt with approximately N tokens."""
    # Use repeated text to reach target token count
    base_text = "The quick brown fox jumps over the lazy dog. "
    text = base_text * 100  # Generate long text
    
    # Tokenize and truncate to exact length
    tokens = tokenizer.encode(text)[:target_tokens]
    prompt = tokenizer.decode(tokens)
    return prompt


def benchmark_pp512(llm, tokenizer, num_runs=3):
    """Benchmark prompt processing (prefill) with 512 tokens."""
    prompt = create_prompt_with_n_tokens(tokenizer, 512)
    actual_tokens = len(tokenizer.encode(prompt))
    
    times = []
    for i in range(num_runs + 1):  # +1 for warmup
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start = time.perf_counter()
        # Use different prompts to avoid cache issues
        test_prompt = prompt + f" Run {i}."
        _ = llm.generate([test_prompt], SamplingParams(max_tokens=1), use_tqdm=False)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        elapsed = time.perf_counter() - start
        
        if i > 0:  # Skip warmup
            times.append(elapsed)
    
    # Calculate throughput (tokens/sec for prefill)
    avg_time = sum(times) / len(times)
    std_time = (sum((t - avg_time) ** 2 for t in times) / len(times)) ** 0.5
    throughput = actual_tokens / avg_time
    throughput_std = actual_tokens * std_time / (avg_time ** 2)
    
    return throughput, throughput_std, actual_tokens


def benchmark_tg128(llm, tokenizer, num_runs=3):
    """Benchmark text generation (decode) with 128 tokens."""
    num_tokens = 128
    
    times = []
    for i in range(num_runs + 1):  # +1 for warmup
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start = time.perf_counter()
        # Use different prompts to avoid cache issues
        prompt = f"Hello world {i}"
        _ = llm.generate([prompt], SamplingParams(max_tokens=num_tokens), use_tqdm=False)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        elapsed = time.perf_counter() - start
        
        if i > 0:  # Skip warmup
            times.append(elapsed)
    
    # Calculate throughput (decode tokens/sec)
    avg_time = sum(times) / len(times)
    std_time = (sum((t - avg_time) ** 2 for t in times) / len(times)) ** 0.5
    throughput = num_tokens / avg_time
    throughput_std = num_tokens * std_time / (avg_time ** 2)
    
    return throughput, throughput_std


def get_model_size_gb(model_path):
    """Estimate model size in GB."""
    total_size = 0
    for root, dirs, files in os.walk(model_path):
        for f in files:
            if f.endswith(('.bin', '.safetensors', '.pth')):
                fp = os.path.join(root, f)
                total_size += os.path.getsize(fp)
    return total_size / (1024 ** 3)


def main():
    import sys
    
    # Get model path from command line or environment variable
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        path = os.getenv("MODEL_PATH", "Qwen/Qwen3-0.6B")
    
    # Load model
    print(f"Loading model from: {path}")
    tokenizer = AutoTokenizer.from_pretrained(path)
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)
    
    # Get model info
    model_size_gb = get_model_size_gb(path)
    
    # Print header
    print()
    print("| model                          |       size |     params | backend    |            test |                  t/s |")
    print("| ------------------------------ | ---------: | ---------: | ---------- | --------------: | -------------------: |")
    
    # Benchmark pp512 (prompt processing)
    print("Benchmarking pp512...", end=" ", flush=True)
    pp512_throughput, pp512_std, actual_tokens = benchmark_pp512(llm, tokenizer)
    print(f"✓")
    
    print(f"| qwen3 0.6B BF16                | {model_size_gb:>8.2f} GiB |   596.05 M | PyTorch    |         pp{actual_tokens} | {pp512_throughput:>14.2f} ± {pp512_std:.2f} |")
    
    # Benchmark tg128 (text generation)
    print("Benchmarking tg128...", end=" ", flush=True)
    tg128_throughput, tg128_std = benchmark_tg128(llm, tokenizer)
    print(f"✓")
    
    print(f"| qwen3 0.6B BF16                | {model_size_gb:>8.2f} GiB |   596.05 M | PyTorch    |           tg128 | {tg128_throughput:>14.2f} ± {tg128_std:.2f} |")
    print()
    
    # Comparison
    print(f"\n{'='*60}")
    print(f"📊 Comparison with llama.cpp")
    print(f"{'='*60}")
    print(f"                     llama.cpp       yxLLM         Diff")
    print(f"pp512 (prefill):     14684.68     {pp512_throughput:>8.2f}     {pp512_throughput - 14684.68:+8.2f} ({((pp512_throughput/14684.68 - 1)*100):+.1f}%)")
    print(f"tg128 (decode):       252.48      {tg128_throughput:>8.2f}     {tg128_throughput - 252.48:+8.2f} ({((tg128_throughput/252.48 - 1)*100):+.1f}%)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
