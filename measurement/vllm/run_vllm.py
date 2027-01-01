"""Decode throughput of vLLM (Figs. 9 and 10), target input of 1024 tokens, 1024 tokens out. One process per model and batch size.

    for bs in 1 2 4 8 16 32 64 128 256 512 1024; do
      python run_vllm.py --model path/to/model --name llama33_70b --machine b200x8 --tp 8 --batch $bs --out results.csv
    done

A prompt is the text of 1024 random tokens, as in our measurements. vLLM tokenizes this text again, so the real input can be shorter. The output has
its mean length. --exact sends the token IDs instead, for exactly 1024 tokens.
All requests start together.
decode throughput = generated tokens / (last token of the last request - first token of the last request to start decoding)
Options for other setups: --pp for pipeline parallelism, --gpu-memory 0.95, and --extra '{"attention_backend": "ROCM_AITER_MLA"}' for DeepSeek on AMD GPUs.
"""
import argparse, csv, json, os, random, string

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


def prompt_pool(tok):
    """single tokens that survive decode and encode"""
    words = [p + c for c in string.ascii_letters + string.digits for p in ("", " ")] + [" the", " and", " is", " of", " in", " to", " a", " data", " test", " code", " model"]
    ids = {t[0] for t in (tok(w, add_special_tokens=False)["input_ids"] for w in words) if len(t) == 1}
    pool = sorted(i for i in ids if tok(tok.decode([i], clean_up_tokenization_spaces=False), add_special_tokens=False)["input_ids"] == [i])
    assert len(pool) >= 50, "too few single-token words"
    return pool


def prompts(tok, n, length, exact, seed=0):
    pool = prompt_pool(tok)
    ids = [random.Random(seed + i).choices(pool, k=length) for i in range(n)]
    return [{"prompt_token_ids": x} if exact else tok.decode(x, skip_special_tokens=True, clean_up_tokenization_spaces=False) for x in ids]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True); ap.add_argument("--name", help="model name in the table"); ap.add_argument("--machine", default=""); ap.add_argument("--cohort", default=""); ap.add_argument("--tp", type=int, required=True); ap.add_argument("--pp", type=int, default=1); ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--input", type=int, default=1024); ap.add_argument("--output", type=int, default=1024)
    ap.add_argument("--exact", action="store_true"); ap.add_argument("--gpu-memory", type=float, default=0.92); ap.add_argument("--extra", type=json.loads, default={}, help="more arguments of vllm.LLM, as JSON")
    a = ap.parse_args()
    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, pipeline_parallel_size=a.pp, dtype="auto", trust_remote_code=True, gpu_memory_utilization=a.gpu_memory,
              max_model_len=a.input + a.output + 128, enforce_eager=False, disable_log_stats=False, **a.extra)
    sampling = SamplingParams(max_tokens=a.output, min_tokens=a.output, ignore_eos=True, temperature=0.0)
    llm.generate(prompts(tok, 1, a.input, a.exact, seed=10 ** 6), sampling)                       # warm-up
    out = llm.generate(prompts(tok, a.batch, a.input, a.exact), sampling)
    first, last = max(o.metrics.first_token_ts for o in out), max(o.metrics.last_token_ts for o in out)
    tps = sum(len(o.outputs[0].token_ids) for o in out) / (last - first)
    length = sum(len(o.prompt_token_ids) for o in out) / len(out)
    config = AutoConfig.from_pretrained(a.model, trust_remote_code=True)
    moe = int(any(getattr(config, k, None) for k in ("num_experts", "n_routed_experts", "num_local_experts")))
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        if new:
            w.writerow(["cohort", "machine", "model", "moe", "tp", "pp", "batch", "input_tokens", "measured_tps"])
        w.writerow([a.cohort, a.machine, a.name or os.path.basename(a.model.rstrip("/")), moe, a.tp, a.pp, a.batch, round(length), round(tps, 2)])
    print("batch %d, %.0f input tokens: %.2f decode tokens/s" % (a.batch, length, tps))


if __name__ == "__main__":
    main()
