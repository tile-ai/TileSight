"""Record which experts a mixture-of-experts model uses in every decode step. The model reads such a trace to find the load of each GPU.

    python record_routing.py --model path/to/model --tp 8 --prompts prompts.txt --batch 8 --out trace.npz

prompts.txt has one prompt per line (for example AIME or MMLU questions). Needs vLLM 0.19 or newer (enable_return_routed_experts).
Output: array "decode" with the expert IDs, int16, [decode step, MoE layer, request, experts per token]. To use the trace, put the file in
../../data/model_inputs/routing_traces/ and name it in TRACES in ../../paper/flows/vllm.py.
"""
import argparse, os

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True); ap.add_argument("--tp", type=int, required=True); ap.add_argument("--prompts", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--steps", type=int, default=128); ap.add_argument("--dense-layers", type=int, default=0, help="leading layers without experts (3 for DeepSeek)")
    a = ap.parse_args()
    import numpy as np
    from vllm import LLM, SamplingParams
    text = [x.strip() for x in open(a.prompts) if x.strip()][:a.batch]
    assert len(text) == a.batch, "not enough prompts"
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, dtype="auto", trust_remote_code=True, enable_return_routed_experts=True)
    out = llm.generate(text, SamplingParams(temperature=0.0, max_tokens=a.steps, min_tokens=a.steps, ignore_eos=True))
    # routed_experts: [token, layer, expert], the prompt first. The last token is not fed back, so steps - 1 decode steps remain.
    trace = np.stack([np.asarray(o.outputs[0].routed_experts)[-(a.steps - 1):, a.dense_layers:] for o in out], axis=2).astype(np.int16)
    np.savez_compressed(a.out, decode=trace)
    print(a.out, trace.shape)


if __name__ == "__main__":
    main()
