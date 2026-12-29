"""Accuracy figures from the CSV files in results/: Figs. 4-10 of the paper, and Figs. 4, 5, 7 and 8 again with the refined model on short and on sustained runs.

usage: python plots.py        (run.py calls it; figures go to results/<version>/figures as PDF and PNG)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

import common as C  # noqa: E402

SYSTEM = "TileSight"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "pdf.fonttype": 42, "axes.linewidth": 0.7})
OPS = {"all_gather": "AllGather", "all_reduce": "AllReduce", "reduce_scatter": "ReduceScatter", "all_to_all": "All-to-All"}
FUSED = {"ag_gemm": "AllGather+GEMM", "gemm_rs": "GEMM+ReduceScatter", "ulysses_attn": "Ulysses Attention"}
TOOLS = [("tilesight", SYSTEM, "#1f4e79", "o"), ("genz", "GenZ", "#2c7a4a", "s"), ("pipeweave", "PipeWeave", "#c45a13", "^")]


def save(fig, version, name):
    d = C.RESULTS / version / "figures"
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(d / (name + "." + ext), dpi=180, bbox_inches="tight")
    plt.close(fig)
    return d / (name + ".pdf")


def parity(ax, series, band=2.0, metric=C.wmape, loc="lower right", legend=None):
    """series = [(label, color, marker, [(predicted, measured)])]: log-log plot, y = x, a grey band, errors in the legend"""
    width, handles = max(len(s[0]) for s in series), []
    for i, (label, color, marker, pts) in enumerate(series):
        h = ax.scatter([m for _, m in pts], [p for p, _ in pts], s=18, color=color, marker=marker, edgecolors="white", linewidth=0.3, alpha=0.8, zorder=9 + i if loc == "upper left" else 9 - i)
        handles.append((h, "%-*s%6.1f%%" % (width, label, metric(pts))))
    v = [x for s in series for q in s[3] for x in q]
    lim = np.array([min(v) * 0.55, max(v) * (1.8 if loc == "lower right" else 9)])          # leave room for the legend
    ax.fill_between(lim, lim / band, lim * band, color="0.85", alpha=0.45, linewidth=0, zorder=0)
    ax.plot(lim, lim, color="black", linewidth=0.7, zorder=1)
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim)
    ax.tick_params(which="minor", length=0)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", alpha=0.2, linewidth=0.45)
    ax.legend(*zip(*handles), loc=legend or loc, prop={"family": "DejaVu Sans Mono", "size": 7}, handlelength=1, handletextpad=0.4, borderpad=0.35)


def pairs(rows, pred, meas):
    return [(float(r[pred]), float(r[meas])) for r in rows if r.get(pred) not in ("", None)]


def fig4(rows, version="paper", name="fig04_gemm"):
    models = [("tilesight", SYSTEM, "#2166AC", "o"), ("pipeweave", "PipeWeave", "#D6604D", "^"), ("neusight", "NeuSight", "#4DAC26", "s"), ("roofline", "Roofline", "#8073AC", "D"), ("genz", "GenZ", "#888888", "P")]
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.6))
    gpus = [g for g in ("B6000", "B200", "H200", "A100", "MI210") if any(r["gpu"] == g for r in rows)]
    for ax in axes[len(gpus):]:
        ax.remove()
    for ax, gpu in zip(axes, gpus):
        rs = [r for r in rows if r["gpu"] == gpu]
        parity(ax, [(n, c, mk, pairs(rs, m + "_us", "measured_us")) for m, n, c, mk in models], metric=C.mape)
        ax.set(title=gpu, xlabel="Measured latency (us)")
    axes[0].set_ylabel("Predicted latency (us)")
    return save(fig, version, name)


def fig5(rows):
    fig, axes = plt.subplots(1, 2, figsize=(6, 2.8))
    for ax, (k, title) in zip(axes, (("FA3", "FA-3 / H200"), ("FA4", "FA-4 / B200"))):
        parity(ax, [(SYSTEM, "#1f4e79", "o", pairs([r for r in rows if (r["kernel"], r["schedule"]) == (k, "periodic_best")], "tilesight_us", "measured_us"))], band=1.2)
        ax.set(title=title, xlabel="Measured latency (us)")
    axes[0].set_ylabel("Predicted (us)")
    return save(fig, "paper", "fig05_flash_attention")


def fig6(rows):
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.set_title("L2 hit rate: %s vs. NCU" % SYSTEM)
    handles = []
    for gpu, c in (("A100", "#1f77b4"), ("H200", "#2ca02c"), ("B200", "#ff7f0e"), ("B6000", "#d62728")):
        rs = [r for r in rows if r["gpu"] == gpu]
        real, pred = (np.array([float(r[k]) for r in rs]) for k in ("measured_hit_rate", "tilesight_hit_rate"))
        some = real > 0                                    # one B200 case reads 0, a profiler error (docs/data.md)
        ax.scatter(np.arange(len(rs)), real, color=c, marker="o", s=5, alpha=0.65, linewidths=0)
        ax.scatter(np.arange(len(rs)), pred, color=c, marker="x", s=6, alpha=0.65, linewidths=0.7)
        handles.append(Line2D([], [], color=c, marker="s", linestyle="None", label="%s: MAE = %.2f pp, MAPE = %.2f%%" % (gpu, 100 * np.abs(real - pred).mean(), 100 * (np.abs(real - pred)[some] / real[some]).mean())))
    ax.add_artist(ax.legend(handles=handles, loc="lower left", fontsize=7))
    ax.legend(handles=[Line2D([], [], color="black", marker=m, linestyle="None", label=n) for m, n in (("o", "NCU (measured)"), ("x", SYSTEM))], loc="lower right", fontsize=7)
    ax.set(xlabel="Configuration (shape x tiling)", ylabel="L2 hit rate", ylim=(-0.05, 1.05))
    ax.grid(True, linestyle="--", alpha=0.35, lw=0.6)
    return save(fig, "paper", "fig06_l2_hit_rate")


def grid(rows, ops, series, version, name, loc="lower right"):
    """one panel per GPU and kernel; series = [(column, label, color, marker)]"""
    fig, axes = plt.subplots(2, len(ops), figsize=(2.75 * len(ops), 4.8))
    for i, gpu in enumerate(("H200", "B200")):
        for ax, (op, title) in zip(axes[i], ops.items()):
            rs = [r for r in rows if (r["gpu"], r["op"]) == (gpu, op)]
            s = [(label, c, mk, pairs(rs, col, "measured_ms")) for col, label, c, mk in series]
            parity(ax, [x for x in s if x[3]], loc=loc, legend="upper left" if op == "all_to_all" else None)
            if i == 0:
                ax.set_title(title)
            else:
                ax.set_xlabel("Measured (ms)")
        axes[i][0].set_ylabel("%sx8\nPredicted (ms)" % gpu)
    fig.tight_layout()
    return save(fig, version, name)


MACHINE = {"a100x1": "A100x1", "b6000x2": "RTX 6000 Pro x2", "b200x8": "B200x8", "b200x32": "B200x32", "h200x4_nvl": "H200-NVL x4", "h200x8_nvl": "H200-NVL x8", "mi325x4": "MI325X x4", "mi325x8": "MI325X x8"}
MODEL = {"qwen2_5_7b": "Qwen2.5-7B", "qwen2_5_14b": "Qwen2.5-14B", "qwen3_32b": "Qwen3-32B", "qwen25_72b": "Qwen2.5-72B", "llama33_70b": "Llama-3.3-70B", "llama33_70b_gguf": "Llama-3.3-70B",
         "llama31_405b": "Llama-3.1-405B", "deepseek_v3": "DeepSeek-V3", "deepseek_r1_0528": "DeepSeek-R1", "qwen3_coder_480b": "Qwen3-Coder-480B", "qwen3_235b_2507": "Qwen3-235B"}
PANELS = """a100x1 qwen2_5_7b, a100x1 qwen2_5_14b, a100x1 qwen3_32b, b6000x2 qwen3_32b, b6000x2 llama33_70b, b200x8 llama33_70b, b200x8 llama31_405b, h200x4_nvl qwen3_32b,
h200x4_nvl qwen25_72b, h200x4_nvl llama33_70b, h200x8_nvl llama33_70b, h200x8_nvl llama31_405b, mi325x4 llama31_405b, mi325x4 llama33_70b, mi325x8 llama31_405b, mi325x8 llama33_70b,
b200x8 deepseek_v3, b200x8 qwen3_coder_480b, b200x32 deepseek_v3, h200x8_nvl deepseek_r1_0528, h200x8_nvl qwen3_235b_2507, b200x8 qwen3_235b_2507, mi325x4 qwen3_235b_2507, mi325x8 qwen3_235b_2507"""
PANELS = [tuple(x.split()) for x in PANELS.replace("\n", " ").split(",")]          # order of Fig. 9 in the paper
MARKERS = {"a100x1": "o", "b6000x2": "s", "b200x8": "^", "b200x32": "D", "h200x4_nvl": "v", "h200x8_nvl": "P", "mi325x4": "X", "mi325x8": "*"}
BARS = [("measured_tps", "vLLM measurement", "#3d4a5c"), ("tilesight_tps", SYSTEM, "#2a9d8f"), ("pipeweave_tps", "PipeWeave", "#e76f51")]


def serving_error(rs, tool="tilesight_tps"):
    return C.time_weighted_mape([(float(r[tool]), float(r["measured_tps"]), int(r["batch"])) for r in rs])


def fig9(rows):
    panels = {}
    for r in sorted(rows, key=lambda r: PANELS.index((r["machine"], r["model"].replace("_gguf", "")))):
        panels.setdefault((r["moe"], r["machine"], r["model"]), []).append(r)
    fig, axes = plt.subplots(6, 4, figsize=(15.5, 13))
    for i, (ax, ((moe, machine, model), rs)) in enumerate(zip(axes.flat, panels.items())):
        rs.sort(key=lambda r: int(r["batch"]))
        x = np.arange(len(rs))
        for j, (col, _, c) in enumerate(BARS):
            ax.bar(x + (j - 1) * 0.27, [float(r[col]) if r[col] else np.nan for r in rs], 0.27, color=c)
        ax.set(yscale="log", xticks=x)
        ax.set_xticklabels([r["batch"] for r in rs], fontsize=7)
        note = "wMAPE: %s %.1f%%" % (SYSTEM, serving_error(rs))
        both = [r for r in rs if r["pipeweave_tps"]]
        if both:
            note += ", PipeWeave %.1f%%" % serving_error(both, "pipeweave_tps")
        ax.text(0.02, 0.96, note, transform=ax.transAxes, fontsize=7, va="top", bbox=dict(facecolor="white", edgecolor="#bbb", pad=1.8, linewidth=0.4))
        ax.set_title("%s  %s" % (MACHINE[machine], MODEL[model]), fontsize=9)
        ax.set_facecolor("#fffdf3" if moe == "1" else "white")
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        if i % 4 == 0:
            ax.set_ylabel("Decode tokens/s", fontsize=8)
        if i >= 20:
            ax.set_xlabel("Batch size", fontsize=8)
    fig.legend(handles=[Patch(facecolor=c, label=n) for _, n, c in BARS], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    return save(fig, "paper", "fig09_vllm")


def fig10(rows):
    """color: tool, marker: GPU platform"""
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    both, handles = [r for r in rows if r["pipeweave_tps"]], []
    for (col, name, c), rs, z in zip(BARS[1:], (rows, both), (3, 4)):
        for machine, m in MARKERS.items():
            pts = pairs([r for r in rs if r["machine"] == machine], col, "measured_tps")
            ax.scatter([m_ for _, m_ in pts], [p for p, _ in pts], s=30, color=c, marker=m, edgecolors="0.25", linewidth=0.3, alpha=0.8, zorder=z)
        handles.append(Line2D([], [], color=c, marker="o", linestyle="None", label="%s %.1f%%" % (name, serving_error(rs, col))))
    lim = np.array([8., 9e4])
    ax.plot(lim, lim, color="black", linewidth=1)
    for k in (0.5, 2):
        ax.plot(lim, k * lim, color="0.5", linewidth=0.8, linestyle="--")
    handles += [Line2D([], [], color="black", label="y = x"), Line2D([], [], color="0.5", linestyle="--", label="y = 2x, y = x/2")]
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Measured decode tokens/s", ylabel="Predicted decode tokens/s")
    ax.grid(True, which="major", alpha=0.3, linewidth=0.45)
    ax.add_artist(ax.legend(handles=handles, loc="upper left", fontsize=7))
    ax.legend(handles=[Line2D([], [], color="0.75", markeredgecolor="0.2", marker=m, linestyle="None", label=MACHINE[k]) for k, m in MARKERS.items()], loc="lower right", ncol=2, fontsize=7)
    return save(fig, "paper", "fig10_vllm_scatter")


MODELS3 = [("paper", "paper", "#b0b7bf", "s"), ("no_dvfs", "refined, no DVFS", "#e0a458", "^"), ("dvfs", "refined, DVFS", "#1f4e79", "o")]


def updated_gemm(files, sustained):
    """Fig. 4 with the refined model, on the measurements of the paper (short runs) or on sustained runs."""
    rows = []
    for gpu, rs in files.items():
        for r in rs:
            if r["no_dvfs_us"] and (r["sustained_us"] or not sustained):
                t = float(r["dvfs_us"]) if sustained else float(r.get("short_us") or r["no_dvfs_us"]) + float(r["launch_us"])
                rows.append(dict(r, gpu=gpu, measured_us=r["sustained_us" if sustained else "single_launch_us"], tilesight_us=t))
    return fig4(rows, "refined", "fig04_gemm_sustained" if sustained else "fig04_gemm")


def updated_attention(fa3, fa4):
    """Fig. 5 with the refined model, 132 shapes each, and the baselines that support FA3"""
    fig, axes = plt.subplots(1, 4, figsize=(14.8, 3.2))
    add = {"FA3": float(fa3[0]["launch_us"]), "FA4": float(fa4[0]["launch_us"])}
    for ax, (name, rows, gt, col, launch, title) in zip(axes, (("FA3", fa3, "short_run_us", "short_us", 1, "FA-3 / H200, short runs"), ("FA3", fa3, "sustained_us", "dvfs_us", 1, "FA-3 / H200, sustained"),
                                                               ("FA4", fa4, "short_run_us", "short_us", 1, "FA-4 / B200, short runs"), ("FA4", fa4, "sustained_us", "dvfs_us", 0, "FA-4 / B200, sustained"))):
        tools = (("pipeweave", "PipeWeave", "#c45a13", "^"), ("roofline", "Roofline", "#8073AC", "D"), ("genz", "GenZ", "#2c7a4a", "s")) if name == "FA3" else ()
        parity(ax, [(SYSTEM, "#1f4e79", "o", [(p + launch * add[name], m) for p, m in pairs(rows, col, gt)])] + [(n, c, mk, pairs(rows, k + "_us", gt)) for k, n, c, mk in tools])
        ax.set(title=title, xlabel="Measured latency (us)")
    axes[0].set_ylabel("Predicted (us)")
    return save(fig, "refined", "fig05_flash_attention")


def pruning(rows):
    """mean loss of the kept configurations over the test spaces"""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.5), sharey=True)
    groups = (("TK", "8"), ("TK", "4"), ("TD", "8"), ("NCCL", "8"))
    for ax, gpu in zip(axes, ("H200", "B200")):
        for i, (fw, n) in enumerate(groups):
            s = [r for r in rows if (r["set"], r["gpu"], r["framework"], r["ranks"]) == ("test", gpu, fw, n)]
            for dx, k, c in ((-0.2, "loss", "#1f4e79"), (0.2, "random_loss", "#c9cdd3")):
                v = np.mean([float(r[k]) for r in s])
                ax.bar(i + dx, v, 0.38, color=c)
                ax.text(i + dx, v + 0.3, "%.1f" % v, ha="center", fontsize=8)
        ax.set_xticks(range(4), ["%s x%s" % g for g in groups])
        ax.set(title=gpu, ylim=(0, 28))
        ax.grid(axis="y", alpha=0.25, linewidth=0.45)
    axes[0].set_ylabel("Mean loss vs. best (%)")
    axes[0].legend(handles=[Patch(color="#1f4e79", label=SYSTEM), Patch(color="#c9cdd3", label="Random choice")], loc="upper left", ncol=2, fontsize=8)
    fig.tight_layout()
    return save(fig, "refined", "pruning")


def three_models(panels, name):
    """the paper's model, refined model at a fixed clock, refined model; top: short runs, bottom: sustained runs"""
    fig, axes = plt.subplots(2, len(panels), figsize=(3.6 * len(panels), 6.6), squeeze=False)
    for column, (title, rows, short_gt, launch_short, launch_long) in zip(axes.T, panels):
        for ax, gt, own, launch, run in ((column[0], short_gt, "short_us", launch_short, "short runs"), (column[1], "sustained_us", "dvfs_us", launch_long, "sustained")):
            rs = [r for r in rows if r[gt] and r["no_dvfs_us"]]
            cols = {"paper": "paper_model_us", "no_dvfs": "no_dvfs_us", "dvfs": own}
            parity(ax, [(n, c, mk, [(p + x, m) for p, m in pairs(rs, cols[k], gt)]) for (k, n, c, mk), x in zip(MODELS3, launch)], metric=C.mape, loc="upper left")
            ax.set(title="%s, %s" % (title, run))
        column[1].set_xlabel("Measured latency (us)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Predicted latency (us)")
    return save(fig, "refined", name)


def draw(versions=("paper", "refined")):
    def rows(version, name):
        p = C.RESULTS / version / (name + ".csv")
        return C.read_csv(p) if p.exists() else None
    out = []
    if "paper" in versions:
        for name, fns in (("gemm", [fig4]), ("fa", [fig5]), ("cache", [fig6]), ("vllm", [fig9, fig10])):
            if rows("paper", name):
                out += [f(rows("paper", name)) for f in fns]
        if rows("paper", "dist"):
            d = [r for r in rows("paper", "dist") if r["setting"] == "paper"]
            out += [grid(d, OPS, [(t + "_ms", n, c, m) for t, n, c, m in TOOLS], "paper", "fig07_collectives"), grid(d, FUSED, [("tilesight_ms", SYSTEM, "#1f4e79", "o")], "paper", "fig08_fused_kernels")]
    if "refined" in versions:
        five = {gpu: rows("refined", "gemm_" + gpu.lower()) for gpu in ("H200", "B200", "B6000", "A100", "MI210")}
        if all(five.values()):
            out += [updated_gemm(five, False), updated_gemm(five, True)]
        if any(five.values()):
            out.append(three_models([(k, v, "single_launch_us", (0, *2 * [float(v[0]["launch_us"])]), (0, 0, 0)) for k, v in five.items() if v], "gemm"))
        if rows("refined", "fa3") and rows("refined", "fa4"):
            a, b = rows("refined", "fa3"), rows("refined", "fa4")
            x, y = float(a[0]["launch_us"]), float(b[0]["launch_us"])
            out += [updated_attention(a, b), three_models([("FA3 / H200", a, "short_run_us", (0, x, x), (0, x, x)), ("FA4 / B200", b, "short_run_us", (0, y, y), (-2.0, 0, 0))], "flash_attention")]
        if rows("refined", "collectives"):
            c = rows("refined", "collectives")
            out.append(grid(c, OPS, [("refined_ms", SYSTEM, "#1f4e79", "o")] + [(t + "_ms", n, x, m) for t, n, x, m in TOOLS[1:]], "refined", "fig07_collectives"))
            out.append(grid(c, OPS, [("paper_model_ms", "paper", "#b0b7bf", "s"), ("refined_ms", "refined", "#1f4e79", "o")], "refined", "collectives", "upper left"))
        if rows("refined", "fused") and rows("refined", "ulysses"):
            d = rows("refined", "fused") + [r for r in rows("refined", "ulysses") if r["variant"] == "offset"]
            out.append(grid(d, FUSED, [("short_ms", SYSTEM, "#1f4e79", "o")], "refined", "fig08_fused_kernels"))
            out.append(grid(d, FUSED, [({"dvfs": "short", "paper": "paper_model"}.get(k, k) + "_ms", n, c, m) for k, n, c, m in MODELS3], "refined", "fused_kernels", "upper left"))
        if rows("refined", "pruning_spaces"):
            out.append(pruning(rows("refined", "pruning_spaces")))
    return out


if __name__ == "__main__":
    for path in draw():
        print(path)
