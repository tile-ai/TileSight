"""WS-specific S6 input adapter; shared operation facts, separate traversal."""
from .prepare import prepare

def solve_protocols(facts, prepared, *, source_task=None):
    from .normalize import normalize
    from .ledger import analyze
    inputs = normalize(facts, prepared)
    # Named rendezvous has its own closed generation basis. Mbarrier sparse
    # waits may consume that execution-order evidence, never the named count
    # as their own generation index.
    from .named import analyze as analyze_named
    prepared.named_analysis = analyze_named(facts, prepared)
    result = analyze(facts, prepared, inputs)
    from .task_protocol import repair
    result = repair(facts, prepared, inputs, result, source_task)
    result['streams'] = inputs['streams']
    result['boundary_inputs'] = inputs['boundary_inputs']
    result['external_boundary_inputs'] = inputs['external_boundary_inputs']
    prepared.protocol_analysis = result
    from .queues import analyze as analyze_queues
    prepared.queue_analysis = analyze_queues(facts, prepared)
    from .memory import analyze as analyze_memory
    prepared.memory_analysis = analyze_memory(facts, prepared)
    from .graph import analyze as analyze_graph
    prepared.graph_analysis = analyze_graph(facts, prepared)
    from .projection import analyze as partition_domains
    prepared.projection_analysis = partition_domains(prepared)
    return result


__all__ = ['prepare', 'solve_protocols']
