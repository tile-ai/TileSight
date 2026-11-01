"""WS-only persistent task preparation, separate from protocol solving."""


def finalize(scope,nodes,index):
    """Run after incoming/local protocol identities have been bound together."""
    from dataclasses import replace
    from .queries import prepare_task_queries
    from .normalization import normalize_tasks
    scope=replace(scope,persistent_candidates=prepare_task_queries(scope,nodes,index))
    return replace(scope,persistent_normalization=normalize_tasks(scope,nodes,index))
