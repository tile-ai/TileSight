"""Issuer identities from stored contextual facts; no solver or target imports."""

from .contracts import IssuerAnalysis, IssuerBinding, IssuerScope


def context_reference(occurrence):
    return 'context:' + ('.'.join(map(str, occurrence)) or 'root')


def bind_issuers(root):
    """Bind all occurrences, including body-bearing bindings and control nodes.

    Thread-partition arms are distinct nested identities. Consumers must use
    actual contextual participant domains, path conditions and structural order
    to reason about concurrency: identities alone establish no dependency.
    """
    scopes = [IssuerScope('issuer:cta', 'cta_default', None, root.source,
                          root.occurrence, context_reference(root.occurrence))]
    bindings = []

    def visit(node, issuer, trusted=frozenset(), conditional=False, unknown=False):
        unknown = unknown or node.status == 'unknown_context'
        inactive = node.status == 'inactive' or node.context.empty
        # Non-If activation (BlockRealize, etc.) has no branch classification.
        # Preserve its condition, but do not silently certify a fixed domain.
        conditional = conditional or any(
            p.value is None or (p.integer_value is None and id(p) not in trusted)
            for p in node.context.predicates)
        status = ('inactive' if inactive else 'unresolved_context' if unknown else
                  'conditional' if conditional else 'bound')
        bindings.append(IssuerBinding(node.source, node.occurrence,
            None if unknown else issuer, context_reference(node.occurrence), status))

        classification = node.domain_fact.classification if node.domain_fact is not None else None
        for _, child in node.children:
            child_issuer, child_trusted = issuer, trusted
            child_conditional = conditional
            if classification is not None and not unknown and not inactive:
                additions = child.context.predicates[len(node.context.predicates):]
                if classification in ('uniform', 'participant_partition'):
                    child_trusted = trusted | frozenset(id(p) for p in additions)
                else:
                    child_conditional = True
                changes_threads = (node.execution_condition is None or
                                   'thread' in node.execution_condition.coordinate_kinds)
                if (classification != 'uniform' and changes_threads and child.status not in ('inactive', 'unknown_context')
                        and not child.context.empty):
                    child_issuer = 'issuer:' + '.'.join(map(str, child.occurrence))
                    scopes.append(IssuerScope(child_issuer,
                        'thread_subset' if classification == 'participant_partition' else 'conditional',
                        issuer, child.source, child.occurrence, context_reference(child.occurrence)))
            visit(child, child_issuer, child_trusted, child_conditional, unknown)

    visit(root, scopes[0].scope_id)
    return IssuerAnalysis(tuple(scopes), tuple(bindings))


def issuer_report(analysis):
    """Pure JSON-compatible projection; contextual domains are referenced once."""
    return {
        'scopes': [dict(scope_id=s.scope_id, kind=s.kind, parent_ref=s.parent_ref,
                       source=s.source.node_id, occurrence=list(s.occurrence), context_ref=s.context_ref)
                   for s in analysis.scopes],
        'bindings': [dict(source=b.source.node_id, occurrence=list(b.occurrence),
                          issuer_ref=b.issuer_ref, context_ref=b.context_ref, status=b.status)
                     for b in analysis.bindings],
    }
