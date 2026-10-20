"""One recursive prefix fold; consumers own events, channels and lifetimes."""


def fold_occurrences(root, *, qualify, local, counts, offset, loop_gap):
    """Return source rows and counting terms without expanding repetitions.

    local(node, domain) returns ordered local rows/terms. Branch terms retain
    their original disjoint domains. The callbacks, not this fold, decide which
    events advance a channel and whether a channel resets at an epoch.
    """
    def walk(node):
        domain = qualify(node.domain)
        if domain.empty:
            return [], []
        rows, terms = local(node, domain)
        children = [walk(child) for _, child in node.children]
        if node.kind == 'branch':
            for child_rows, child_terms in children:
                rows.extend(child_rows)
                terms.extend(child_terms)
        elif node.kind == 'loop':
            axes = tuple(a for _, child in node.children for a in child.domain.axes
                         if a.source == node.source and a.execution == 'temporal')
            axes = tuple({id(a): a for a in axes}.values())
            if axes:
                if len(axes) != 1 or len(children) != 1:
                    loop_gap(node.source)
                else:
                    child_rows, child_terms = children[0]
                    rows.extend(offset(child_rows, counts(child_terms, domain.axes, axes[0])))
                    terms.extend(child_terms)
            else:
                for child_rows, child_terms in children:
                    rows.extend(offset(child_rows, counts(terms, domain.axes)))
                    terms.extend(child_terms)
        else:
            for child_rows, child_terms in children:
                rows.extend(offset(child_rows, counts(terms, domain.axes)))
                terms.extend(child_terms)
        return rows, terms

    return walk(root)
