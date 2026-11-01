"""Select prepared WS loop domains using historical coordinate identities."""


def select_domain(facts, scope, source, overrides, fixed_coordinates, definitions, symbols, index):
    matches=[]
    history=dict(overrides)
    for fact in facts:
        if fact.query_index is not index or fact.ws_scope != scope or fact.loop_source != source:
            continue
        for identity, expected in fact.outer_coordinates:
            definition=definitions.get(identity)
            if definition is None or definition.kind!='coordinate':
                break
            variable=symbols[definition.symbol_id].variable
            current=history.get(identity)
            if current is None:
                value=fixed_coordinates.get(variable)
                current=int(value) if value is not None else None
            if current!=expected:
                break
        else:
            matches.append(fact)
    if not matches:
        return None
    # Duplicate identical records are harmless; conflicting ones are not used.
    if len({(f.minimum,f.extent) for f in matches})!=1:
        return None
    result=matches[0]
    return result if result.extent>=0 else None
