"""Read iteration-choice evidence without binding execution coordinates."""


def iteration_choices(records):
    choices, conflicts = {}, set()
    pending = list(records)
    while pending:
        record = pending.pop()
        for axis, value in record.get('selection_bindings', {}).items():
            if axis in choices and choices[axis] != value:
                conflicts.add(axis)
            choices[axis] = value
        pending.extend(record.get('terms', ()))
        if record.get('prior_selection'):
            pending.append(record['prior_selection'])
    return choices, conflicts
