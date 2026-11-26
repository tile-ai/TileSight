"""Typed input slots for rebinding quantities, without rediscovering work rules."""
from ..extraction import key


class FormulaInputs:
    def __init__(self, t):
        self.t, self.inputs = t, []

    def add(self, operand, field, value, index=None):
        if value is None or not hasattr(value, 'dtype'):
            return
        self.inputs.append(dict(operand_ref=operand.operand_id, expression_ref=operand.expr_ref,
            field=field, index=index, source_value=value,
            slot=self.t.Var('work_input_' + str(len(self.inputs)), str(value.dtype))))

    def freeze(self, value):
        if value is None:
            return dict(expression=None, inputs=())
        by_key = {}
        for row in self.inputs:
            by_key.setdefault(key(row['source_value']), []).append(row)
        used = []
        def substitute(node):
            rows = by_key.get(key(node), ())
            if not rows:
                return None
            # A shared native node can originate from multiple operand slots.
            # Keep the complete alias set; S6 must prove their rebound equality.
            row = dict(rows[0], aliases=tuple(rows[1:]))
            used.append(row)
            return row['slot']
        template = self.t.stmt_functor.ir_transform(self.t.Evaluate(value), substitute, None).value
        return dict(expression=template, inputs=tuple({key(r['slot']):r for r in used}.values()))
