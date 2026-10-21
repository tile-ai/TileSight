"""Concrete consumer inputs, independent of report status and diagnostic lists."""
from .semantics.contracts import Program, EmittedProgram


def model_inputs_available(profile):
    if profile.tilesight is None:
        return False
    if profile.emitted is not None:
        return isinstance(profile.emitted, EmittedProgram) and profile.emitted.program is not None
    return isinstance(profile.program, Program) and profile.capture is not None


def joint_inputs_available(profile):
    return (model_inputs_available(profile) and profile.estimate is not None
            and isinstance(profile.program, Program) and profile.capture is not None)


def source_coverage(profile):
    """Qualification of predictions, never scheduling eligibility."""
    reasons = list(getattr(profile.program, 'source_limitations', ()))
    emitted = profile.emitted
    assessed = (isinstance(profile.program, Program)
                and isinstance(emitted, EmittedProgram) and emitted.protocol is not None
                and emitted.ordinary is not None and emitted.operand_bindings is not None)
    if isinstance(emitted, EmittedProgram):
        reasons.extend(emitted.source_limitations)
        for component in (emitted.ordinary, emitted.operand_bindings):
            if component is not None:
                reasons.extend(component.gaps)
    complete = False if reasons else (True if assessed else None)
    return {'source_semantics_complete': complete,
            'prediction_basis': 'represented_program' if profile.program is not None else None,
            'limitations': list(dict.fromkeys(reasons))}
