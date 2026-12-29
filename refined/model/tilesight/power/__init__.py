"""Power and power-capped DVFS model.

    activity_from_result(result, program)  event counts of a launch in the power model's classes
    PowerModel.load("h200_sxm" | "b6000" | "mi210")  power P(f_t, f_eff, activity) fitted from microbenchmarks
    predict(program, arch)                 clock and time of back-to-back launches under the power cap
    predict_run(program, arch, launches)   the same for a short run that starts from idle (window.py)
"""
from .activity import EVENT_CLASSES, EVENT_SETS, Activity, activity_from_result
from .model import ClockSolution, PowerBreakdown, PowerModel, VFCurve, board_model
from .dvfs import DVFSPrediction, analyze_at_clock, predict
from .window import RunPrediction, launch_times, predict_run, run_times

__all__ = ["Activity", "ClockSolution", "DVFSPrediction", "EVENT_CLASSES", "EVENT_SETS", "PowerBreakdown",
           "PowerModel", "RunPrediction", "VFCurve", "activity_from_result", "analyze_at_clock", "board_model",
           "launch_times", "predict", "predict_run", "run_times"]
