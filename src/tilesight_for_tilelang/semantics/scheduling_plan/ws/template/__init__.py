"""Shared WS ownership/repetition contracts; no production route selection."""
from .population import describe_population
from .repetition import plan_repetition, bind_repetition

__all__ = ['describe_population', 'plan_repetition', 'bind_repetition']
