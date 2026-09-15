"""Tool fixture contracts; no GPU or upstream code execution."""
import dataclasses
import enum
import types
import unittest
from unittest.mock import patch

from tools.tileops_cases.fixture_values import bind_broadcast_plan, fixture_literal, launch_arguments, launch_buffer_copy, original_record, recipe_values, select_factory_result, validate_fixture


class FixtureValuesTests(unittest.TestCase):
    def test_broadcast_registration_keeps_upstream_key_and_rejects_collisions(self):
        @dataclasses.dataclass(frozen=True)
        class BroadcastPlan:
            shape: tuple
        spec = {'path': 'original.py', 'symbol': 'BroadcastPlan',
                'fields': {'shape': [8, 128]}, 'tuple_fields': ['shape']}
        token = object()
        seen = []
        def register(plan):
            seen.append(plan)
            return token
        def resolve(ref):
            return register if ref['symbol'] == 'register_broadcast_plan' else BroadcastPlan
        with patch('tools.tileops_cases.core.resolve_symbol', side_effect=resolve):
            self.assertIs(bind_broadcast_plan({'N': 1024}, spec)['plan_name'], token)
        self.assertEqual(seen, [BroadcastPlan((8, 128))])
        for arguments, parameter in (({'plan_name': 'bad'}, 'op_name'), ({}, 'plan_name')):
            with self.assertRaisesRegex(ValueError, 'overwrite'):
                bind_broadcast_plan(arguments, spec, parameter)
        with patch('tools.tileops_cases.core.resolve_symbol', return_value=BroadcastPlan), \
             patch('tools.tileops_cases.fixture_values.original_record', return_value=object()):
            with self.assertRaisesRegex(TypeError, 'original BroadcastPlan'):
                bind_broadcast_plan({}, spec)

    def test_integer_recipe_and_range(self):
        spec = {'shape': [4], 'dtype': 'uint8', 'recipe': 'arange', 'start': 0, 'step': 1, 'modulo': 2}
        validate_fixture(spec)
        self.assertEqual(list(recipe_values(spec)), [0, 1, 0, 1])
        with self.assertRaisesRegex(ValueError, 'dtype range'):
            validate_fixture({**spec, 'modulo': 257})
        with self.assertRaisesRegex(ValueError, 'explicit deterministic'):
            validate_fixture({**spec, 'recipe': 'normal'})

    def test_values_shape_and_finiteness(self):
        spec = {'shape': [3], 'dtype': 'int32', 'recipe': 'values', 'values': [0, 8192, 16384]}
        validate_fixture(spec)
        self.assertEqual(list(recipe_values(spec)), spec['values'])
        with self.assertRaisesRegex(ValueError, 'full tensor shape'):
            validate_fixture({**spec, 'values': [1]})
        with self.assertRaisesRegex(ValueError, 'finite'):
            validate_fixture({**spec, 'values': [0, float('inf'), 1]})

    def test_explicit_scalar_between_buffers_and_automatic_output(self):
        class Parameter:
            def __init__(self, name):
                self.name = name
        a, n, y, b = [Parameter(x) for x in ('a', 'length', 'y', 'b')]
        prim = types.SimpleNamespace(params=[a, n, y, b], buffer_map={a: object(), y: object(), b: object()})
        self.assertEqual(launch_arguments({'runtime_scalars': {'length': 8192}}, prim, [2], ['A', 'B']), ('A', 8192, 'B'))
        with self.assertRaisesRegex(ValueError, 'missing explicit runtime scalar'):
            launch_arguments({}, prim, [2], ['A', 'B'])
        with self.assertRaisesRegex(ValueError, 'extra scalar'):
            launch_arguments({'runtime_scalars': {'length': 8192, 'free_shape': 4}}, prim, [2], ['A', 'B'])

    def test_no_scalar_abi_preserves_old_arguments(self):
        a, b, y = object(), object(), object()
        prim = types.SimpleNamespace(params=[a, b, y], buffer_map={a: None, b: None, y: None})
        self.assertEqual(launch_arguments({}, prim, [2], ['A', 'B']), ('A', 'B'))
        self.assertEqual(launch_arguments({}, prim, [], ['A', 'B', 'explicit_output']), ('A', 'B', 'explicit_output'))

    def test_original_record_only_and_tuple_fields(self):
        @dataclasses.dataclass(frozen=True)
        class Record:
            shape: tuple
        spec = {'path': 'original.py', 'symbol': 'Record', 'fields': {'shape': [2, 3]}, 'tuple_fields': ['shape']}
        with patch('tools.tileops_cases.core.resolve_symbol', return_value=Record):
            self.assertEqual(original_record(spec), Record((2, 3)))
        with patch('tools.tileops_cases.core.resolve_symbol', return_value=types.SimpleNamespace):
            with self.assertRaisesRegex(TypeError, 'dataclass or NamedTuple'):
                original_record(spec)

    def test_original_enum_identity_and_wrong_type(self):
        class Major(enum.Enum):
            K = 'k'
        spec = {'enum': {'path': 'original.py', 'symbol': 'Major', 'member': 'K'}}
        with patch('tools.tileops_cases.core.resolve_symbol', return_value=Major):
            self.assertIs(fixture_literal(spec), Major.K)
            with self.assertRaises(KeyError):
                fixture_literal({'enum': {**spec['enum'], 'member': 'unknown'}})
        with patch('tools.tileops_cases.core.resolve_symbol', return_value=str):
            with self.assertRaisesRegex(TypeError, 'Enum class'):
                fixture_literal(spec)

    def test_tuple_selection_is_explicit_and_checked(self):
        leaf = object()
        self.assertIs(select_factory_result(((0, leaf), 64), [0, 1]), leaf)
        for indices in ([0, 3], [-1], [True], ['forward']):
            with self.assertRaises(ValueError):
                select_factory_result(((0, leaf), 64), indices)
        with self.assertRaises(ValueError):
            select_factory_result(leaf, [0])

    def test_mutated_inputs_warmup_and_capture_start_pristine(self):
        class Buffer:
            def __init__(self, value):
                self.value = value
            def clone(self):
                return Buffer(self.value)
        base = (Buffer(7), Buffer(2))
        case = {'requires_reset_before_each_launch': True}
        observed = []
        for _ in range(5):
            call = launch_buffer_copy(case, base)
            observed.append(call[0].value)
            call[0].value += 99
        capture = launch_buffer_copy(case, base)
        self.assertEqual(observed, [7] * 5)
        self.assertEqual([b.value for b in base], [7, 2])
        self.assertEqual([b.value for b in capture], [7, 2])
        self.assertIs(launch_buffer_copy({}, base)[0], base[0])


if __name__ == '__main__':
    unittest.main()
