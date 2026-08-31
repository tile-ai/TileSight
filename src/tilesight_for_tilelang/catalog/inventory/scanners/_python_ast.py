"""Small, bounded Python-AST binding helpers shared by Stage B scanners."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..registry import InventoryContext


def adapter_module_name(context: InventoryContext, source: Path) -> str:
    relative = source.resolve().relative_to(
        context.adapter_source_package_root.parent.resolve()
    )
    parts = list(relative.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def test_module_name(context: InventoryContext, source: Path) -> str:
    relative = source.resolve().relative_to(context.adapter_repository_root.resolve())
    parts = list(relative.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _relative_module(
    current_module: str,
    level: int,
    module: str | None,
    *,
    is_package: bool,
) -> str:
    module_parts = current_module.split(".")
    if level:
        package_parts = module_parts if is_package else module_parts[:-1]
        parents = level - 1
        if parents > len(package_parts):
            raise ValueError(
                f"relative import level {level} escapes module {current_module!r}"
            )
        parts = package_parts[: len(package_parts) - parents]
    else:
        parts = []
    if module:
        parts.extend(module.split("."))
    return ".".join(parts)


def dotted_expression(node: ast.expr) -> tuple[str, tuple[str, ...]] | None:
    attributes: list[str] = []
    current = node
    while type(current) is ast.Attribute:
        attributes.append(current.attr)
        current = current.value
    if type(current) is not ast.Name:
        return None
    return current.id, tuple(reversed(attributes))


@dataclass(frozen=True)
class ModuleBindings:
    module_name: str
    names: dict[str, str]

    @classmethod
    def from_tree(
        cls, module_name: str, tree: ast.Module, *, is_package: bool = False
    ) -> ModuleBindings:
        names: dict[str, str] = {}
        for statement in tree.body:
            if type(statement) is ast.Import:
                for alias in statement.names:
                    if alias.asname:
                        names[alias.asname] = alias.name
                    else:
                        root = alias.name.split(".", 1)[0]
                        names[root] = root
            elif type(statement) is ast.ImportFrom:
                imported_module = _relative_module(
                    module_name,
                    statement.level,
                    statement.module,
                    is_package=is_package,
                )
                for alias in statement.names:
                    if alias.name == "*":
                        continue
                    names[alias.asname or alias.name] = (
                        f"{imported_module}.{alias.name}"
                    )
            elif type(statement) in {
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
            }:
                names[statement.name] = f"{module_name}.{statement.name}"
        return cls(module_name, names)

    def resolve(self, node: ast.expr) -> str | None:
        dotted = dotted_expression(node)
        if dotted is None:
            return None
        root, attributes = dotted
        base = self.names.get(root)
        if base is None:
            base = f"{self.module_name}.{root}"
        return ".".join((base, *attributes))


BindingKind = Literal[
    "assignment",
    "definition",
    "import",
    "parameter",
    "unbound_local",
]


@dataclass(frozen=True)
class LexicalBinding:
    """One statically visible Python name binding inside one lexical scope."""

    name: str
    kind: BindingKind
    symbol: str | None
    node: ast.AST
    value: ast.expr | None = None


@dataclass(frozen=True)
class ExpressionProvenance:
    """Bounded alternatives for one expression without evaluating Python."""

    bindings: tuple[LexicalBinding, ...]
    symbols: tuple[str, ...]
    complete: bool


@dataclass(frozen=True)
class _SubscriptWrite:
    """One bounded write through a container subscript."""

    container: ast.expr
    index: ast.expr
    node: ast.AST
    value: ast.expr | None
    scope: _LexicalScope


@dataclass(frozen=True)
class _MustDefinitionFrontier:
    """Recursive exhaustive-control frontier proving an overwrite on every exit."""

    control_id: int
    branches: tuple[
        tuple[str, LexicalBinding | _SubscriptWrite | _MustDefinitionFrontier],
        ...,
    ]


@dataclass
class _LexicalScope:
    node: ast.AST
    parent: _LexicalScope | None
    kind: str
    qualified_name: str
    bindings: dict[str, list[LexicalBinding]]
    global_names: set[str]
    nonlocal_names: set[str]


_SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_TRY_NODES = (ast.Try,)
if hasattr(ast, "TryStar"):
    _TRY_NODES += (ast.TryStar,)
_KNOWN_BUILTINS = {"__import__", "classmethod", "getattr"}


def _position(node: ast.AST) -> tuple[int, int]:
    return (getattr(node, "lineno", 0), getattr(node, "col_offset", 0))


def _scope_declarations(
    statements: list[ast.stmt],
) -> tuple[set[str], set[str]]:
    globals_: set[str] = set()
    nonlocals: set[str] = set()

    def visit(node: ast.AST) -> None:
        if type(node) is ast.Global:
            globals_.update(node.names)
            return
        if type(node) is ast.Nonlocal:
            nonlocals.update(node.names)
            return
        if type(node) in _SCOPE_NODES:
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    for statement in statements:
        visit(statement)
    return globals_, nonlocals


def _match_capture_names(pattern: ast.pattern) -> tuple[str, ...]:
    names: set[str] = set()
    for node in ast.walk(pattern):
        if type(node) in {ast.MatchAs, ast.MatchStar} and node.name is not None:
            names.add(node.name)
        elif type(node) is ast.MatchMapping and node.rest is not None:
            names.add(node.rest)
    return tuple(sorted(names))


class LexicalBindingIndex:
    """Resolve bounded direct names without flattening bindings across scopes.

    The index deliberately treats assignments as opaque.  It proves direct imports
    and definitions, while allowing scanners to report assignment aliases and
    other indirect callables as unresolved evidence.
    """

    def __init__(self, module_name: str, tree: ast.Module, *, is_package: bool = False):
        self.module_name = module_name
        self._is_package = is_package
        self._node_scopes: dict[ast.AST, _LexicalScope] = {}
        self._parents: dict[ast.AST, ast.AST] = {
            child: parent
            for parent in ast.walk(tree)
            for child in ast.iter_child_nodes(parent)
        }
        self._nodes_by_identity = {id(node): node for node in ast.walk(tree)}
        self._scope_class_owners: dict[int, str] = {}
        self._class_identity_by_node: dict[ast.ClassDef, str] = {}
        self._class_nodes_by_identity: dict[str, ast.ClassDef] = {}
        self._binding_scopes: dict[int, _LexicalScope] = {}
        self._attribute_bindings: dict[tuple[str, str], list[LexicalBinding]] = {}
        self._projected_attribute_certainty: dict[int, bool] = {}
        self._external_attribute_writes: list[tuple[ast.Attribute, LexicalBinding]] = []
        self._subscript_writes: list[_SubscriptWrite] = []
        self._module_scope = _LexicalScope(
            tree, None, "module", module_name, {}, set(), set()
        )
        self._scopes = [self._module_scope]
        self._build(tree)
        self._scope_exit_nodes: dict[int, ast.Pass] = {}
        for scope in self._scopes:
            marker = ast.Pass(
                lineno=getattr(scope.node, "end_lineno", 0) + 1,
                col_offset=0,
            )
            self._scope_exit_nodes[id(scope)] = marker
            self._node_scopes[marker] = scope
            self._parents[marker] = scope.node
        self._index_class_object_attribute_writes()

    def _add(
        self,
        scope: _LexicalScope,
        name: str,
        kind: BindingKind,
        node: ast.AST,
        *,
        symbol: str | None = None,
        value: ast.expr | None = None,
    ) -> None:
        binding = LexicalBinding(name, kind, symbol, node, value)
        scope.bindings.setdefault(name, []).append(binding)
        self._binding_scopes[id(binding)] = scope
        class_owner = self._scope_class_owners.get(id(scope))
        if scope.kind == "class" and class_owner is not None:
            path = f"<class-receiver>.{name}"
            attribute_binding = LexicalBinding(path, kind, symbol, node, value)
            self._attribute_bindings.setdefault(
                (f"class:{class_owner}", path), []
            ).append(attribute_binding)
            self._binding_scopes[id(attribute_binding)] = scope

    def _bind_target(
        self,
        scope: _LexicalScope,
        target: ast.expr,
        node: ast.AST,
        value: ast.expr | None,
    ) -> None:
        if type(target) is ast.Name:
            self._add(scope, target.id, "assignment", node, value=value)
        elif type(target) is ast.Attribute:
            dotted = dotted_expression(target)
            if dotted is not None:
                root, attributes = dotted
                class_owner = self._scope_class_owners.get(id(scope))
                if root in {"self", "cls"} and class_owner is not None:
                    anchor = f"class:{class_owner}"
                    receiver = (
                        "<instance-receiver>" if root == "self" else "<class-receiver>"
                    )
                    path = ".".join((receiver, *attributes))
                else:
                    anchor = f"scope:{scope.qualified_name}"
                    path = ".".join((root, *attributes))
                binding = LexicalBinding(path, "assignment", None, node, value)
                self._attribute_bindings.setdefault((anchor, path), []).append(binding)
                self._binding_scopes[id(binding)] = scope
                self._external_attribute_writes.append((target, binding))
        elif type(target) in {ast.Tuple, ast.List}:
            for item in target.elts:
                self._bind_target(scope, item, node, None)
        elif type(target) is ast.Starred:
            self._bind_target(scope, target.value, node, None)
        elif type(target) is ast.Subscript:
            self._subscript_writes.append(
                _SubscriptWrite(target.value, target.slice, node, value, scope)
            )

    def _index_class_object_attribute_writes(self) -> None:
        """Project external Class/Alias attribute writes onto class identity."""

        for target, binding in self._external_attribute_writes:
            dotted = dotted_expression(target)
            if dotted is None or not dotted[1]:
                continue
            root_expression: ast.expr = target
            attributes: list[str] = []
            while type(root_expression) is ast.Attribute:
                attributes.append(root_expression.attr)
                root_expression = root_expression.value
            class_path = ".".join(("<class-receiver>", *reversed(attributes)))
            for class_node, certain in self._class_definition_candidate_certainties(
                root_expression,
                binding.node,
            ).items():
                class_identity = self._class_identity_by_node.get(class_node)
                if class_identity is None:
                    continue
                projected = LexicalBinding(
                    class_path,
                    binding.kind,
                    binding.symbol,
                    binding.node,
                    binding.value,
                )
                bucket = self._attribute_bindings.setdefault(
                    (f"class:{class_identity}", class_path),
                    [],
                )
                bucket.append(projected)
                self._binding_scopes[id(projected)] = self._binding_scopes[id(binding)]
                self._projected_attribute_certainty[id(projected)] = certain

    def _bind_arguments(self, scope: _LexicalScope, node: ast.arguments) -> None:
        arguments = (*node.posonlyargs, *node.args, *node.kwonlyargs)
        for argument in arguments:
            self._add(scope, argument.arg, "parameter", argument)
        if node.vararg is not None:
            self._add(scope, node.vararg.arg, "parameter", node.vararg)
        if node.kwarg is not None:
            self._add(scope, node.kwarg.arg, "parameter", node.kwarg)

    def _build(self, tree: ast.Module) -> None:
        index = self

        class Builder(ast.NodeVisitor):
            def __init__(self) -> None:
                self.scope = index._module_scope
                self.class_owners: list[str] = []

            def generic_visit(self, node: ast.AST) -> None:
                index._node_scopes[node] = self.scope
                super().generic_visit(node)

            def visit_Import(self, node: ast.Import) -> None:
                index._node_scopes[node] = self.scope
                for alias in node.names:
                    name = alias.asname or alias.name.split(".", 1)[0]
                    symbol = alias.name if alias.asname else name
                    index._add(self.scope, name, "import", node, symbol=symbol)

            def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
                index._node_scopes[node] = self.scope
                imported_module = _relative_module(
                    index.module_name,
                    node.level,
                    node.module,
                    is_package=index._is_package,
                )
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    name = alias.asname or alias.name
                    symbol = f"{imported_module}.{alias.name}"
                    index._add(self.scope, name, "import", node, symbol=symbol)

            def _visit_function(
                self, node: ast.FunctionDef | ast.AsyncFunctionDef
            ) -> None:
                index._node_scopes[node] = self.scope
                symbol = f"{self.scope.qualified_name}.{node.name}"
                index._add(self.scope, node.name, "definition", node, symbol=symbol)
                for decorator in node.decorator_list:
                    self.visit(decorator)
                for default in (*node.args.defaults, *node.args.kw_defaults):
                    if default is not None:
                        self.visit(default)
                if node.returns is not None:
                    self.visit(node.returns)
                binding_scope = self.scope
                parent = (
                    binding_scope.parent
                    if binding_scope.kind == "class"
                    else binding_scope
                )
                globals_, nonlocals = _scope_declarations(node.body)
                self.scope = _LexicalScope(
                    node,
                    parent,
                    "function",
                    symbol,
                    {},
                    globals_,
                    nonlocals,
                )
                index._scopes.append(self.scope)
                if self.class_owners:
                    index._scope_class_owners[id(self.scope)] = self.class_owners[-1]
                index._node_scopes[node] = self.scope
                index._bind_arguments(self.scope, node.args)
                for statement in node.body:
                    self.visit(statement)
                self.scope = binding_scope

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self._visit_function(node)

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
                self._visit_function(node)

            def visit_Lambda(self, node: ast.Lambda) -> None:
                index._node_scopes[node] = self.scope
                creation_scope = self.scope
                parent = (
                    creation_scope.parent
                    if creation_scope.kind == "class"
                    else creation_scope
                )
                assert parent is not None
                symbol = f"{creation_scope.qualified_name}.<lambda@{node.lineno}>"
                self.scope = _LexicalScope(
                    node, parent, "function", symbol, {}, set(), set()
                )
                index._scopes.append(self.scope)
                if self.class_owners:
                    index._scope_class_owners[id(self.scope)] = self.class_owners[-1]
                index._node_scopes[node] = self.scope
                index._bind_arguments(self.scope, node.args)
                self.visit(node.body)
                self.scope = creation_scope

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                index._node_scopes[node] = self.scope
                symbol = f"{self.scope.qualified_name}.{node.name}"
                index._add(self.scope, node.name, "definition", node, symbol=symbol)
                for decorator in node.decorator_list:
                    self.visit(decorator)
                for base in node.bases:
                    self.visit(base)
                for keyword in node.keywords:
                    self.visit(keyword.value)
                parent = self.scope
                globals_, nonlocals = _scope_declarations(node.body)
                self.scope = _LexicalScope(
                    node,
                    parent,
                    "class",
                    symbol,
                    {},
                    globals_,
                    nonlocals,
                )
                index._scopes.append(self.scope)
                class_identity = f"{symbol}@{node.lineno}:{node.col_offset}"
                self.class_owners.append(class_identity)
                index._scope_class_owners[id(self.scope)] = class_identity
                index._class_identity_by_node[node] = class_identity
                index._class_nodes_by_identity[class_identity] = node
                index._node_scopes[node] = self.scope
                for statement in node.body:
                    self.visit(statement)
                self.class_owners.pop()
                self.scope = parent

            def _visit_comprehension(
                self,
                node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
                result_nodes: tuple[ast.expr, ...],
            ) -> None:
                index._node_scopes[node] = self.scope
                if not node.generators:
                    for result_node in result_nodes:
                        self.visit(result_node)
                    return
                self.visit(node.generators[0].iter)
                creation_scope = self.scope
                parent = (
                    creation_scope.parent
                    if creation_scope.kind == "class"
                    else creation_scope
                )
                assert parent is not None
                symbol = (
                    f"{creation_scope.qualified_name}.<comprehension@{node.lineno}>"
                )
                self.scope = _LexicalScope(
                    node,
                    parent,
                    "comprehension",
                    symbol,
                    {},
                    set(),
                    set(),
                )
                index._scopes.append(self.scope)
                if self.class_owners:
                    index._scope_class_owners[id(self.scope)] = self.class_owners[-1]
                for position, generator in enumerate(node.generators):
                    index._node_scopes[generator] = self.scope
                    if position:
                        self.visit(generator.iter)
                    index._bind_target(
                        self.scope, generator.target, generator.target, None
                    )
                    self.visit(generator.target)
                    for condition in generator.ifs:
                        self.visit(condition)
                for result_node in result_nodes:
                    self.visit(result_node)
                self.scope = creation_scope

            def visit_ListComp(self, node: ast.ListComp) -> None:
                self._visit_comprehension(node, (node.elt,))

            def visit_SetComp(self, node: ast.SetComp) -> None:
                self._visit_comprehension(node, (node.elt,))

            def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
                self._visit_comprehension(node, (node.elt,))

            def visit_DictComp(self, node: ast.DictComp) -> None:
                self._visit_comprehension(node, (node.key, node.value))

            def visit_Assign(self, node: ast.Assign) -> None:
                index._node_scopes[node] = self.scope
                self.visit(node.value)
                for target in node.targets:
                    index._bind_target(self.scope, target, node, node.value)
                    self.visit(target)

            def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
                index._node_scopes[node] = self.scope
                self.visit(node.annotation)
                if node.value is not None:
                    self.visit(node.value)
                index._bind_target(self.scope, node.target, node, node.value)
                self.visit(node.target)

            def visit_AugAssign(self, node: ast.AugAssign) -> None:
                index._node_scopes[node] = self.scope
                self.visit(node.value)
                index._bind_target(self.scope, node.target, node, None)
                self.visit(node.target)

            def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
                index._node_scopes[node] = self.scope
                self.visit(node.value)
                binding_scope = self.scope
                while binding_scope.kind == "comprehension":
                    assert binding_scope.parent is not None
                    binding_scope = binding_scope.parent
                index._bind_target(binding_scope, node.target, node, node.value)
                self.visit(node.target)

            def visit_Delete(self, node: ast.Delete) -> None:
                index._node_scopes[node] = self.scope
                for target in node.targets:
                    index._bind_target(self.scope, target, node, None)
                    self.visit(target)

            def visit_Match(self, node: ast.Match) -> None:
                index._node_scopes[node] = self.scope
                self.visit(node.subject)
                for case in node.cases:
                    index._node_scopes[case] = self.scope
                    for name in _match_capture_names(case.pattern):
                        index._add(
                            self.scope,
                            name,
                            "assignment",
                            case.pattern,
                        )
                    self.visit(case.pattern)
                    if case.guard is not None:
                        self.visit(case.guard)
                    for statement in case.body:
                        self.visit(statement)

            def visit_For(self, node: ast.For) -> None:
                index._node_scopes[node] = self.scope
                self.visit(node.iter)
                # The target is assigned only when an iteration starts.  Keep
                # it in the loop-body control region so a zero-trip loop does
                # not kill the predecessor reaching definition.
                index._bind_target(self.scope, node.target, node.target, None)
                self.visit(node.target)
                for child in (*node.body, *node.orelse):
                    self.visit(child)

            visit_AsyncFor = visit_For

            def visit_With(self, node: ast.With) -> None:
                index._node_scopes[node] = self.scope
                for item in node.items:
                    self.visit(item.context_expr)
                    if item.optional_vars is not None:
                        index._bind_target(self.scope, item.optional_vars, node, None)
                        self.visit(item.optional_vars)
                for child in node.body:
                    self.visit(child)

            visit_AsyncWith = visit_With

            def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
                index._node_scopes[node] = self.scope
                if node.type is not None:
                    self.visit(node.type)
                if node.name:
                    index._add(self.scope, node.name, "assignment", node)
                for child in node.body:
                    self.visit(child)

        Builder().visit(tree)
        for scope in self._scopes:
            for bindings in scope.bindings.values():
                bindings.sort(key=lambda item: _position(item.node))
        for bindings in self._attribute_bindings.values():
            bindings.sort(key=lambda item: _position(item.node))

    def scope_for(self, node: ast.AST) -> _LexicalScope:
        return self._node_scopes.get(node, self._module_scope)

    def owner_symbol(self, node: ast.AST) -> str | None:
        """Return the innermost function/lambda symbol containing *node*."""

        scope: _LexicalScope | None = self.scope_for(node)
        while scope is not None:
            if scope.kind == "function":
                return scope.qualified_name
            scope = scope.parent
        return None

    def bindings_for_name(
        self,
        name: str,
        node: ast.AST,
    ) -> tuple[LexicalBinding, ...]:
        """Return every conservatively reachable binding at one name use.

        Source order alone cannot choose between writes in mutually exclusive
        control regions.  A later binding only discards earlier candidates when
        it dominates the use; otherwise all compatible writes since the last
        dominating binding remain possible.  This keeps ``if/else`` branch
        order from changing inventory evidence.
        """

        scope: _LexicalScope | None = self.scope_for(node)
        use_position = _position(node)
        while scope is not None:
            bindings = scope.bindings.get(name, ())
            if bindings:
                reaching = self._reaching_bindings(bindings, node, scope)
                if reaching:
                    return reaching
            if name in scope.global_names:
                scope = self._module_scope
                continue
            if name in scope.nonlocal_names:
                scope = scope.parent
                while scope is not None and scope.kind != "function":
                    scope = scope.parent
                continue
            if bindings and scope.kind in {"function", "comprehension"}:
                later_assignment = next(
                    (
                        item
                        for item in bindings
                        if item.kind == "assignment" and item.value is not None
                    ),
                    None,
                )
                later_symbol = next(
                    (
                        item.symbol
                        for item in bindings
                        if item.kind in {"import", "definition"}
                        and item.symbol is not None
                    ),
                    None,
                )
                if later_symbol is None and later_assignment is not None:
                    later_symbol = self._assignment_target_symbol(
                        later_assignment, excluding_name=name
                    )
                parent = scope.parent
                while later_symbol is None and parent is not None:
                    parent_bindings = parent.bindings.get(name, ())
                    parent_prior = [
                        item
                        for item in parent_bindings
                        if _position(item.node) <= use_position
                    ]
                    if parent_prior:
                        candidate = parent_prior[-1]
                        if candidate.kind in {"import", "definition"}:
                            later_symbol = candidate.symbol
                        break
                    parent = parent.parent
                return (
                    LexicalBinding(
                        name,
                        "unbound_local",
                        later_symbol,
                        node,
                        later_assignment.value
                        if later_assignment is not None
                        else None,
                    ),
                )
            scope = scope.parent
        return ()

    def _reaching_bindings(
        self,
        bindings: tuple[LexicalBinding, ...] | list[LexicalBinding],
        use_node: ast.AST,
        scope: _LexicalScope,
    ) -> tuple[LexicalBinding, ...]:
        """Return conservative same-scope reaching definitions at one use."""

        use_position = _position(use_node)
        normal = [
            item
            for item in bindings
            if _position(item.node) <= use_position
            and self._control_paths_compatible(item.node, use_node, scope)
        ]
        loop_carried = [
            item
            for item in bindings
            if self._loop_carried_reachable(item.node, use_node, scope)
        ]
        reaching = list({id(item): item for item in (*normal, *loop_carried)}.values())
        dominators = [
            item
            for item in normal
            if self._binding_can_be_must_definition(item)
            and self._dominates(item.node, use_node, scope)
        ]
        exhaustive_frontier = self._latest_exhaustive_if_frontier(
            [item for item in bindings if self._binding_can_be_must_definition(item)],
            use_node,
            scope,
        )
        latest_dominator = dominators[-1] if dominators else None
        frontier_position = (
            self._frontier_position(exhaustive_frontier)
            if exhaustive_frontier is not None
            else None
        )
        if exhaustive_frontier and (
            latest_dominator is None
            or frontier_position is not None
            and frontier_position > _position(latest_dominator.node)
        ):
            assert frontier_position is not None
            normal_ids = {id(item) for item in normal}
            reaching = [
                item
                for item in reaching
                if id(item) in normal_ids
                and self._survives_frontier(item, exhaustive_frontier, scope)
            ]
        elif latest_dominator is not None:
            latest = latest_dominator
            normal_ids = {id(item) for item in normal}
            carried_ids = {id(item) for item in loop_carried}
            latest_runs_in_current_iteration = self._loop_carried_reachable(
                latest.node,
                use_node,
                scope,
            )
            reaching = [
                item
                for item in reaching
                if item is latest
                or (
                    id(item) in normal_ids
                    and _position(item.node) > _position(latest.node)
                )
                or (not latest_runs_in_current_iteration and id(item) in carried_ids)
            ]
        return tuple(sorted(reaching, key=lambda item: _position(item.node)))

    def _has_must_definition(
        self,
        bindings: tuple[LexicalBinding, ...] | list[LexicalBinding],
        use_node: ast.AST,
        scope: _LexicalScope,
    ) -> bool:
        normal = [
            item
            for item in bindings
            if _position(item.node) <= _position(use_node)
            and self._control_paths_compatible(item.node, use_node, scope)
        ]
        return (
            any(
                self._binding_can_be_must_definition(item)
                and self._dominates(item.node, use_node, scope)
                for item in normal
            )
            or self._latest_exhaustive_if_frontier(
                [
                    item
                    for item in bindings
                    if self._binding_can_be_must_definition(item)
                ],
                use_node,
                scope,
            )
            is not None
        )

    def _binding_can_be_must_definition(self, binding: LexicalBinding) -> bool:
        """Whether one binding is certain for the identity it was projected onto."""

        return self._projected_attribute_certainty.get(id(binding), True)

    def _frontier_bindings(
        self, frontier: _MustDefinitionFrontier
    ) -> tuple[LexicalBinding | _SubscriptWrite, ...]:
        result: list[LexicalBinding | _SubscriptWrite] = []
        for _, branch in frontier.branches:
            if type(branch) is _MustDefinitionFrontier:
                result.extend(self._frontier_bindings(branch))
            else:
                result.append(branch)
        return tuple(result)

    def _frontier_position(self, frontier: _MustDefinitionFrontier) -> tuple[int, int]:
        return max(_position(item.node) for item in self._frontier_bindings(frontier))

    def _survives_frontier(
        self,
        item: LexicalBinding | _SubscriptWrite,
        frontier: _MustDefinitionFrontier,
        scope: _LexicalScope,
    ) -> bool:
        leaves = self._frontier_bindings(frontier)
        if any(item is leaf for leaf in leaves):
            return True
        region = dict(
            self._normalized_guaranteed_path(self._control_path(item.node, scope))
        ).get(frontier.control_id)
        branch = dict(frontier.branches).get(region)
        if branch is None:
            return _position(item.node) > self._frontier_position(frontier)
        if type(branch) is _MustDefinitionFrontier:
            return self._survives_frontier(item, branch, scope)
        return _position(item.node) > _position(branch.node)

    def _latest_exhaustive_if_frontier(
        self,
        bindings: tuple[LexicalBinding | _SubscriptWrite, ...]
        | list[LexicalBinding | _SubscriptWrite],
        use_node: ast.AST,
        scope: _LexicalScope,
    ) -> _MustDefinitionFrontier | None:
        """Return the latest recursive must-definition frontier before a use.

        A direct write in both exits of an ``if`` collectively kills predecessor
        definitions after the join.  Neither branch write dominates alone, so the
        pair is represented explicitly as one frontier.  Nested exhaustive branches
        recursively summarize their exits; guaranteed ``finally`` writes normalize
        as unconditional.
        """

        use_position = _position(use_node)
        use_path = self._normalized_guaranteed_path(self._control_path(use_node, scope))
        frontiers: list[_MustDefinitionFrontier] = []
        for candidate in self._nodes_by_identity.values():
            if (
                type(candidate) is not ast.If
                or not candidate.orelse
                or _position(candidate) >= use_position
                or self._node_scopes.get(candidate) is not scope
            ):
                continue
            control_id = id(candidate)
            if any(item_id == control_id for item_id, _ in use_path):
                continue
            outer_path = self._normalized_guaranteed_path(
                self._control_path(candidate, scope)
            )
            if use_path[: len(outer_path)] != outer_path:
                continue
            frontier = self._frontier_for_if(
                candidate,
                bindings,
                use_position,
                scope,
            )
            if frontier is not None:
                frontiers.append(frontier)
        if not frontiers:
            return None
        return max(frontiers, key=self._frontier_position)

    def _frontier_for_if(
        self,
        candidate: ast.If,
        bindings: tuple[LexicalBinding | _SubscriptWrite, ...]
        | list[LexicalBinding | _SubscriptWrite],
        use_position: tuple[int, int],
        scope: _LexicalScope,
    ) -> _MustDefinitionFrontier | None:
        """Summarize one exhaustive if when both branches must define."""

        if not candidate.orelse:
            return None
        control_id = id(candidate)
        outer_path = self._normalized_guaranteed_path(
            self._control_path(candidate, scope)
        )
        branches: list[
            tuple[
                str,
                LexicalBinding | _SubscriptWrite | _MustDefinitionFrontier,
            ]
        ] = []
        for region in ("body", "orelse"):
            expected_path = (*outer_path, (control_id, region))
            direct = [
                item
                for item in bindings
                if _position(item.node) <= use_position
                and self._normalized_guaranteed_path(
                    self._control_path(item.node, scope)
                )
                == expected_path
            ]
            if direct:
                branches.append(
                    (region, max(direct, key=lambda item: _position(item.node)))
                )
                continue
            nested: list[_MustDefinitionFrontier] = []
            for nested_if in self._nodes_by_identity.values():
                if (
                    type(nested_if) is ast.If
                    and nested_if is not candidate
                    and nested_if.orelse
                    and _position(nested_if) <= use_position
                    and self._node_scopes.get(nested_if) is scope
                    and self._normalized_guaranteed_path(
                        self._control_path(nested_if, scope)
                    )
                    == expected_path
                ):
                    nested_frontier = self._frontier_for_if(
                        nested_if,
                        bindings,
                        use_position,
                        scope,
                    )
                    if nested_frontier is not None:
                        nested.append(nested_frontier)
            if not nested:
                return None
            branches.append((region, max(nested, key=self._frontier_position)))
        return _MustDefinitionFrontier(control_id, tuple(branches))

    def binding_for_name(self, name: str, node: ast.AST) -> LexicalBinding | None:
        """Return the unique reachable name binding, if source proves one."""

        bindings = self.bindings_for_name(name, node)
        return bindings[0] if len(bindings) == 1 else None

    def _name_has_must_definition(self, name: str, node: ast.AST) -> bool:
        """Whether lexical lookup proves *name* exists on every path to *node*."""

        bindings = self.bindings_for_name(name, node)
        if not bindings or any(
            id(item) not in self._binding_scopes for item in bindings
        ):
            return False
        scopes = {id(self._binding_scopes[id(item)]) for item in bindings}
        if len(scopes) != 1:
            return False
        scope = self._binding_scopes[id(bindings[0])]
        declared = scope.bindings.get(name, ())
        return bool(declared) and self._has_must_definition(declared, node, scope)

    def _attribute_candidates_complete(
        self,
        expression: ast.Attribute,
        node: ast.AST,
        candidates: tuple[LexicalBinding, ...],
    ) -> bool:
        """Conservatively prove that an attribute candidate set covers all paths."""

        if not candidates or any(
            not self._projected_attribute_certainty.get(id(item), True)
            for item in candidates
        ):
            return False
        use_scope = self.scope_for(node)
        same_scope = [
            item
            for item in candidates
            if self._binding_scopes.get(id(item)) is use_scope
        ]
        if same_scope and not self._has_must_definition(
            same_scope,
            node,
            use_scope,
        ):
            return False
        for binding in candidates:
            scope = self._binding_scopes.get(id(binding))
            if scope is None:
                return False
            if scope.kind == "class":
                siblings = [
                    item
                    for bucket in self._attribute_bindings.values()
                    for item in bucket
                    if item.name == binding.name
                    and self._binding_scopes.get(id(item)) is scope
                ]
                if not self._has_must_definition(
                    siblings,
                    self._scope_exit_nodes[id(scope)],
                    scope,
                ):
                    return False
            elif scope.kind == "function" and scope is not use_scope:
                # A sibling method write has unknown runtime invocation order.
                return False
        return True

    def _class_lineage(self, class_identity: str) -> tuple[str, ...]:
        """Return a bounded local class lineage without evaluating Python MRO."""

        result: list[str] = []
        visited: set[str] = set()

        def visit(identity: str) -> None:
            if identity in visited:
                return
            visited.add(identity)
            result.append(identity)
            class_node = self._class_nodes_by_identity.get(identity)
            if class_node is None:
                return
            for base in class_node.bases:
                for base_node in self._class_definition_candidates(base, base):
                    base_identity = self._class_identity_by_node.get(base_node)
                    if base_identity is not None:
                        visit(base_identity)

        visit(class_identity)
        return tuple(result)

    def _class_definition_candidates(
        self,
        expression: ast.expr,
        node: ast.AST,
        visited_bindings: frozenset[int] = frozenset(),
    ) -> tuple[ast.ClassDef, ...]:
        """Resolve bounded local class objects through static assignment aliases."""

        return tuple(
            sorted(
                self._class_definition_candidate_certainties(
                    expression,
                    node,
                    visited_bindings,
                ),
                key=lambda candidate: _position(candidate),
            )
        )

    def _class_definition_candidate_certainties(
        self,
        expression: ast.expr,
        node: ast.AST,
        visited_bindings: frozenset[int] = frozenset(),
    ) -> dict[ast.ClassDef, bool]:
        """Resolve local class objects and whether each target is unavoidable.

        The boolean is target-specific.  ``Alias = C if flag else D`` is a
        complete class-valued expression, but neither C nor D is the certain
        target of a later ``Alias.attr = value`` write.
        """

        if type(expression) is ast.IfExp:
            choices = (expression.body, expression.orelse)
        elif type(expression) is ast.BoolOp:
            choices = tuple(expression.values)
        else:
            choices = ()
        if choices:
            alternatives = tuple(
                self._class_definition_candidate_certainties(
                    choice,
                    choice,
                    visited_bindings,
                )
                for choice in choices
            )
            candidates = {
                candidate for alternative in alternatives for candidate in alternative
            }
            return {
                candidate: all(
                    alternative.get(candidate, False) for alternative in alternatives
                )
                for candidate in candidates
            }
        if type(expression) is not ast.Name:
            return {}
        bindings = self.bindings_for_name(expression.id, node)
        alternatives: list[dict[ast.ClassDef, bool]] = []
        for binding in bindings:
            identity = id(binding)
            if identity in visited_bindings:
                alternatives.append({})
                continue
            if binding.kind == "definition" and type(binding.node) is ast.ClassDef:
                alternatives.append({binding.node: True})
            elif binding.kind == "assignment" and binding.value is not None:
                alternatives.append(
                    self._class_definition_candidate_certainties(
                        binding.value,
                        binding.node,
                        visited_bindings | {identity},
                    )
                )
            else:
                alternatives.append({})
        if not alternatives:
            return {}
        name_is_total = self._name_has_must_definition(
            expression.id,
            node,
        )
        candidates = {
            candidate for alternative in alternatives for candidate in alternative
        }
        return {
            candidate: name_is_total
            and all(alternative.get(candidate, False) for alternative in alternatives)
            for candidate in candidates
        }

    def _receiver_bindings(
        self,
        class_identity: str,
        attributes: tuple[str, ...],
        *,
        include_instance: bool,
        use_node: ast.AST | None = None,
    ) -> tuple[LexicalBinding, ...]:
        instance_path = ".".join(("<instance-receiver>", *attributes))
        class_path = ".".join(("<class-receiver>", *attributes))
        result: list[LexicalBinding] = []
        lineage = self._class_lineage(class_identity)
        for identity in lineage:
            anchor = f"class:{identity}"
            if include_instance:
                result.extend(self._attribute_bindings.get((anchor, instance_path), ()))
            result.extend(
                item
                for item in self._attribute_bindings.get((anchor, class_path), ())
                if self._binding_scopes[id(item)].kind != "class"
            )

        if use_node is not None:
            use_scope = self.scope_for(use_node)
            same_scope = [
                item for item in result if self._binding_scopes[id(item)] is use_scope
            ]
            if self._has_must_definition(same_scope, use_node, use_scope):
                return self._reaching_bindings(same_scope, use_node, use_scope)

        # Class-body definitions follow ordinary attribute fallback: the first
        # class in the bounded local lineage with a definite member shadows base
        # members.  Conditional class-body writes remain candidates but do not
        # hide the base fallback.
        for identity in lineage:
            anchor = f"class:{identity}"
            class_scope_bindings = [
                item
                for item in self._attribute_bindings.get((anchor, class_path), ())
                if self._binding_scopes[id(item)].kind == "class"
            ]
            if not class_scope_bindings:
                continue
            class_scope = self._binding_scopes[id(class_scope_bindings[0])]
            class_exit = self._scope_exit_nodes[id(class_scope)]
            result.extend(
                self._reaching_bindings(
                    class_scope_bindings,
                    class_exit,
                    class_scope,
                )
            )
            if self._has_must_definition(
                class_scope_bindings,
                class_exit,
                class_scope,
            ):
                break
        return tuple(result)

    def bindings_for_expression(
        self, expression: ast.expr, node: ast.AST | None = None
    ) -> tuple[LexicalBinding, ...]:
        """Return bounded candidate bindings for a name or attribute expression.

        Attribute lookup is deliberately exact.  ``self.x``/``cls.x`` assignments
        are shared only inside the same lexical class owner so that constructor
        initialization can be related to a sibling method.  Assignments in the
        current execution scope obey source order; assignments from sibling
        methods are an unordered candidate set because their runtime order is not
        statically known.  Attribute evidence never makes a call direct/resolved.
        """

        use_node = expression if node is None else node
        if type(expression) is ast.Name:
            return self.bindings_for_name(expression.id, use_node)
        if type(expression) is not ast.Attribute:
            return ()
        dotted = dotted_expression(expression)
        if dotted is None:
            return ()
        root, attributes = dotted
        scope: _LexicalScope | None = self.scope_for(use_node)

        class_owner = self._scope_class_owners.get(id(scope))
        if root in {"self", "cls"} and class_owner is not None:
            anchor = f"class:{class_owner}"
            instance_path = ".".join(("<instance-receiver>", *attributes))
            class_path = ".".join(("<class-receiver>", *attributes))
            visible = self._receiver_bindings(
                class_owner,
                attributes,
                include_instance=root == "self",
                use_node=use_node,
            )
            overriding_path = instance_path if root == "self" else class_path
            same_scope_overrides = [
                item
                for item in self._attribute_bindings.get((anchor, overriding_path), ())
                if self._binding_scopes[id(item)] is scope
            ]
            reaching_overrides = self._reaching_bindings(
                same_scope_overrides,
                use_node,
                scope,
            )
            # A same-scope instance write deterministically overrides class
            # fallback for self.x.  A same-scope class write likewise determines
            # cls.x.  Without such an override, sibling methods remain unordered.
            if self._has_must_definition(
                same_scope_overrides,
                use_node,
                scope,
            ):
                return reaching_overrides
            same_scope_visible = [
                item for item in visible if self._binding_scopes[id(item)] is scope
            ]
            candidates = [
                item for item in visible if self._binding_scopes[id(item)] is not scope
            ]
            candidates.extend(
                self._reaching_bindings(same_scope_visible, use_node, scope)
            )
            return tuple(
                sorted(
                    {id(item): item for item in candidates}.values(),
                    key=lambda item: _position(item.node),
                )
            )

        root_expression: ast.expr = expression
        while type(root_expression) is ast.Attribute:
            root_expression = root_expression.value
        explicit_candidates: list[LexicalBinding] = []
        if attributes:
            for class_node in self._class_definition_candidates(
                root_expression,
                use_node,
            ):
                explicit_class = self._class_identity_by_node.get(class_node)
                if explicit_class is not None:
                    explicit_candidates.extend(
                        self._receiver_bindings(
                            explicit_class,
                            attributes,
                            include_instance=False,
                            use_node=use_node,
                        )
                    )
        path = ".".join((root, *attributes))
        candidates: list[LexicalBinding] = []
        use_scope = scope
        while scope is not None:
            bindings = self._attribute_bindings.get(
                (f"scope:{scope.qualified_name}", path), ()
            )
            if scope is use_scope:
                candidates.extend(self._reaching_bindings(bindings, use_node, scope))
            else:
                candidates.extend(bindings)
            scope = scope.parent
        if explicit_candidates:
            use_scope_bindings = [
                item
                for item in candidates
                if self._binding_scopes[id(item)] is use_scope
            ]
            if self._has_must_definition(
                use_scope_bindings,
                use_node,
                use_scope,
            ):
                candidates = list(
                    self._reaching_bindings(
                        use_scope_bindings,
                        use_node,
                        use_scope,
                    )
                )
            else:
                candidates.extend(explicit_candidates)
        return tuple(
            sorted(
                {id(item): item for item in candidates}.values(),
                key=lambda item: _position(item.node),
            )
        )

    def _control_path(
        self, node: ast.AST, scope: _LexicalScope
    ) -> tuple[tuple[int, str], ...]:
        """Return conservative lexical control regions from *scope* to *node*."""

        tokens: list[tuple[int, str]] = []
        child = node
        parent = self._parents.get(child)
        while parent is not None and child is not scope.node:
            label: str | None = None
            if type(parent) in {ast.If, ast.For, ast.AsyncFor, ast.While}:
                if child in parent.body or (
                    type(parent) in {ast.For, ast.AsyncFor} and child is parent.target
                ):
                    label = "body"
                elif child in parent.orelse:
                    label = "orelse"
            elif type(parent) in _TRY_NODES:
                if child in parent.body:
                    label = "body"
                elif child in parent.handlers:
                    label = f"handler:{parent.handlers.index(child)}"
                elif child in parent.orelse:
                    label = "orelse"
                elif child in parent.finalbody:
                    label = "finalbody"
            elif type(parent) in {ast.With, ast.AsyncWith} and child in parent.body:
                label = "body"
            elif type(parent) is ast.Match and child in parent.cases:
                label = f"case:{parent.cases.index(child)}"
            elif type(parent) is ast.IfExp:
                if child is parent.body:
                    label = "body"
                elif child is parent.orelse:
                    label = "orelse"
            elif type(parent) is ast.BoolOp and child in parent.values:
                position = parent.values.index(child)
                if position:
                    label = f"value:{position}"
            if label is not None:
                tokens.append((id(parent), label))
            child = parent
            parent = self._parents.get(child)
        return tuple(reversed(tokens))

    def _control_paths_compatible(
        self, binding_node: ast.AST, use_node: ast.AST, scope: _LexicalScope
    ) -> bool:
        binding_regions = dict(self._control_path(binding_node, scope))
        use_regions = dict(self._control_path(use_node, scope))
        for control, binding_region in binding_regions.items():
            use_region = use_regions.get(control)
            if use_region is None or use_region == binding_region:
                continue
            control_node = self._nodes_by_identity.get(control)
            if control_node is None or not self._control_region_can_reach(
                control_node,
                binding_region,
                use_region,
            ):
                return False
        return True

    @staticmethod
    def _control_region_can_reach(
        control_node: ast.AST,
        binding_region: str,
        use_region: str,
    ) -> bool:
        """Return directional intra-construct reachability between regions."""

        if type(control_node) in {ast.For, ast.AsyncFor, ast.While}:
            return binding_region == "body" and use_region == "orelse"
        if type(control_node) in _TRY_NODES:
            if use_region == "finalbody":
                return (
                    binding_region == "body"
                    or binding_region == "orelse"
                    or (binding_region.startswith("handler:"))
                )
            if use_region == "orelse":
                return binding_region == "body"
            if use_region.startswith("handler:"):
                return binding_region == "body"
        if type(control_node) is ast.BoolOp:
            if not (
                binding_region.startswith("value:") and use_region.startswith("value:")
            ):
                return False
            return int(binding_region.split(":", 1)[1]) < int(
                use_region.split(":", 1)[1]
            )
        return False

    def _loop_carried_reachable(
        self,
        binding_node: ast.AST,
        use_node: ast.AST,
        scope: _LexicalScope,
    ) -> bool:
        """Whether a write can reach a use through an earlier loop iteration."""

        binding_regions = dict(self._control_path(binding_node, scope))
        use_regions = dict(self._control_path(use_node, scope))
        return any(
            binding_region == "body"
            and use_regions.get(control) == "body"
            and type(self._nodes_by_identity.get(control))
            in {ast.For, ast.AsyncFor, ast.While}
            for control, binding_region in binding_regions.items()
        )

    def _dominates(
        self, binding_node: ast.AST, use_node: ast.AST, scope: _LexicalScope
    ) -> bool:
        binding_path = self._normalized_guaranteed_path(
            self._control_path(binding_node, scope)
        )
        use_path = self._normalized_guaranteed_path(self._control_path(use_node, scope))
        return use_path[: len(binding_path)] == binding_path

    def _normalized_guaranteed_path(
        self, path: tuple[tuple[int, str], ...]
    ) -> tuple[tuple[int, str], ...]:
        """Erase only regions that execute on every normal compound exit."""

        return tuple(
            token
            for token in path
            if not (
                token[1] == "finalbody"
                and type(self._nodes_by_identity.get(token[0])) in _TRY_NODES
            )
        )

    def binding_for_expression(
        self, expression: ast.expr, node: ast.AST | None = None
    ) -> LexicalBinding | None:
        """Return one candidate for compatibility with single-binding consumers."""

        bindings = self.bindings_for_expression(expression, node)
        return bindings[-1] if bindings else None

    def expression_candidate_symbols(
        self, expression: ast.expr, node: ast.AST | None = None
    ) -> tuple[str, ...]:
        """Return proven leaf symbols from the shared provenance result."""

        return self.expression_provenance(expression, node).symbols

    def expression_candidate_bindings(
        self, expression: ast.expr, node: ast.AST | None = None
    ) -> tuple[LexicalBinding, ...]:
        """Return concrete bindings from the shared provenance result."""

        return self.expression_provenance(expression, node).bindings

    def expression_provenance(
        self,
        expression: ast.expr,
        node: ast.AST | None = None,
    ) -> ExpressionProvenance:
        """Return concrete bindings, leaf symbols, and alternative completeness."""

        bindings, symbols, complete = self._expression_provenance(
            expression,
            expression if node is None else node,
            frozenset(),
        )
        return ExpressionProvenance(
            tuple(
                sorted(
                    bindings.values(),
                    key=lambda item: (*_position(item.node), item.name, item.kind),
                )
            ),
            tuple(sorted(symbols)),
            complete,
        )

    def _expression_provenance(
        self,
        expression: ast.expr,
        node: ast.AST,
        visited_bindings: frozenset[int],
    ) -> tuple[dict[int, LexicalBinding], set[str], bool]:
        if type(expression) is ast.IfExp:
            choices = (expression.body, expression.orelse)
        elif type(expression) is ast.BoolOp:
            choices = tuple(expression.values)
        else:
            choices = ()
        if choices:
            all_bindings: dict[int, LexicalBinding] = {}
            all_symbols: set[str] = set()
            complete = True
            for choice in choices:
                branch_bindings, branch_symbols, branch_complete = (
                    self._expression_provenance(
                        choice,
                        choice,
                        visited_bindings,
                    )
                )
                all_bindings.update(branch_bindings)
                all_symbols.update(branch_symbols)
                complete = complete and branch_complete
            return all_bindings, all_symbols, complete

        if type(expression) is ast.Subscript:
            container_bindings, elements, projection_complete = (
                self._project_subscript_elements(
                    expression.value,
                    expression.slice,
                    node,
                    visited_bindings,
                )
            )
            all_bindings = dict(container_bindings)
            all_symbols: set[str] = set()
            complete = projection_complete
            for element in elements:
                element_bindings, element_symbols, element_complete = (
                    self._expression_provenance(
                        element,
                        element,
                        visited_bindings,
                    )
                )
                all_bindings.update(element_bindings)
                all_symbols.update(element_symbols)
                complete = complete and element_complete
            return all_bindings, all_symbols, complete

        candidates = self.bindings_for_expression(expression, node)
        if candidates:
            all_bindings = {}
            all_symbols = set()
            if type(expression) is ast.Name:
                complete = self._name_has_must_definition(expression.id, node)
            elif type(expression) is ast.Attribute:
                complete = self._attribute_candidates_complete(
                    expression,
                    node,
                    candidates,
                )
            else:
                complete = True
            for binding in candidates:
                identity = id(binding)
                all_bindings[identity] = binding
                if identity in visited_bindings:
                    complete = False
                    continue
                if binding.kind in {"definition", "import"}:
                    if binding.symbol is None:
                        complete = False
                    else:
                        all_symbols.add(binding.symbol)
                    continue
                if binding.kind == "assignment" and binding.value is not None:
                    nested_bindings, nested_symbols, nested_complete = (
                        self._expression_provenance(
                            binding.value,
                            binding.node,
                            visited_bindings | {identity},
                        )
                    )
                    all_bindings.update(nested_bindings)
                    all_symbols.update(nested_symbols)
                    complete = complete and nested_complete
                    continue
                complete = False
            return all_bindings, all_symbols, complete

        if type(expression) is ast.Attribute:
            root_expression: ast.expr = expression
            attributes: list[str] = []
            while type(root_expression) is ast.Attribute:
                attributes.append(root_expression.attr)
                root_expression = root_expression.value
            root_bindings, root_symbols, root_complete = self._expression_provenance(
                root_expression,
                node,
                visited_bindings,
            )
            suffix = ".".join(reversed(attributes))
            return (
                root_bindings,
                {f"{symbol}.{suffix}" for symbol in root_symbols},
                root_complete,
            )

        direct = self.resolve(expression)
        if direct is not None:
            return {}, {direct}, True
        return {}, set(), False

    def _project_subscript_elements(
        self,
        container: ast.expr,
        index: ast.expr,
        node: ast.AST,
        visited_bindings: frozenset[int],
    ) -> tuple[dict[int, LexicalBinding], tuple[ast.expr, ...], bool]:
        """Project bounded literal-container elements selected by a subscript."""

        bindings, elements, complete = self._project_base_subscript_elements(
            container,
            index,
            node,
            visited_bindings,
        )
        return self._apply_subscript_writes(
            container,
            index,
            node,
            bindings,
            elements,
            complete,
            visited_bindings,
        )

    def _project_base_subscript_elements(
        self,
        container: ast.expr,
        index: ast.expr,
        node: ast.AST,
        visited_bindings: frozenset[int],
    ) -> tuple[dict[int, LexicalBinding], tuple[ast.expr, ...], bool]:
        if type(container) is ast.IfExp:
            choices = (container.body, container.orelse)
        elif type(container) is ast.BoolOp:
            choices = tuple(container.values)
        else:
            choices = ()
        if choices:
            all_bindings: dict[int, LexicalBinding] = {}
            all_elements: list[ast.expr] = []
            complete = True
            for choice in choices:
                choice_bindings, choice_elements, choice_complete = (
                    self._project_subscript_elements(
                        choice,
                        index,
                        choice,
                        visited_bindings,
                    )
                )
                all_bindings.update(choice_bindings)
                all_elements.extend(choice_elements)
                complete = complete and choice_complete
            return all_bindings, tuple(all_elements), complete

        if type(container) is ast.Subscript:
            nested_bindings, nested_containers, nested_complete = (
                self._project_subscript_elements(
                    container.value,
                    container.slice,
                    container,
                    visited_bindings,
                )
            )
            all_bindings = dict(nested_bindings)
            all_elements: list[ast.expr] = []
            complete = nested_complete
            for nested_container in nested_containers:
                projected_bindings, projected_elements, projected_complete = (
                    self._project_subscript_elements(
                        nested_container,
                        index,
                        nested_container,
                        visited_bindings,
                    )
                )
                all_bindings.update(projected_bindings)
                all_elements.extend(projected_elements)
                complete = complete and projected_complete
            return all_bindings, tuple(all_elements), complete

        if type(container) in {ast.List, ast.Tuple}:
            if type(index) is ast.Constant and isinstance(index.value, int):
                position = index.value
                try:
                    return {}, (container.elts[position],), True
                except IndexError:
                    return {}, (), True
            return {}, tuple(container.elts), False

        if type(container) is ast.Dict:
            if type(index) is ast.Constant:
                all_bindings: dict[int, LexicalBinding] = {}
                elements: list[ast.expr] = []
                complete = True
                for key, value in zip(container.keys, container.values, strict=True):
                    if key is None:
                        nested_bindings, nested_elements, _ = (
                            self._project_subscript_elements(
                                value,
                                index,
                                value,
                                visited_bindings,
                            )
                        )
                        all_bindings.update(nested_bindings)
                        elements.extend(nested_elements)
                        complete = False
                    elif type(key) is ast.Constant and key.value == index.value:
                        # An explicit later key overwrites every earlier key.
                        elements = [value]
                        complete = True
                    elif type(key) is not ast.Constant:
                        elements.append(value)
                        complete = False
                return all_bindings, tuple(elements), complete
            all_bindings = {}
            all_elements = []
            for key, value in zip(container.keys, container.values, strict=True):
                if key is None:
                    nested_bindings, nested_elements, _ = (
                        self._project_subscript_elements(
                            value,
                            index,
                            value,
                            visited_bindings,
                        )
                    )
                    all_bindings.update(nested_bindings)
                    all_elements.extend(nested_elements)
                else:
                    all_elements.append(value)
            return all_bindings, tuple(all_elements), False

        candidates = self.bindings_for_expression(container, node)
        if not candidates:
            return {}, (), False
        all_bindings: dict[int, LexicalBinding] = {}
        all_elements: list[ast.expr] = []
        if type(container) is ast.Name:
            complete = self._name_has_must_definition(container.id, node)
        elif type(container) is ast.Attribute:
            complete = self._attribute_candidates_complete(
                container,
                node,
                candidates,
            )
        else:
            complete = True
        for binding in candidates:
            identity = id(binding)
            all_bindings[identity] = binding
            if (
                identity in visited_bindings
                or binding.kind != "assignment"
                or binding.value is None
            ):
                complete = False
                continue
            nested_bindings, nested_elements, nested_complete = (
                self._project_subscript_elements(
                    binding.value,
                    index,
                    binding.node,
                    visited_bindings | {identity},
                )
            )
            all_bindings.update(nested_bindings)
            all_elements.extend(nested_elements)
            complete = complete and nested_complete
        return all_bindings, tuple(all_elements), complete

    def _apply_subscript_writes(
        self,
        container: ast.expr,
        index: ast.expr,
        node: ast.AST,
        bindings: dict[int, LexicalBinding],
        elements: tuple[ast.expr, ...],
        complete: bool,
        visited_bindings: frozenset[int],
    ) -> tuple[dict[int, LexicalBinding], tuple[ast.expr, ...], bool]:
        """Apply bounded reaching mutations to one projected container slot."""

        scope = self.scope_for(node)
        query_origins = self._container_origins(container, node, frozenset())
        if not query_origins:
            return bindings, elements, complete
        applicable: list[tuple[_SubscriptWrite, bool]] = []
        for write in self._subscript_writes:
            if write.scope is not scope or _position(write.node) > _position(node):
                continue
            write_origins = self._container_origins(
                write.container,
                write.node,
                frozenset(),
            )
            matches = [
                (query_key, write_key)
                for query_key in query_origins
                for write_key in write_origins
                if query_key[0] == write_key[0]
                and self._container_paths_compatible(query_key[1], write_key[1])
            ]
            if not matches:
                continue
            if not self._control_paths_compatible(write.node, node, scope):
                continue
            origin_is_certain = any(
                query_origins[query_key]
                and write_origins[write_key]
                and query_key[1] == write_key[1]
                and all(token[0] == "literal" for token in query_key[1])
                for query_key, write_key in matches
            )
            applicable.append((write, origin_is_certain))

        projected = list(elements)
        query_is_literal = type(index) is ast.Constant
        definite_writes = [
            write
            for write, origin_is_certain in applicable
            if query_is_literal
            and type(write.index) is ast.Constant
            and index.value == write.index.value
            and origin_is_certain
            and write.value is not None
        ]
        frontier = self._latest_exhaustive_if_frontier(
            definite_writes,
            node,
            scope,
        )
        dominating_writes = [
            write
            for write in definite_writes
            if self._dominates(write.node, node, scope)
        ]
        latest_dominator = (
            max(dominating_writes, key=lambda item: _position(item.node))
            if dominating_writes
            else None
        )
        frontier_leaf_ids: set[int] = set()
        if frontier is not None and (
            latest_dominator is None
            or self._frontier_position(frontier) > _position(latest_dominator.node)
        ):
            frontier_leaf_ids = {id(item) for item in self._frontier_bindings(frontier)}
            applicable = [
                item
                for item in applicable
                if self._survives_frontier(item[0], frontier, scope)
            ]
            projected = []
            complete = True
        for write, origin_is_certain in sorted(
            applicable,
            key=lambda item: _position(item[0].node),
        ):
            write_is_literal = type(write.index) is ast.Constant
            same_literal = (
                query_is_literal
                and write_is_literal
                and index.value == write.index.value
            )
            if query_is_literal and write_is_literal and not same_literal:
                continue
            definite_overwrite = (
                same_literal
                and origin_is_certain
                and write.value is not None
                and self._dominates(write.node, node, scope)
            )
            if definite_overwrite:
                projected = [write.value]
                complete = True
            else:
                if write.value is not None:
                    projected.append(write.value)
                if id(write) not in frontier_leaf_ids:
                    complete = False
        return bindings, tuple(projected), complete

    def _container_origins(
        self,
        expression: ast.expr,
        node: ast.AST,
        visited_bindings: frozenset[int],
    ) -> dict[tuple[object, tuple[tuple[str, object], ...]], bool]:
        """Return path-sensitive container origins and per-origin certainty."""

        if type(expression) in {ast.List, ast.Tuple, ast.Dict, ast.Set}:
            return {(("allocation", id(expression)), ()): True}

        if type(expression) is ast.Subscript:
            origins = self._container_origins(
                expression.value,
                expression,
                visited_bindings,
            )
            token = self._subscript_path_token(expression.slice)
            return {
                (identity, (*path, token)): certain and token[0] == "literal"
                for (identity, path), certain in origins.items()
            }
        if type(expression) is ast.IfExp:
            choices = (expression.body, expression.orelse)
        elif type(expression) is ast.BoolOp:
            choices = tuple(expression.values)
        else:
            choices = ()
        if choices:
            alternatives = [
                self._container_origins(
                    choice,
                    choice,
                    visited_bindings,
                )
                for choice in choices
            ]
            keys = {key for alternative in alternatives for key in alternative}
            return {
                key: all(alternative.get(key, False) for alternative in alternatives)
                for key in keys
            }

        candidates = self.bindings_for_expression(expression, node)
        result: dict[tuple[object, tuple[tuple[str, object], ...]], bool] = {}
        unique_candidate = len(candidates) == 1
        dotted = dotted_expression(expression)
        if candidates and dotted is not None:
            owners = tuple(
                sorted(
                    {
                        (
                            binding_scope.qualified_name
                            if (binding_scope := self._binding_scopes.get(id(binding)))
                            is not None
                            else self.scope_for(binding.node).qualified_name
                        )
                        for binding in candidates
                    }
                )
            )
            slot_identity = (
                "slot",
                owners,
                ".".join((dotted[0], *dotted[1])),
                tuple(sorted(id(binding) for binding in candidates)),
            )
            result[(slot_identity, ())] = True
        for binding in candidates:
            identity = id(binding)
            result[(identity, ())] = unique_candidate
            if identity in visited_bindings:
                continue
            if binding.kind == "assignment" and binding.value is not None:
                nested = self._container_origins(
                    binding.value,
                    binding.node,
                    visited_bindings | {identity},
                )
                for key, certain in nested.items():
                    result[key] = result.get(key, False) or (
                        unique_candidate and certain
                    )
        return result

    @staticmethod
    def _subscript_path_token(index: ast.expr) -> tuple[str, object]:
        if type(index) is ast.Constant:
            return ("literal", index.value)
        return ("dynamic", None)

    @staticmethod
    def _container_paths_compatible(
        left: tuple[tuple[str, object], ...],
        right: tuple[tuple[str, object], ...],
    ) -> bool:
        return len(left) == len(right) and all(
            left_token == right_token
            or left_token[0] == "dynamic"
            or right_token[0] == "dynamic"
            for left_token, right_token in zip(left, right, strict=True)
        )

    def assignment_target_symbols(self, binding: LexicalBinding) -> tuple[str, ...]:
        if binding.kind != "assignment" or binding.value is None:
            return ()
        return self.expression_candidate_symbols(binding.value, binding.node)

    def resolve(self, node: ast.expr) -> str | None:
        dotted = dotted_expression(node)
        if dotted is None:
            return None
        root, attributes = dotted
        binding = self.binding_for_name(root, node)
        if binding is None:
            base = f"builtins.{root}" if root in _KNOWN_BUILTINS else None
        elif binding.kind in {"import", "definition"}:
            base = binding.symbol
        else:
            base = None
        if base is None:
            return None
        return ".".join((base, *attributes))

    def assignment_target_symbol(self, binding: LexicalBinding) -> str | None:
        return self._assignment_target_symbol(binding, excluding_name=None)

    def _assignment_target_symbol(
        self, binding: LexicalBinding, *, excluding_name: str | None
    ) -> str | None:
        if binding.kind != "assignment" or binding.value is None:
            return None
        dotted = dotted_expression(binding.value)
        if dotted is not None and dotted[0] == excluding_name:
            return None
        return self.resolve(binding.value)


def literal_text(node: ast.expr | None) -> str | None:
    if type(node) is ast.Constant and type(node.value) is str:
        return node.value
    return None


def call_argument(call: ast.Call, position: int, keyword: str) -> ast.expr | None:
    for item in call.keywords:
        if item.arg == keyword:
            return item.value
    return call.args[position] if position < len(call.args) else None


def enclosing_function_symbols(
    module_name: str, tree: ast.Module
) -> dict[ast.AST, str | None]:
    result: dict[ast.AST, str | None] = {}

    def visit(node: ast.AST, owner: str | None) -> None:
        result[node] = owner
        if type(node) in {ast.FunctionDef, ast.AsyncFunctionDef}:
            owner = f"{module_name}.{node.name}"
            result[node] = owner
        for child in ast.iter_child_nodes(node):
            visit(child, owner)

    visit(tree, None)
    return result


__all__ = [
    "LexicalBinding",
    "LexicalBindingIndex",
    "ModuleBindings",
    "adapter_module_name",
    "call_argument",
    "dotted_expression",
    "enclosing_function_symbols",
    "literal_text",
    "test_module_name",
]
