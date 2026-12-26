# Copyright 2026 oruponu
# SPDX-License-Identifier: MIT
"""Checks the version, constants, errors, docstrings, and stub of the module.

The stub tests read `shindo_est.pyi` in the crate folder, so they also catch a
name added to the module without its stub.
"""

import ast
import importlib.metadata
import inspect
import pathlib
import unittest

import shindo_est

_STUB = pathlib.Path(__file__).resolve().parents[1] / "shindo_est.pyi"
# The default that `_parameters` gives a parameter without one.
_REQUIRED = "(required)"


def _is_public(name):
    return not name.startswith("_")


def _stub_tree():
    return ast.parse(_STUB.read_text(encoding="utf-8"))


def _defined_names(body):
    """Returns the names that a module or class body of the stub defines.

    Functions, classes, and annotated names count, but names that imports
    bring in do not.
    """
    names = set()
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.AnnAssign):
            names.add(node.target.id)
    return names


def _stub_parameters(function):
    """Returns the parameters of a stub function, as `_parameters` does.

    Args:
        function: The `ast.FunctionDef` of the function.

    Returns:
        A list with the name, kind, and default of each parameter.
    """
    args = function.args
    positional = [
        (arg, inspect.Parameter.POSITIONAL_ONLY) for arg in args.posonlyargs
    ] + [(arg, inspect.Parameter.POSITIONAL_OR_KEYWORD) for arg in args.args]
    if positional and positional[0][0].arg in ("self", "cls"):
        positional = positional[1:]
    defaults = [_REQUIRED] * (len(positional) - len(args.defaults))
    defaults += [ast.literal_eval(value) for value in args.defaults]
    parameters = [
        (arg.arg, kind.description, default)
        for (arg, kind), default in zip(positional, defaults)
    ]
    if args.vararg is not None:
        parameters.append(
            (
                args.vararg.arg,
                inspect.Parameter.VAR_POSITIONAL.description,
                _REQUIRED,
            )
        )
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        value = _REQUIRED if default is None else ast.literal_eval(default)
        parameters.append(
            (arg.arg, inspect.Parameter.KEYWORD_ONLY.description, value)
        )
    if args.kwarg is not None:
        parameters.append(
            (
                args.kwarg.arg,
                inspect.Parameter.VAR_KEYWORD.description,
                _REQUIRED,
            )
        )
    return parameters


def _parameters(function):
    """Returns the parameters of a function of the module.

    Args:
        function: The function or method.

    Returns:
        A list with the name of each parameter, its kind as
        `inspect.Parameter.kind.description` words it, such as
        "positional-only", and its default, or `_REQUIRED` when it has none.
        `self` is left out.
    """
    parameters = []
    for parameter in inspect.signature(function).parameters.values():
        if parameter.name == "self":
            continue
        default = parameter.default
        if default is inspect.Parameter.empty:
            default = _REQUIRED
        parameters.append((parameter.name, parameter.kind.description, default))
    return parameters


def _stub_functions():
    """Yields the public functions and methods of the stub.

    Properties and special methods are left out.

    Yields:
        The dotted name of each function, as in `Model.predict`, and its
        `ast.FunctionDef`.
    """
    for node in _stub_tree().body:
        if isinstance(node, ast.FunctionDef) and _is_public(node.name):
            yield node.name, node
        if not isinstance(node, ast.ClassDef):
            continue
        for member in node.body:
            if not isinstance(member, ast.FunctionDef):
                continue
            decorators = [
                decorator.id
                for decorator in member.decorator_list
                if isinstance(decorator, ast.Name)
            ]
            if _is_public(member.name) and "property" not in decorators:
                yield f"{node.name}.{member.name}", member


def _module_names():
    """Returns the public names of the module and `__version__`.

    The extension itself, a submodule in maturin's package, is left out.
    """
    names = set()
    for name, value in vars(shindo_est).items():
        if inspect.ismodule(value):
            continue
        if _is_public(name) or name == "__version__":
            names.add(name)
    return names


class ModuleTest(unittest.TestCase):

    def test_version_matches_the_package_metadata(self):
        self.assertEqual(
            shindo_est.__version__, importlib.metadata.version("shindo-est")
        )

    def test_feature_names_follow_the_trained_order(self):
        self.assertEqual(
            shindo_est.FEATURE_NAMES,
            (
                "mj",
                "depth",
                "qlat",
                "qlon",
                "slat",
                "slon",
                "log_hypo",
                "epi",
                "az_sin",
                "az_cos",
                "log_arv",
                "slab_top",
                "updip",
                "path_frac",
            ),
        )

    def test_feature_version_is_1(self):
        self.assertEqual(shindo_est.FEATURE_VERSION, 1)

    def test_statuses_match_the_c_abi(self):
        self.assertEqual(shindo_est.STATUS_OK, 0)
        self.assertEqual(shindo_est.STATUS_OUT_OF_SCOPE, 1)
        self.assertEqual(shindo_est.STATUS_INVALID_INPUT, 2)

    def test_errors_are_value_errors(self):
        errors = [
            shindo_est.InputError,
            shindo_est.ModelFileError,
            shindo_est.SlabGridError,
        ]
        for error in errors:
            with self.subTest(error=error.__name__):
                self.assertTrue(issubclass(error, ValueError))
                self.assertEqual(error.__module__, "shindo_est")


class StubTest(unittest.TestCase):

    def test_stub_names_match_the_module(self):
        stub_names = {
            name
            for name in _defined_names(_stub_tree().body)
            if _is_public(name) or name == "__version__"
        }
        self.assertEqual(stub_names, _module_names())

    def test_stub_members_match_the_classes(self):
        for node in _stub_tree().body:
            if not isinstance(node, ast.ClassDef):
                continue
            # A class whose body is `...` defines no members, so the class
            # must have no public members either.
            with self.subTest(cls=node.name):
                cls = getattr(shindo_est, node.name)
                stub_members = {
                    name
                    for name in _defined_names(node.body)
                    if _is_public(name)
                }
                members = {name for name in vars(cls) if _is_public(name)}
                self.assertEqual(stub_members, members)

    def test_stub_parameters_match_the_functions(self):
        names = []
        for name, node in _stub_functions():
            names.append(name)
            with self.subTest(name=name):
                function = shindo_est
                for part in name.split("."):
                    function = getattr(function, part)
                self.assertEqual(_stub_parameters(node), _parameters(function))
        self.assertIn("Model.predict", names)
        self.assertIn("Model.station_term", names)

    def test_public_objects_have_docstrings(self):
        for name in _module_names():
            value = getattr(shindo_est, name)
            if not callable(value):
                continue
            with self.subTest(name=name):
                self.assertTrue(value.__doc__, f"{name} has no docstring")
            if not inspect.isclass(value) or issubclass(value, Exception):
                continue
            for member in filter(_is_public, vars(value)):
                with self.subTest(name=f"{name}.{member}"):
                    doc = getattr(value, member).__doc__
                    self.assertTrue(doc, f"{name}.{member} has no docstring")


if __name__ == "__main__":
    unittest.main()
