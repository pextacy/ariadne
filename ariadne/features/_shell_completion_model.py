"""Introspect an ``argparse`` parser tree into a plain command model.

Used by the ``completion`` feature (shell scripts) and, read-only, by ``cli-docs`` (reference
docs). It walks sub-parsers recursively, so nested commands such as ``config show`` are covered.
Relies on argparse's long-stable private attributes (``_actions``, ``_choices_actions``).
"""
from __future__ import annotations

import argparse
import inspect
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Any


@dataclass
class Option:
    """One argument of a command (an ``--option`` or a positional)."""
    flags: list[str]             # option strings; empty for a positional
    dest: str
    help: str                    # %-expanded help text, "" if none
    takes_value: bool            # False for flags (store_true, count, help, version...)
    choices: list[str]
    is_path: bool                # a pathlib.Path / FileType argument: complete file names
    required: bool
    default: Any
    metavar: str
    nargs: Any
    repeatable: bool = False     # append / count / extend actions may be given several times
    is_help: bool = False

    @property
    def positional(self) -> bool:
        return not self.flags

    @property
    def display(self) -> str:
        """``--repo REPO`` / ``-h, --help`` / ``FILE`` as shown in docs."""
        if self.positional:
            return self.metavar
        if not self.takes_value:
            return ", ".join(self.flags)
        return ", ".join(f"{f} {self.metavar}" for f in self.flags)


@dataclass
class Command:
    """A (sub)command: its path from the root, options and child commands."""
    path: list[str]
    help: str
    description: str             # raw parser description (may be a multi-line docstring)
    usage: str
    options: list[Option] = field(default_factory=list)
    children: list["Command"] = field(default_factory=list)

    @property
    def name(self) -> str:
        return " ".join(self.path)

    @property
    def flags(self) -> list[Option]:
        return [o for o in self.options if not o.positional]

    @property
    def positionals(self) -> list[Option]:
        return [o for o in self.options if o.positional]

    def walk(self) -> list["Command"]:
        """This command and every descendant, depth first."""
        out = [self]
        for child in self.children:
            out.extend(child.walk())
        return out


_NO_VALUE_ACTIONS = (argparse._StoreConstAction, argparse._CountAction, argparse._HelpAction,
                     argparse._VersionAction, argparse.BooleanOptionalAction)
_REPEAT_ACTIONS = (argparse._AppendAction, argparse._AppendConstAction, argparse._CountAction,
                   argparse._ExtendAction)


def expand_help(action: argparse.Action, prog: str) -> str:
    """``action.help`` with ``%(default)s``-style placeholders filled in, as argparse does."""
    text = action.help
    if not text or text == argparse.SUPPRESS:
        return ""
    params: dict[str, Any] = dict(vars(action), prog=prog)
    for key, value in list(params.items()):
        if value is argparse.SUPPRESS:
            params[key] = ""
        elif hasattr(value, "__name__"):
            params[key] = value.__name__
    if params.get("choices") is not None:
        params["choices"] = ", ".join(str(c) for c in params["choices"])
    try:
        return " ".join(str(text % params).split())
    except (KeyError, TypeError, ValueError):
        return " ".join(str(text).split())


def _is_path(action: argparse.Action) -> bool:
    kind = action.type
    if isinstance(kind, argparse.FileType):
        return True
    if isinstance(kind, type):
        return issubclass(kind, PurePath)
    if callable(kind):  # a converter such as ``def _path(text) -> Path``: judge it by its return type
        try:
            ret = inspect.signature(kind, eval_str=True).return_annotation
        except (TypeError, ValueError, NameError):
            return False
        return isinstance(ret, type) and issubclass(ret, PurePath)
    return False


def _metavar(action: argparse.Action) -> str:
    mv = action.metavar
    if isinstance(mv, tuple):
        return " ".join(mv)
    if mv:
        return str(mv)
    if action.choices is not None and not action.option_strings:
        return "{" + ",".join(str(c) for c in action.choices) + "}"
    return action.dest.upper() if action.option_strings else action.dest


def _option(action: argparse.Action, prog: str) -> Option:
    takes_value = not (isinstance(action, _NO_VALUE_ACTIONS) or action.nargs == 0)
    return Option(
        flags=list(action.option_strings), dest=action.dest, help=expand_help(action, prog),
        takes_value=takes_value,
        choices=[str(c) for c in action.choices] if action.choices is not None else [],
        is_path=_is_path(action), required=bool(action.required),
        default=None if action.default is argparse.SUPPRESS else action.default,
        metavar=_metavar(action), nargs=action.nargs, repeatable=isinstance(action, _REPEAT_ACTIONS),
        is_help=isinstance(action, argparse._HelpAction),
    )


def _subparsers(parser: argparse.ArgumentParser) -> argparse._SubParsersAction | None:
    return next((a for a in parser._actions if isinstance(a, argparse._SubParsersAction)), None)


def build_command(parser: argparse.ArgumentParser, path: list[str] | None = None, help_text: str = ""
                  ) -> Command:
    """The :class:`Command` tree for ``parser`` (``path`` is its name chain below the root)."""
    path = path or []
    cmd = Command(path=path, help=help_text, description=(parser.description or "").strip(),
                  usage=" ".join(parser.format_usage().replace("usage:", "", 1).split()))
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction) or action.help == argparse.SUPPRESS:
            continue
        cmd.options.append(_option(action, parser.prog))
    sub = _subparsers(parser)
    if sub is not None:
        helps = {a.dest: expand_help(a, parser.prog) for a in sub._choices_actions}
        seen: set[int] = set()
        for name, child in sub.choices.items():
            if id(child) in seen:  # an alias of a parser already listed
                continue
            seen.add(id(child))
            cmd.children.append(build_command(child, [*path, name], helps.get(name, "")))
    return cmd


def ariadne_model() -> Command:
    """The command model of the full ``ariadne`` CLI, features included."""
    from ariadne.cli import build_parser

    return build_command(build_parser())
