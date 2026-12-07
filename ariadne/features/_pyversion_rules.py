"""Version tables for ``pyversion``: stdlib modules, dotted APIs, builtins and method names with the
Python 3 minor version that introduced them."""
from __future__ import annotations

V = tuple[int, int]

# whole modules (an ``import`` of them or of a submodule)
MODULES: dict[str, V] = {
    "asyncio": (3, 4), "enum": (3, 4), "pathlib": (3, 4), "statistics": (3, 4), "selectors": (3, 4),
    "tracemalloc": (3, 4), "ensurepip": (3, 4), "typing": (3, 5), "zipapp": (3, 5), "secrets": (3, 6),
    "contextvars": (3, 7), "dataclasses": (3, 7), "importlib.resources": (3, 7), "importlib.metadata": (3, 8),
    "zoneinfo": (3, 9), "graphlib": (3, 9), "tomllib": (3, 11), "wsgiref.types": (3, 11),
}

# dotted API names, resolved through the file's imports
APIS: dict[str, V] = {
    "functools.cache": (3, 9), "functools.cached_property": (3, 8), "functools.singledispatchmethod": (3, 8),
    "itertools.pairwise": (3, 10), "itertools.batched": (3, 12),
    "datetime.UTC": (3, 11), "datetime.date.fromisocalendar": (3, 8), "datetime.datetime.fromisoformat": (3, 7),
    "math.isqrt": (3, 8), "math.prod": (3, 8), "math.dist": (3, 8), "math.comb": (3, 8), "math.perm": (3, 8),
    "math.lcm": (3, 9), "math.nextafter": (3, 9), "math.ulp": (3, 9), "math.cbrt": (3, 11), "math.exp2": (3, 11),
    "math.sumprod": (3, 12),
    "typing.Literal": (3, 8), "typing.Final": (3, 8), "typing.final": (3, 8), "typing.Protocol": (3, 8),
    "typing.TypedDict": (3, 8), "typing.runtime_checkable": (3, 8), "typing.SupportsIndex": (3, 8),
    "typing.Annotated": (3, 9), "typing.ParamSpec": (3, 10), "typing.TypeAlias": (3, 10),
    "typing.Concatenate": (3, 10), "typing.TypeGuard": (3, 10), "typing.is_typeddict": (3, 10),
    "typing.Self": (3, 11), "typing.LiteralString": (3, 11), "typing.Never": (3, 11),
    "typing.TypeVarTuple": (3, 11), "typing.Unpack": (3, 11), "typing.assert_never": (3, 11),
    "typing.assert_type": (3, 11), "typing.reveal_type": (3, 11), "typing.Required": (3, 11),
    "typing.NotRequired": (3, 11), "typing.dataclass_transform": (3, 11), "typing.override": (3, 12),
    "typing.TypeAliasType": (3, 12), "typing.TypeIs": (3, 13), "typing.ReadOnly": (3, 13),
    "asyncio.run": (3, 7), "asyncio.create_task": (3, 7), "asyncio.get_running_loop": (3, 7),
    "asyncio.to_thread": (3, 9), "asyncio.TaskGroup": (3, 11), "asyncio.timeout": (3, 11),
    "asyncio.timeout_at": (3, 11), "asyncio.Runner": (3, 11), "asyncio.Barrier": (3, 11),
    "asyncio.eager_task_factory": (3, 12),
    "contextlib.nullcontext": (3, 7), "contextlib.asynccontextmanager": (3, 7), "contextlib.AsyncExitStack": (3, 7),
    "contextlib.aclosing": (3, 10), "contextlib.chdir": (3, 11),
    "statistics.fmean": (3, 8), "statistics.geometric_mean": (3, 8), "statistics.NormalDist": (3, 8),
    "statistics.correlation": (3, 10), "statistics.covariance": (3, 10), "statistics.linear_regression": (3, 10),
    "enum.StrEnum": (3, 11), "enum.verify": (3, 11), "enum.ReprEnum": (3, 11), "enum.EnumCheck": (3, 11),
    "enum.member": (3, 11), "enum.nonmember": (3, 11), "enum.property": (3, 11),
    "dataclasses.KW_ONLY": (3, 10),
    "operator.call": (3, 11), "os.waitstatus_to_exitcode": (3, 9), "os.pidfd_open": (3, 9),
    "sys.exception": (3, 11), "sys.monitoring": (3, 12), "shlex.join": (3, 8),
    "importlib.resources.files": (3, 9), "importlib.resources.as_file": (3, 9),
    "importlib.metadata.packages_distributions": (3, 10),
    "hashlib.file_digest": (3, 11), "types.NoneType": (3, 10), "types.EllipsisType": (3, 10),
    "types.NotImplementedType": (3, 10), "types.UnionType": (3, 10), "types.GenericAlias": (3, 9),
    "random.randbytes": (3, 9), "string.Template.get_identifiers": (3, 11), "logging.getLevelNamesMapping": (3, 11),
    "inspect.get_annotations": (3, 10), "inspect.markcoroutinefunction": (3, 12),
    "zipfile.Path": (3, 8), "time.time_ns": (3, 7), "time.perf_counter_ns": (3, 7),
    "re.NOFLAG": (3, 11), "warnings.deprecated": (3, 13), "copy.replace": (3, 13),
    "pathlib.UnsupportedOperation": (3, 13),
}

# builtins
BUILTINS: dict[str, V] = {
    "breakpoint": (3, 7), "aiter": (3, 10), "anext": (3, 10), "EncodingWarning": (3, 10),
    "ExceptionGroup": (3, 11), "BaseExceptionGroup": (3, 11), "ModuleNotFoundError": (3, 6),
    "PythonFinalizationError": (3, 13),
}

# method names distinctive enough to attribute to one stdlib type (heuristic: receiver type unknown)
METHODS: dict[str, tuple[V, str]] = {
    "removeprefix": ((3, 9), "str/bytes.removeprefix"),
    "removesuffix": ((3, 9), "str/bytes.removesuffix"),
    "is_relative_to": ((3, 9), "pathlib.PurePath.is_relative_to"),
    "with_stem": ((3, 9), "pathlib.PurePath.with_stem"),
    "bit_count": ((3, 10), "int.bit_count"),
    "add_note": ((3, 11), "BaseException.add_note"),
    "hardlink_to": ((3, 10), "pathlib.Path.hardlink_to"),
    "is_junction": ((3, 12), "pathlib.Path.is_junction"),
    "walk_up": ((3, 12), "pathlib.Path.walk"),
}

# keyword arguments added to builtins / well-known callables
KWARGS: dict[tuple[str, str], V] = {
    ("zip", "strict"): (3, 10),
    ("dataclasses.dataclass", "slots"): (3, 10),
    ("dataclasses.dataclass", "kw_only"): (3, 10),
    ("dataclasses.dataclass", "match_args"): (3, 10),
    ("dataclasses.dataclass", "weakref_slot"): (3, 11),
    ("dataclasses.field", "kw_only"): (3, 10),
    ("shutil.copytree", "dirs_exist_ok"): (3, 8),
    ("subprocess.run", "capture_output"): (3, 7),
    ("subprocess.run", "text"): (3, 7),
    ("logging.basicConfig", "force"): (3, 8),
    ("functools.lru_cache", "typed"): (3, 3),
}

RUNTIME_GENERIC_BUILTINS = frozenset({"list", "dict", "set", "frozenset", "tuple", "type"})
