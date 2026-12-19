# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import atexit
import os
import sys
from collections.abc import Iterable, Mapping
from typing import Any

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

_TRUE_VALUES = {"1", "true", "TRUE", "yes", "YES", "on", "ON"}
_LOG_ENABLED = False
_LOG_LINE_CACHE: dict[str, tuple[tuple[Any, ...], str]] = {}
_LOG_BATCH: list[str] = []
_BATCH_ROOT_SCOPES = frozenset({"gdn.chunk_fwd", "gdn.chunk_bwd"})
_BATCH_END_SCOPES = frozenset({"common.chunk_fwd_o"})
_MAX_BATCH_LINES = 64


def _write_log_batch(batch: list[str]) -> None:
    if not batch:
        return
    payload = "".join(batch)
    batch.clear()
    sys.stderr.write(payload)


def flush_debug_logs() -> None:
    _write_log_batch(_LOG_BATCH)


def _queue_log_line(scope: str, line: str) -> None:
    if scope in _BATCH_ROOT_SCOPES and _LOG_BATCH:
        _write_log_batch(_LOG_BATCH)
    _LOG_BATCH.append(line)
    if scope in _BATCH_END_SCOPES or len(_LOG_BATCH) >= _MAX_BATCH_LINES:
        _write_log_batch(_LOG_BATCH)


def reload_debug_config() -> None:
    global _LOG_ENABLED
    enabled = os.environ.get("HC_FLASH_LINEAR_LOG", "0") in _TRUE_VALUES
    if _LOG_ENABLED and not enabled:
        flush_debug_logs()
    _LOG_ENABLED = enabled


def debug_log_enabled() -> bool:
    return _LOG_ENABLED


def _is_tensor(value: Any) -> bool:
    return torch is not None and isinstance(value, torch.Tensor)


def tensor_summary(value: Any) -> str:
    parts = [
        f"shape={tuple(int(i) for i in value.shape)}",
        f"ndim={value.ndim}",
        f"dtype={value.dtype}",
        f"device={value.device}",
    ]
    return ", ".join(parts)


def value_summary(value: Any) -> str:
    if _is_tensor(value):
        return tensor_summary(value)
    if value is None:
        return "None"
    if torch is not None and isinstance(value, (torch.dtype, torch.device)):
        return repr(value)
    if isinstance(value, (bool, int, float, str)):
        return repr(value)
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{k}: {value_summary(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        values = list(value)
        rendered = ", ".join(value_summary(v) for v in values[:8])
        if len(values) > 8:
            rendered += f", ... len={len(values)}"
        opener, closer = ("[", "]") if isinstance(value, list) else ("(", ")")
        return opener + rendered + closer
    return f"<{type(value).__name__}>"


def value_signature(value: Any) -> Any:
    if _is_tensor(value):
        return (
            "tensor",
            tuple(value.shape),
            value.dtype,
            value.device,
        )
    if value is None:
        return None
    if torch is not None and isinstance(value, (torch.dtype, torch.device)):
        return value
    if isinstance(value, (bool, int, float, str)):
        return type(value), value
    if isinstance(value, Mapping):
        return (
            "mapping",
            tuple((key, value_signature(item)) for key, item in value.items()),
        )
    if isinstance(value, (list, tuple)):
        return (
            type(value),
            len(value),
            tuple(value_signature(item) for item in value[:8]),
        )
    return type(value)


def _render_mapping(scope: str, values: Mapping[str, Any], *, prefix: str = "") -> str:
    rendered = ", ".join(f"{name}={value_summary(value)}" for name, value in values.items())
    return f"[FLA][{scope}] {prefix}{rendered}\n"


def _log_mapping(scope: str, values: Mapping[str, Any], *, prefix: str = "") -> None:
    _queue_log_line(scope, _render_mapping(scope, values, prefix=prefix))


def log_call(
    scope: str,
    names: Iterable[str],
    *,
    function: str,
) -> None:
    if not _LOG_ENABLED:
        return
    frame_locals = sys._getframe(1).f_locals
    values: dict[str, Any] = {}
    signature_parts: list[Any] = [function]
    for name in names:
        value = frame_locals.get(name)
        display_name = (
            f"{name}[non_matrix_arg]"
            if _is_tensor(value) and value.ndim != 2
            else name
        )
        values[display_name] = value
        signature_parts.append((display_name, value_signature(value)))

    signature = tuple(signature_parts)
    cached = _LOG_LINE_CACHE.get(scope)
    if cached is not None and cached[0] == signature:
        line = cached[1]
    else:
        line = _render_mapping(
            scope,
            values,
            prefix=f"function={function}, ",
        )
        _LOG_LINE_CACHE[scope] = (signature, line)
    _queue_log_line(scope, line)


def log_values(scope: str, values: Mapping[str, Any] | None = None, **kwargs: Any) -> None:
    if not _LOG_ENABLED:
        return
    merged: dict[str, Any] = {}
    if values:
        merged.update(values)
    merged.update(kwargs)
    _log_mapping(scope, merged)


def log_meta(scope: str, **meta: Any) -> None:
    if not _LOG_ENABLED:
        return
    _log_mapping(scope, meta, prefix="meta: ")


def log_non_matrix_tensors(
    scope: str,
    values: Mapping[str, Any],
    *,
    expected_ndims: Mapping[str, int | Iterable[int]] | None = None,
) -> None:
    if not _LOG_ENABLED:
        return
    expected_ndims = expected_ndims or {}
    selected: dict[str, Any] = {}
    for name, value in values.items():
        if not _is_tensor(value):
            continue
        expected = expected_ndims.get(name)
        if expected is not None:
            is_collection = isinstance(expected, Iterable) and not isinstance(expected, (str, bytes))
            allowed = set(expected) if is_collection else {expected}
            if value.ndim not in allowed:
                selected[f"{name}[shape_mismatch expected_ndim={sorted(allowed)}]"] = value
        if value.ndim != 2:
            selected[f"{name}[non_matrix_arg]"] = value
    if selected:
        _log_mapping(f"{scope}.non_matrix", selected)


def log_result(scope: str, result: Any) -> None:
    if not _LOG_ENABLED:
        return
    output_scope = f"{scope}.outputs"
    if isinstance(result, tuple):
        values = {f"out{i}": value for i, value in enumerate(result)}
    elif isinstance(result, dict):
        values = result
    else:
        values = {"out": result}
    _log_mapping(output_scope, values)


atexit.register(flush_debug_logs)
reload_debug_config()
