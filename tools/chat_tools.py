"""Explicit host-controlled tool dispatch for structured chat tool calls.

This module never interprets a model response as shell code. The application
must parse its model's tool-call format and authorize each handler itself.
Handlers run in the host process; isolate untrusted handlers externally.
"""
import json
import re
from dataclasses import dataclass
from typing import Callable

_NAME = re.compile(r'^[A-Za-z_][A-Za-z0-9_.-]{0,63}$')
MAX_CALLS = 16
MAX_ARGUMENT_BYTES = 65536
MAX_RESULT_BYTES = 65536


@dataclass(frozen=True)
class Tool:
    name: str
    handler: Callable[[dict], object]
    validate: Callable[[dict], bool]


class Dispatcher:
    """Dispatch only pre-registered handlers after per-call authorization.

    Calls use OpenAI-style {'id', 'function': {'name', 'arguments'}} where
    arguments is a JSON object or its serialized representation. All calls are
    structurally validated before any execution; execution itself is not atomic.
    """
    def __init__(self, tools, authorize):
        if not callable(authorize):
            raise ValueError('authorization callback required')
        self._tools = {}
        for tool in tools:
            if not isinstance(tool, Tool) or not _NAME.fullmatch(tool.name) or tool.name in self._tools or not callable(tool.handler) or not callable(tool.validate):
                raise ValueError('invalid or duplicate tool')
            self._tools[tool.name] = tool
        self._authorize = authorize

    def execute(self, calls):
        if not isinstance(calls, list) or len(calls) > MAX_CALLS:
            raise ValueError('invalid call list')
        prepared = []
        seen = set()
        for call in calls:
            if not isinstance(call, dict) or not isinstance(call.get('id'), str) or not call['id'] or len(call['id']) > 256 or call['id'] in seen:
                raise ValueError('invalid or duplicate call id')
            seen.add(call['id'])
            function = call.get('function')
            if not isinstance(function, dict) or not isinstance(function.get('name'), str):
                raise ValueError('invalid function')
            tool = self._tools.get(function['name'])
            if tool is None:
                raise ValueError('tool not registered')
            raw = function.get('arguments')
            if isinstance(raw, str):
                if len(raw.encode('utf-8')) > MAX_ARGUMENT_BYTES:
                    raise ValueError('arguments too large')
                try:
                    raw = json.loads(raw, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite JSON')))
                except (ValueError, RecursionError) as exc:
                    raise ValueError('invalid arguments JSON') from exc
            if not isinstance(raw, dict):
                raise ValueError('arguments must be an object')
            try:
                encoded = json.dumps(raw, allow_nan=False, ensure_ascii=False, separators=(',', ':'))
            except (TypeError, ValueError, RecursionError) as exc:
                raise ValueError('arguments must be JSON') from exc
            if len(encoded.encode('utf-8')) > MAX_ARGUMENT_BYTES or not tool.validate(raw):
                raise ValueError('invalid tool arguments')
            prepared.append((call['id'], tool, raw))
        # Authorization is checked per call immediately before its side effects.
        results = []
        for call_id, tool, args in prepared:
            if self._authorize(tool.name, args) is not True:
                raise PermissionError('tool call not authorized')
            value = tool.handler(args)
            content = json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(',', ':'))
            if len(content.encode('utf-8')) > MAX_RESULT_BYTES:
                raise ValueError('tool result too large')
            results.append({'role': 'tool', 'tool_call_id': call_id, 'content': content})
        return results
