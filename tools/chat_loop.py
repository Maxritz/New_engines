"""Bounded host-controlled chat/tool loop independent of a model backend.

`generate` is responsible for model-specific template rendering, tokenization,
generation and tool-call parsing. This module does not treat untrusted prompt
text as special tokens or provide media encoders. Tool handlers can have side
effects and are governed by the supplied Dispatcher.
"""
import copy
import json

MAX_HISTORY_BYTES = 4 * 1024 * 1024
MAX_ASSISTANT_BYTES = 256 * 1024


def _size(value):
    try:
        return len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8'))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError('messages must be JSON values') from exc


def run_chat(messages, generate, dispatcher, tool_definitions=(), max_turns=8):
    """Return new history through a final assistant answer.

    `generate(history, tool_definitions)` returns an assistant dict with
    `role`, string-or-null `content`, and optional structured `tool_calls`.
    Tools are executed only through `dispatcher` and the resulting messages
    are appended in order. This loop does not parse arbitrary textual calls.
    An unfinished bounded loop raises RuntimeError; executed tools cannot be
    rolled back. Input history/definitions are never mutated by this function.
    """
    if not callable(generate) or not isinstance(messages, list) or not messages:
        raise ValueError('nonempty message list and generator required')
    if type(max_turns) is not int or not 1 <= max_turns <= 64:
        raise ValueError('invalid generation turn limit')
    if not isinstance(tool_definitions, (list, tuple)):
        raise ValueError('invalid tool definitions')
    history = copy.deepcopy(messages)
    tools = copy.deepcopy(list(tool_definitions))
    if _size(history) > MAX_HISTORY_BYTES or _size(tools) > MAX_HISTORY_BYTES:
        raise ValueError('history or tools too large')
    for message in history:
        if not isinstance(message, dict) or not isinstance(message.get('role'), str):
            raise ValueError('invalid history message')
    for _ in range(max_turns):
        answer = generate(copy.deepcopy(history), copy.deepcopy(tools))
        if not isinstance(answer, dict) or answer.get('role') != 'assistant':
            raise ValueError('generator must return assistant message')
        if answer.get('content') is not None and not isinstance(answer['content'], str):
            raise ValueError('invalid assistant content')
        if _size(answer) > MAX_ASSISTANT_BYTES:
            raise ValueError('assistant response too large')
        calls = answer.get('tool_calls', [])
        if not isinstance(calls, list):
            raise ValueError('tool_calls must be a list')
        if not calls and not isinstance(answer.get('content'), str):
            raise ValueError('final response must have content')
        history.append(copy.deepcopy(answer))
        if not calls:
            if _size(history) > MAX_HISTORY_BYTES:
                raise ValueError('history too large')
            return history
        results = dispatcher.execute(calls)
        history.extend(results)
        if _size(history) > MAX_HISTORY_BYTES:
            raise ValueError('history too large')
    raise RuntimeError('generation turn limit reached; tool effects may have occurred')
