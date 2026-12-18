#!/usr/bin/env python3
"""Render a trusted model's Jinja chat template with JSON messages/tools.

Requires Jinja2. The caller supplies the actual model template and token metadata.
This is text rendering only: image/audio/video payloads are not encoded and tool
calls are not executed. Never interpret user-controlled output as trusted special
control tokens. The Jinja sandbox is defense in depth, NOT an OS security boundary;
run untrusted templates in a separately restricted process/container.
"""
import json
import sys
from jinja2.sandbox import SandboxedEnvironment

MAX_INPUT = 4 * 1024 * 1024
MAX_OUTPUT = 8 * 1024 * 1024


def render(request):
    if not isinstance(request, dict) or not isinstance(request.get('template'), str):
        raise ValueError('template must be a string')
    messages = request.get('messages')
    if not isinstance(messages, list) or not messages:
        raise ValueError('messages must be a nonempty list')
    if any(not isinstance(m, dict) or not isinstance(m.get('role'), str) or 'content' not in m for m in messages):
        raise ValueError('each message needs role and content')
    if 'tools' in request and not isinstance(request['tools'], list):
        raise ValueError('tools must be a list')
    variables = request.get('variables', {})
    if not isinstance(variables, dict):
        raise ValueError('variables must be an object')
    if {'messages', 'tools', 'raise_exception'} & variables.keys():
        raise ValueError('reserved variable')
    env = SandboxedEnvironment(autoescape=False, extensions=['jinja2.ext.loopcontrols', 'jinja2.ext.do'])
    def fail(message):
        raise ValueError(str(message))
    env.globals['raise_exception'] = fail
    template = env.from_string(request['template'])
    context = dict(variables)
    context['messages'] = messages
    context['tools'] = request.get('tools')
    chunks = []
    size = 0
    for piece in template.generate(**context):
        size += len(piece.encode('utf-8'))
        if size > MAX_OUTPUT:
            raise ValueError('rendered prompt too large')
        chunks.append(piece)
    return ''.join(chunks)


def main():
    raw = sys.stdin.buffer.read(MAX_INPUT + 1)
    if len(raw) > MAX_INPUT:
        raise ValueError('input too large')
    result = render(json.loads(raw))
    json.dump({'prompt': result}, sys.stdout, ensure_ascii=False)
    sys.stdout.write('\n')


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print('chat template error: ' + str(e), file=sys.stderr)
        sys.exit(1)
