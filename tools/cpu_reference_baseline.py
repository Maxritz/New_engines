#!/usr/bin/env python3
"""Run existing same-model CPU comparison programs and save reproducible evidence.

No downloads or builds. Model and binaries must be supplied by the caller.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def command_output(args):
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def optional_output(args):
    try:
        return command_output(args)
    except (OSError, subprocess.CalledProcessError):
        return None


def selected_cache(path):
    if not path.is_file():
        return None
    names = ('CMAKE_BUILD_TYPE:', 'CMAKE_CXX_COMPILER:', 'CMAKE_CXX_FLAGS:',
             'CMAKE_CXX_FLAGS_RELEASE:', 'ENGINE_FORCE_SCALAR:', 'LLAMA_REF_SOURCE:', 'GGML_REF_LIBDIR:')
    return [line for line in path.read_text(encoding='utf-8', errors='replace').splitlines() if line.startswith(names)]


def resolve_executable(build, name):
    candidates = [build / name]
    if os.name == 'nt':
        candidates.extend([build / (name + '.exe'), build / (name + '.cmd'), build / (name + '.bat')])
    for candidate in candidates:
        if candidate.is_file() and (os.name == 'nt' or os.access(candidate, os.X_OK)):
            return candidate
    return candidates[0]


def launch_argv(cmd):
    if os.name == 'nt' and Path(cmd[0]).suffix.lower() in ('.cmd', '.bat'):
        return [os.environ.get('COMSPEC', 'cmd.exe'), '/c', *cmd]
    return cmd


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--reference-source', type=Path, required=True)
    parser.add_argument('--reference-commit', required=True, help='full 40-character pinned reference commit')
    parser.add_argument('--output', type=Path, required=True, help='new evidence directory; never overwritten')
    parser.add_argument('--context', type=positive, default=256)
    parser.add_argument('--prefill', type=positive, default=128)
    parser.add_argument('--decode', type=positive, default=32)
    parser.add_argument('--threads', type=positive, default=2)
    parser.add_argument('--rounds', type=positive, default=6)
    parser.add_argument('--max-weight-mib', type=positive, default=512)
    parser.add_argument('--long-context', type=positive, help='optional separate chunked-prefill observation')
    parser.add_argument('--long-chunk', type=positive, default=128)
    parser.add_argument('--continuous', action='store_true', help='optional fixed four-stream workload')
    a = parser.parse_args()
    if a.prefill + a.decode > a.context or a.rounds < 2 or a.threads > 64:
        parser.error('prefill + decode must fit context; rounds >= 2 and threads <= 64')
    if a.long_context and a.long_chunk > a.long_context:
        parser.error('long chunk exceeds long context')
    if len(a.reference_commit) != 40 or any(c not in '0123456789abcdef' for c in a.reference_commit):
        parser.error('reference commit must be a full lowercase SHA-1')
    model = a.model.resolve(strict=True)
    build = a.build_dir.resolve(strict=True)
    reference = a.reference_source.resolve(strict=True)
    revision = command_output(['git', '-C', str(reference), 'rev-parse', 'HEAD'])
    if revision != a.reference_commit:
        parser.error('reference source HEAD does not match pinned commit')
    if command_output(['git', '-C', str(reference), 'status', '--porcelain']):
        parser.error('reference source has local modifications')
    if not model.is_file():
        parser.error('model must be a regular file')
    compare = resolve_executable(build, 'llama_compare')
    isolated = resolve_executable(build, 'cpu_isolated_baseline')
    common = [str(model), str(a.context), str(a.prefill), str(a.threads), str(a.max_weight_mib)]
    commands = {'isolated_engine_1': [str(isolated), 'engine'] + common,
        'isolated_llama_1': [str(isolated), 'llama'] + common,
        'isolated_llama_2': [str(isolated), 'llama'] + common,
        'isolated_engine_2': [str(isolated), 'engine'] + common,
        'paired': [str(compare), str(model), '--no-flash', '--strict-context',
        '--context', str(a.context), '--prefill', str(a.prefill), '--decode', str(a.decode),
        '--threads', str(a.threads), '--rounds', str(a.rounds), '--max-weight-mib', str(a.max_weight_mib)]}
    if a.long_context:
        commands['long_context'] = [str(resolve_executable(build, 'long_context_llama_bench')), str(model), str(a.long_context), str(a.long_chunk)]
    if a.continuous:
        commands['continuous'] = [str(resolve_executable(build, 'continuous_llama_bench')), str(model), '--no-flash']
    for cmd in commands.values():
        p = Path(cmd[0])
        if not p.is_file() or (os.name != 'nt' and not os.access(p, os.X_OK)):
            parser.error('missing executable: ' + cmd[0])
    output = a.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {'reference_source': str(reference), 'reference_commit': revision,
        'model_path': str(model), 'model_sha256_before': sha256(model), 'model_bytes': model.stat().st_size,
        'machine': platform.platform(), 'processor': platform.processor(),
        'lscpu': optional_output(['lscpu']),
        'engine_build_cache': selected_cache(build / 'CMakeCache.txt'),
        'linked_libraries': optional_output(['ldd', str(compare)]),
        'cpu_affinity': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
        'reference_note': 'Source revision checked; caller must verify linked binaries were built from it.',
        'measurement_note': 'Paired excludes load, tokenization and sampling. Long and continuous use their own fixed settings. Isolated load/init, process peak RSS and prefill+argmax measured separately; OS cache is uncontrolled and service TTFT is not measured.',
        'executables': {name: {'path': cmd[0], 'sha256': sha256(cmd[0])} for name, cmd in commands.items()},
        'commands': commands, 'results': {}}
    try:
        for name, cmd in commands.items():
            start = time.monotonic()
            with (output / (name + '.stdout.txt')).open('w') as out, (output / (name + '.stderr.txt')).open('w') as err:
                result = subprocess.run(launch_argv(cmd), stdout=out, stderr=err, check=False)
            manifest['results'][name] = {'exit_code': result.returncode, 'wall_seconds': time.monotonic()-start}
            if result.returncode:
                raise RuntimeError(name + ' failed; see evidence directory')
    finally:
        manifest['model_sha256_after'] = sha256(model)
        (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    if manifest['model_sha256_before'] != manifest['model_sha256_after']:
        raise RuntimeError('model file changed during run')
    print('Evidence saved to', output)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print('error:', exc, file=sys.stderr)
        sys.exit(1)
