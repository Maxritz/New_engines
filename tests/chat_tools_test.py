import importlib.util
import pathlib
import sys
import unittest

path = pathlib.Path(__file__).resolve().parents[1] / 'tools' / 'chat_tools.py'
spec = importlib.util.spec_from_file_location('chat_tools', path)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def call(name='add', args='{"x":2,"y":3}', id='call-1'):
    return {'id': id, 'function': {'name': name, 'arguments': args}}


class ChatToolsTest(unittest.TestCase):
    def setUp(self):
        self.seen = []
        def handler(args):
            self.seen.append(args)
            return {'sum': args['x'] + args['y']}
        self.tool = mod.Tool('add', handler, lambda a: set(a) == {'x', 'y'} and all(type(a[k]) is int for k in a))
        self.dispatch = mod.Dispatcher([self.tool], lambda name, args: True)

    def test_valid_result(self):
        self.assertEqual(self.dispatch.execute([call()]), [{'role': 'tool', 'tool_call_id': 'call-1', 'content': '{"sum":5}'}])
        self.assertEqual(len(self.seen), 1)

    def test_validation_before_execution(self):
        for bad in [call('shell', id='bad'), call(args='[]', id='bad'), call(args='{"x":NaN,"y":1}', id='bad'), call(args={'x': True, 'y': 2}, id='bad'), call(args='x' * 70000, id='bad')]:
            with self.assertRaises(ValueError):
                self.dispatch.execute([call(), bad])
            self.assertFalse(self.seen)
        with self.assertRaises(ValueError):
            self.dispatch.execute([call(), call()])
        self.assertFalse(self.seen)

    def test_authorization(self):
        dispatcher = mod.Dispatcher([self.tool], lambda name, args: False)
        with self.assertRaises(PermissionError):
            dispatcher.execute([call()])
        self.assertFalse(self.seen)

    def test_registration(self):
        with self.assertRaises(ValueError):
            mod.Dispatcher([self.tool, self.tool], lambda *_: True)
        with self.assertRaises(ValueError):
            mod.Dispatcher([self.tool], None)

    def test_results_limit(self):
        d = mod.Dispatcher([mod.Tool('big', lambda _: 'x' * 70000, lambda _: True)], lambda *_: True)
        with self.assertRaises(ValueError):
            d.execute([call('big', '{}')])


if __name__ == '__main__':
    unittest.main()
