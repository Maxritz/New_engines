import sys
import pathlib
import unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'tools'))
from chat_loop import run_chat
from chat_tools import Tool, Dispatcher


class ChatLoopTest(unittest.TestCase):
    def setUp(self):
        self.input = [{'role': 'user', 'content': 'What is 2+3?'}]
        self.called = []
        def handler(a):
            self.called.append(a)
            return a['x'] + a['y']
        self.dispatch = Dispatcher([Tool('add', handler, lambda a: set(a)=={'x','y'} and all(type(v) is int for v in a.values()))], lambda *_: True)
        self.call = {'id': '1', 'function': {'name': 'add', 'arguments': '{"x":2,"y":3}'}}

    def test_complete_tool_roundtrip(self):
        def generate(history, tools):
            if len(history)==1:
                history[0]['content'] = 'changed copy'
                return {'role':'assistant', 'content':None, 'tool_calls':[self.call]}
            self.assertEqual(history[0]['content'], 'What is 2+3?')
            self.assertEqual(history[-1], {'role':'tool', 'tool_call_id':'1', 'content':'5'})
            return {'role':'assistant', 'content':'5'}
        result = run_chat(self.input, generate, self.dispatch, [{'name':'add'}])
        self.assertEqual(result[-1]['content'], '5')
        self.assertEqual(self.input, [{'role':'user', 'content':'What is 2+3?'}])
        self.assertEqual(len(self.called), 1)

    def test_limit_and_denial(self):
        response=lambda *_: {'role':'assistant', 'content':None, 'tool_calls':[self.call]}
        with self.assertRaises(RuntimeError):
            run_chat(self.input, response, self.dispatch, max_turns=1)
        self.assertEqual(len(self.called), 1)
        denied=Dispatcher([Tool('add', lambda _: None, lambda _: True)], lambda *_: False)
        with self.assertRaises(PermissionError):
            run_chat(self.input, response, denied)

    def test_bad_responses(self):
        for message in [None, {'role':'user','content':'bad'}, {'role':'assistant'}, {'role':'assistant','content':[]}, {'role':'assistant','content':'x','tool_calls':{}}]:
            with self.assertRaises(ValueError):
                run_chat(self.input, lambda *_,m=message:m, self.dispatch)

if __name__ == '__main__':
    unittest.main()
