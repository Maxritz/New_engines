import importlib.util
import pathlib
import unittest

path = pathlib.Path(__file__).resolve().parents[1] / 'tools' / 'render_chat_jinja.py'
spec = importlib.util.spec_from_file_location('chat_jinja', path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class TestChatJinja(unittest.TestCase):
    def test_real_qwen_template(self):
        evidence = path.parents[1] / 'docs/evidence/run48/gguf-inspect.txt'
        template = evidence.read_text().split('meta tokenizer.chat_template [8] = ', 1)[1].split('meta general.quantization_version', 1)[0]
        messages = [{'role':'system','content':'Be precise.'}, {'role':'user','content':'Hi'}, {'role':'assistant','content':'<think>private</think>\nHello'}, {'role':'user','content':'你好'}]
        out = mod.render({'template':template, 'messages':messages, 'variables':{'add_generation_prompt':True,'enable_thinking':False}})
        expected = '<|im_start|>system\nBe precise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello<|im_end|>\n<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        self.assertEqual(out, expected)

    def test_tools_multimodal_and_variables(self):
        req = {'template': '{% for t in tools %}{{ t.name }}{% endfor %}|{% for m in messages %}{{ m.role }}:{% for part in m.content %}{{ part.type }}={{ part.text|default("[media]") }};{% endfor %}{% endfor %}|{{ add_generation_prompt }}',
               'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'What is it?'}, {'type': 'image', 'url': 'local-image'}]}],
               'tools': [{'name': 'search'}], 'variables': {'add_generation_prompt': True}}
        self.assertEqual(mod.render(req), 'search|user:text=What is it?;image=[media];|True')

    def test_no_code_escape(self):
        with self.assertRaises(Exception):
            mod.render({'template': '{{ messages.__class__.__mro__ }}', 'messages': [{'role': 'user', 'content': 'hi'}]})

    def test_raise_and_missing(self):
        with self.assertRaises(Exception):
            mod.render({'template': '{{ raise_exception("no") }}', 'messages': [{'role': 'user', 'content': 'hi'}]})
        self.assertEqual(mod.render({'template': '{{ missing_variable }}', 'messages': [{'role': 'user', 'content': 'hi'}]}), '')

    def test_reserved_variable(self):
        with self.assertRaises(ValueError):
            mod.render({'template': '', 'messages': [{'role': 'user', 'content': ''}], 'variables': {'messages': []}})

    def test_output_limit(self):
        with self.assertRaises(ValueError):
            mod.render({'template': '{{ "a" * 9000000 }}', 'messages': [{'role': 'user', 'content': ''}]})


if __name__ == '__main__':
    unittest.main()
