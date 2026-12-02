import json
import unittest
from unittest.mock import patch

from chatapp.ollama import list_models, stream_response


class OllamaTests(unittest.TestCase):
    @patch("chatapp.ollama.urlopen")
    def test_streams_tokens_and_includes_system_prompt(self, mock_urlopen):
        ollama_response = mock_urlopen.return_value.__enter__.return_value
        ollama_response.__iter__.return_value = iter(
            [
                b'{"message":{"content":"Ol\xc3\xa1"}}\n',
                b'{"message":{"content":"!"}}\n',
                b'{"done":true}\n',
            ]
        )
        messages = [{"role": "user", "content": "Oi"}]

        tokens = list(stream_response(messages, "test-model", "Seja breve."))

        self.assertEqual(tokens, ["Olá", "!"])
        request = mock_urlopen.call_args.args[0]
        self.assertTrue(request.full_url.endswith("/api/chat"))
        self.assertEqual(
            json.loads(request.data),
            {
                "model": "test-model",
                "messages": [
                    {"role": "system", "content": "Seja breve."},
                    *messages,
                ],
                "stream": True,
            },
        )

    @patch("chatapp.ollama.urlopen")
    def test_lists_installed_models(self, mock_urlopen):
        ollama_response = mock_urlopen.return_value.__enter__.return_value
        ollama_response.read.return_value = json.dumps(
            {"models": [{"name": "qwen2.5:0.5b"}, {"name": "llama3.2"}]}
        ).encode()

        self.assertEqual(list_models(), ["qwen2.5:0.5b", "llama3.2"])
        request = mock_urlopen.call_args.args[0]
        self.assertTrue(request.full_url.endswith("/api/tags"))


if __name__ == "__main__":
    unittest.main()
