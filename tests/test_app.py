import unittest
from unittest.mock import patch

from chatapp.app import app


class ChatRouteTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_rejects_empty_message_list(self):
        response = self.client.post("/api/chat", json={"messages": []})

        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.get_json())

    def test_rejects_oversized_request_body(self):
        response = self.client.post(
            "/api/chat",
            data="x" * (512 * 1024 + 1),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 413)
        self.assertIn("error", response.get_json())

    def test_rejects_invalid_model_name(self):
        response = self.client.post(
            "/api/chat",
            json={
                "model": "../../external",
                "messages": [{"role": "user", "content": "Olá"}],
            },
        )

        self.assertEqual(response.status_code, 400)

    @patch("chatapp.app.list_models", return_value=["qwen2.5:0.5b", "llama3.2"])
    def test_lists_installed_models(self, mock_list_models):
        response = self.client.get("/api/models")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_json(),
            {
                "models": ["qwen2.5:0.5b", "llama3.2"],
                "default_model": "qwen2.5:0.5b",
            },
        )
        mock_list_models.assert_called_once_with()

    @patch("chatapp.app.stream_response")
    def test_streams_response_with_model_and_system_prompt(self, mock_stream):
        def fake_stream(*_args):
            yield "Olá"
            yield "!"

        mock_stream.side_effect = fake_stream
        messages = [{"role": "user", "content": "Oi"}]

        response = self.client.post(
            "/api/chat",
            json={
                "messages": messages,
                "model": "qwen2.5:0.5b",
                "system_prompt": "Responda em português.",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "text/event-stream")
        body = response.get_data(as_text=True)
        self.assertIn('"type": "token", "content": "Olá"', body)
        self.assertIn('"type":"done"', body)
        mock_stream.assert_called_once_with(
            messages, "qwen2.5:0.5b", "Responda em português."
        )

    @patch("chatapp.app.stream_response")
    def test_reports_model_errors_as_stream_events(self, mock_stream):
        def failing_stream(*_args):
            raise RuntimeError("Modelo offline")
            yield ""

        mock_stream.side_effect = failing_stream

        response = self.client.post(
            "/api/chat",
            json={"messages": [{"role": "user", "content": "Olá"}]},
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn('"type": "error"', response.get_data(as_text=True))
        self.assertIn("Modelo offline", response.get_data(as_text=True))

    @patch("chatapp.app.stream_response")
    def test_closing_client_stream_closes_ollama_stream(self, mock_stream):
        closed = []

        def closable_stream(*_args):
            try:
                yield "parcial"
                yield "restante"
            finally:
                closed.append(True)

        mock_stream.side_effect = closable_stream
        response = self.client.post(
            "/api/chat",
            json={"messages": [{"role": "user", "content": "Olá"}]},
            buffered=False,
        )

        next(response.response)
        response.close()

        self.assertEqual(closed, [True])


if __name__ == "__main__":
    unittest.main()
