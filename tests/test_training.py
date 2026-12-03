import unittest

from chatapp.training import (
    MAX_EXAMPLES,
    TrainingRequestError,
    resolve_base_model,
    validate_examples,
)


class TrainingValidationTests(unittest.TestCase):
    def test_resolves_supported_qwen_and_llama_tags(self):
        self.assertEqual(
            resolve_base_model("qwen2.5:0.5b"),
            "Qwen/Qwen2.5-0.5B-Instruct",
        )
        self.assertEqual(
            resolve_base_model("llama3.2:1b"),
            "meta-llama/Llama-3.2-1B-Instruct",
        )
        self.assertEqual(
            resolve_base_model("llama3.2:latest"),
            "meta-llama/Llama-3.2-3B-Instruct",
        )

    def test_rejects_unmapped_models(self):
        self.assertIsNone(resolve_base_model("custom-model:latest"))
        self.assertIsNone(resolve_base_model("qwen2.5:14b"))

    def test_requires_at_least_three_complete_examples(self):
        with self.assertRaises(TrainingRequestError):
            validate_examples([{"question": "Oi", "answer": "Olá"}] * 2)

        with self.assertRaises(TrainingRequestError):
            validate_examples(
                [
                    {"question": "Oi", "answer": "Olá"},
                    {"question": "", "answer": "Resposta"},
                    {"question": "Pergunta", "answer": "Resposta"},
                ]
            )

    def test_accepts_trimmed_examples_within_limits(self):
        examples = [
            {"question": f" Pergunta {index} ", "answer": f" Resposta {index} "}
            for index in range(3)
        ]

        self.assertEqual(
            validate_examples(examples),
            [
                {"question": "Pergunta 0", "answer": "Resposta 0"},
                {"question": "Pergunta 1", "answer": "Resposta 1"},
                {"question": "Pergunta 2", "answer": "Resposta 2"},
            ],
        )

    def test_rejects_oversized_example_set(self):
        examples = [
            {"question": "q" * 3000, "answer": "a" * 3000}
            for _ in range(MAX_EXAMPLES)
        ]
        with self.assertRaises(TrainingRequestError):
            validate_examples(examples)


if __name__ == "__main__":
    unittest.main()
