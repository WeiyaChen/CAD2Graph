import unittest
from types import SimpleNamespace

from src.spatial.classifiers.llm_support import LLMJsonGateway


class FakeCompletions:
    def __init__(self):
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))]
        )


class LLMGatewayTests(unittest.TestCase):
    def test_glm_53_uses_bounded_low_effort_reasoning(self):
        completions = FakeCompletions()
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        gateway = LLMJsonGateway(client=client, model="GLM-5.3")
        self.assertEqual(gateway.ask("prompt"), "{}")
        self.assertEqual(completions.kwargs["max_tokens"], 4096)
        self.assertEqual(completions.kwargs["extra_body"], {
            "thinking": {"type": "enabled"}, "reasoning_effort": "low",
        })

    def test_non_glm_model_does_not_receive_vendor_extension(self):
        completions = FakeCompletions()
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        LLMJsonGateway(client=client, model="another-model").ask("prompt")
        self.assertNotIn("extra_body", completions.kwargs)

    def test_deepseek_v4_flash_disables_thinking_for_json_budget(self):
        for model in ("DeepSeek-V4-Flash", "DeepSeek-V4.1-Flash", "DeepSeek-V4-Flash-0731"):
            with self.subTest(model=model):
                completions = FakeCompletions()
                client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
                LLMJsonGateway(client=client, model=model).ask("prompt")
                self.assertEqual(
                    completions.kwargs["extra_body"],
                    {"thinking": {"type": "disabled"}},
                )


if __name__ == "__main__":
    unittest.main()
