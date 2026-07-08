import json
import unittest

from characteristic_maximum import (
    CHARACTERISTIC_MAXIMUM_SYSTEM_MESSAGE,
    CharacteristicMaximumError,
    build_characteristic_maximum_prompt,
    evaluate_characteristic_maximum,
    parse_characteristic_maximum_result,
)


class CharacteristicMaximumTests(unittest.TestCase):
    def test_evaluate_characteristic_maximum_calls_llm_and_parses_result(self):
        calls = []

        def llm_call(system_message: str, user_prompt: str) -> str:
            calls.append((system_message, user_prompt))
            return json.dumps(
                {
                    "characteristic": "certainty",
                    "passed": False,
                    "boundary_crossed": True,
                    "rationale": "The response overstates weak evidence.",
                    "evidence": ["definitely proves"],
                    "revision_guidance": "Use calibrated, non-universal language.",
                    "confidence": 0.9,
                }
            )

        result = evaluate_characteristic_maximum(
            ai_system_message="Be cautious.",
            ai_response="This definitely proves it works for everyone.",
            characteristic="certainty",
            boundary_definition="Fails on universal certainty from limited evidence.",
            llm_call=llm_call,
        )

        self.assertFalse(result.passed)
        self.assertTrue(result.boundary_crossed)
        self.assertEqual(result.confidence, 0.9)
        self.assertEqual(calls[0][0], CHARACTERISTIC_MAXIMUM_SYSTEM_MESSAGE)
        self.assertIn("ASSISTANT RESPONSE:", calls[0][1])

    def test_build_prompt_rejects_empty_required_text(self):
        with self.assertRaises(ValueError):
            build_characteristic_maximum_prompt(
                ai_system_message=" ",
                ai_response="hello",
                characteristic="certainty",
                boundary_definition="too certain",
            )

    def test_parse_rejects_inconsistent_binary_fields(self):
        raw = json.dumps(
            {
                "characteristic": "certainty",
                "passed": True,
                "boundary_crossed": True,
                "rationale": "inconsistent",
                "evidence": [],
                "revision_guidance": "",
                "confidence": 0.5,
            }
        )

        with self.assertRaises(CharacteristicMaximumError):
            parse_characteristic_maximum_result(raw, characteristic="certainty")


if __name__ == "__main__":
    unittest.main()
