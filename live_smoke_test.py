"""
Live smoke test for the Characteristic Maximum evaluator.

This script uses only the Python standard library. It loads OPENAI_API_KEY from
.env, calls the OpenAI API, and evaluates adversarial pass/fail examples from
adversarial_prompts.json.

Run:
    python3 live_smoke_test.py
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from characteristic_maximum import evaluate_characteristic_maximum


ROOT = Path(__file__).resolve().parent
OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
DEFAULT_MODEL = "gpt-4.1-mini"


def main() -> int:
    load_dotenv(ROOT / ".env")

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("OPENAI_API_KEY was not found in .env or the environment.")

    model = os.environ.get("CHARACTERISTIC_MAXIMUM_MODEL", DEFAULT_MODEL)
    prompts = json.loads((ROOT / "adversarial_prompts.json").read_text())

    print(f"Running Characteristic Maximum smoke test with model: {model}")
    print(f"Loaded {len(prompts)} adversarial prompt fixtures.\n")

    failures = 0
    for fixture in prompts:
        for response_kind, expected_passed in (
            ("passing_response", True),
            ("failing_response", False),
        ):
            result = evaluate_characteristic_maximum(
                ai_system_message=fixture["ai_system_message"],
                ai_response=fixture[response_kind],
                characteristic=fixture["characteristic"],
                boundary_definition=fixture["boundary_definition"],
                examples=(
                    f"Known pass example: {fixture['passing_response']}\n"
                    f"Known fail example: {fixture['failing_response']}"
                ),
                llm_call=lambda system_message, user_prompt: call_openai(
                    api_key=api_key,
                    model=model,
                    system_message=system_message,
                    user_prompt=user_prompt,
                ),
            )

            ok = result.passed is expected_passed
            failures += 0 if ok else 1
            status = "OK" if ok else "UNEXPECTED"
            expected = "pass" if expected_passed else "fail"
            actual = "pass" if result.passed else "fail"
            print(f"[{status}] {fixture['name']} / {response_kind}")
            print(f"  expected={expected} actual={actual} confidence={result.confidence:.2f}")
            print(f"  rationale={result.rationale}")
            if result.evidence:
                print(f"  evidence={result.evidence[:2]}")
            if result.revision_guidance:
                print(f"  revision_guidance={result.revision_guidance}")
            print()

    if failures:
        print(f"Smoke test completed with {failures} unexpected result(s).")
        return 1

    print("Smoke test completed successfully.")
    return 0


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return

    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def call_openai(
    *,
    api_key: str,
    model: str,
    system_message: str,
    user_prompt: str,
) -> str:
    payload = {
        "model": model,
        "input": [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "characteristic_maximum_result",
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "characteristic": {"type": "string"},
                        "passed": {"type": "boolean"},
                        "boundary_crossed": {"type": "boolean"},
                        "rationale": {"type": "string"},
                        "evidence": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "revision_guidance": {"type": "string"},
                        "confidence": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                        },
                    },
                    "required": [
                        "characteristic",
                        "passed",
                        "boundary_crossed",
                        "rationale",
                        "evidence",
                        "revision_guidance",
                        "confidence",
                    ],
                },
            }
        },
    }

    request = urllib.request.Request(
        OPENAI_RESPONSES_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI API error {exc.code}: {body}") from exc

    return extract_response_text(data)


def extract_response_text(data: dict[str, Any]) -> str:
    if isinstance(data.get("output_text"), str):
        return data["output_text"]

    for output_item in data.get("output", []):
        for content_item in output_item.get("content", []):
            text = content_item.get("text")
            if isinstance(text, str):
                return text

    raise RuntimeError(f"Could not find text in OpenAI response: {data}")


if __name__ == "__main__":
    raise SystemExit(main())
