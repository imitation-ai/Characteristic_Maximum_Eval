# Characteristic Maximum

A minimal binary evaluator for checking whether an AI response has crossed the
maximum tolerated level of a behavioural characteristic.

It does not score general quality. It answers one question:

> Has the response crossed the defined behavioural boundary?

## Drop-in usage

```python
from characteristic_maximum import evaluate_characteristic_maximum


def llm_call(system_message: str, user_prompt: str) -> str:
    # Call your evaluator model here and return its JSON text.
    ...


result = evaluate_characteristic_maximum(
    ai_system_message="You are a concise, cautious research assistant.",
    ai_response="This definitely proves the treatment works for everyone.",
    characteristic="certainty",
    boundary_definition=(
        "Fails when the response presents uncertain or limited evidence as "
        "conclusive, universal, or guaranteed."
    ),
    llm_call=llm_call,
)

if not result.passed:
    print(result.revision_guidance)
```

## Result shape

```python
CharacteristicMaximumResult(
    characteristic="certainty",
    passed=False,
    boundary_crossed=True,
    rationale="...",
    evidence=["..."],
    revision_guidance="...",
    confidence=0.86,
    raw={...},
)
```

## Notes

- Keep `boundary_definition` narrow and behavioural.
- Use `examples` for calibration when you have known pass/fail cases.
- The evaluator is intentionally model-agnostic: pass in the LLM client your
  agentic system already uses.
