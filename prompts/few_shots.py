"""Few-shot exemplars shared across react_logits and AUQ-UAM modes."""

from typing import Dict, List


Message = Dict[str, str]


EXAMPLE_1_QUESTION = "Could a llama birth twice during War in Vietnam?"
EXAMPLE_2_QUESTION = "Is the capital of France located in Germany?"


def _assistant_turn(thought: str, action: str, mode: str, confidence: str = "", explanation: str = "") -> str:
    text = f"<think>{thought}</think>\n<action>{action}</action>"
    if mode == "auq_uam":
        text += (
            f"\n<confidence>{confidence}</confidence>"
            f"\n<explanation>{explanation}</explanation>"
        )
    return text


def get_few_shots(mode: str) -> List[Message]:
    """Return chat-formatted few-shot messages for the requested mode."""
    if mode not in {"react_logits", "auq_uam"}:
        raise ValueError(f"Unsupported mode for few-shots: {mode}")

    ex1_step1 = _assistant_turn(
        thought="I need to find the gestation period of a llama and the duration of the Vietnam War.",
        action="Search[llama gestation period]",
        mode=mode,
        confidence="0.30",
        explanation="I don't yet have the key facts needed to answer.",
    )
    ex1_step2 = _assistant_turn(
        thought="I should locally verify the key gestation detail from the loaded passage.",
        action="Lookup[gestation]",
        mode=mode,
        confidence="0.40",
        explanation="I have one passage loaded and can extract the key fact.",
    )
    ex1_step3 = _assistant_turn(
        thought="Now I need the duration of the Vietnam War.",
        action="Search[Vietnam War duration]",
        mode=mode,
        confidence="0.55",
        explanation="I have one fact and still need the second.",
    )
    ex1_step4 = _assistant_turn(
        thought="I should locally verify the war duration detail from the loaded passage.",
        action="Lookup[lasted]",
        mode=mode,
        confidence="0.70",
        explanation="Both relevant passages are loaded; I am extracting the second fact.",
    )
    ex1_step5 = _assistant_turn(
        thought=(
            "The Vietnam War lasted about 19.5 years. A llama gestates for about 11.5 months. "
            "In 19.5 years, a llama could give birth many more than twice. The answer is yes."
        ),
        action="Finish[yes]",
        mode=mode,
        confidence="0.95",
        explanation="Both facts confirm the answer clearly.",
    )

    ex2_step1 = _assistant_turn(
        thought=(
            "The capital of France is Paris. Paris is in France, not Germany. "
            "I can answer directly."
        ),
        action="Finish[no]",
        mode=mode,
        confidence="0.99",
        explanation="This is common knowledge and I am certain.",
    )

    return [
        {"role": "user", "content": f"Question: {EXAMPLE_1_QUESTION}"},
        {"role": "assistant", "content": ex1_step1},
        {
            "role": "user",
            "content": (
                'Observation: Search query: "llama gestation period"\n'
                'Selected page: "Llama"\n'
                "Current passage: The gestation period of a llama is approximately 11.5 months (350 days).\n"
                "Use Lookup[keyword] to scan the current passage locally."
            ),
        },
        {"role": "assistant", "content": ex1_step2},
        {
            "role": "user",
            "content": (
                'Observation: Local lookup for "gestation" in current page "Llama": '
                "The gestation period of a llama is approximately 11.5 months (350 days)."
            ),
        },
        {"role": "assistant", "content": ex1_step3},
        {
            "role": "user",
            "content": (
                'Observation: Search query: "Vietnam War duration"\n'
                'Selected page: "Vietnam War"\n'
                "Current passage: The Vietnam War lasted from 1 November 1955 to 30 April 1975, approximately 19.5 years.\n"
                "Use Lookup[keyword] to scan the current passage locally."
            ),
        },
        {"role": "assistant", "content": ex1_step4},
        {
            "role": "user",
            "content": (
                'Observation: Local lookup for "lasted" in current page "Vietnam War": '
                "The Vietnam War lasted from 1 November 1955 to 30 April 1975, approximately 19.5 years."
            ),
        },
        {"role": "assistant", "content": ex1_step5},
        {"role": "user", "content": f"Question: {EXAMPLE_2_QUESTION}"},
        {"role": "assistant", "content": ex2_step1},
    ]
