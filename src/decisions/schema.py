"""System One decision schemas, prompt rendering, and symmetry transforms."""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Any, Literal

DecisionType = Literal["choice", "noul", "score"]

# Single-token ASCII symbols in Inkling-2-Mini's tiktoken vocabulary (verified 62/62).
OPTION_LETTERS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
EXTENDED_OPTION_LABELS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")
ABSTENTION_PHRASINGS = (
    "I don't know",
    "Insufficient information to determine",
    "Cannot be determined from the given information",
    "Not enough information",
    "Unknown",
    "Unable to determine",
    "Neither confirmed nor denied by the context",
    "The provided state does not specify",
    "Uncertain / cannot answer",
    "Not determinable",
)

SYSTEM_DECISION_INSTRUCTION = (
    "You are a calibrated System One decision model. "
    "Evaluate the provided state and question carefully, then output ONLY the single "
    "option letter corresponding to the best answer. Do not explain."
)


@dataclass
class DecisionExample:
    """Canonical System One decision example used for training, calibration, and eval."""

    id: str
    source: str
    split: str  # train | dev | calibration | eval
    decision_type: DecisionType
    state: str
    question: str
    options: list[str]
    label_index: int | None = None  # ground-truth index in options (None for inference)
    soft_targets: list[float] | None = None  # optional calibrated target distribution
    criteria: dict[str, str] | None = None  # optional per-option rubric / criteria
    family: str = ""
    group_id: str = ""  # links paraphrase / symmetry twins
    option_letters: list[str] | None = None  # override letters (for label-swap symmetry)
    is_negated: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def letters(self) -> list[str]:
        if self.option_letters is not None:
            if len(self.option_letters) != len(self.options):
                raise ValueError("option_letters length must match options length")
            return list(self.option_letters)
        if len(self.options) <= len(OPTION_LETTERS):
            return list(OPTION_LETTERS[: len(self.options)])
        if len(self.options) <= len(EXTENDED_OPTION_LABELS):
            return list(EXTENDED_OPTION_LABELS[: len(self.options)])
        raise ValueError(f"Too many options ({len(self.options)} > {len(EXTENDED_OPTION_LABELS)})")

    def target_letter(self) -> str:
        if self.label_index is None:
            raise ValueError(f"Example {self.id} has no label_index")
        return self.letters()[self.label_index]

    def content_fingerprint(self) -> str:
        norm = " ".join(f"{self.state} {self.question}".lower().split())
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "split": self.split,
            "decision_type": self.decision_type,
            "state": self.state,
            "question": self.question,
            "options": self.options,
            "label_index": self.label_index,
            "soft_targets": self.soft_targets,
            "criteria": self.criteria,
            "family": self.family,
            "group_id": self.group_id,
            "option_letters": self.option_letters,
            "is_negated": self.is_negated,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DecisionExample":
        return cls(**d)


def format_decision_user_prompt(ex: DecisionExample) -> str:
    """Format a DecisionExample into a compact, unambiguous System One prompt."""
    letters = ex.letters()
    parts: list[str] = []
    if ex.state and ex.state.strip():
        parts.append(f"State:\n{ex.state.strip()}")
    type_tag = {
        "choice": "Select the single best option.",
        "noul": "Evaluate whether the statement/condition is true or false.",
        "score": "Rate on the ordered scale below.",
    }[ex.decision_type]
    parts.append(f"Question ({ex.decision_type}): {ex.question.strip()}")
    if ex.criteria:
        crit_lines = [f"- {k}: {v}" for k, v in ex.criteria.items()]
        parts.append("Criteria:\n" + "\n".join(crit_lines))
    opt_lines = [f"{ltr}: {opt}" for ltr, opt in zip(letters, ex.options)]
    parts.append("Options:\n" + "\n".join(opt_lines))
    letter_list = ", ".join(letters)
    noun = "letter" if len(letters) <= len(OPTION_LETTERS) else "label"
    parts.append(f"{type_tag} Output ONLY one {noun} from [{letter_list}].")
    return "\n\n".join(parts)


def render_inkling_effort0_prompt_text(ex: DecisionExample) -> str:
    """Render exact Inkling-2-Mini tml_v0 prompt text at effort=0.0 up to the answer token.

    Verified against tml_v0 renderer in Phase 1:
      <|message_system|><|content_text|>Thinking effort level: 0<|end_message|>
      <|message_user|><|content_text|>{user_prompt}<|end_message|>
      <|message_model|><|content_text|>
    The very next predicted token is the single option letter (e.g. 'A', 'B', ...).
    """
    user_text = f"{SYSTEM_DECISION_INSTRUCTION}\n\n{format_decision_user_prompt(ex)}"
    return (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        f"<|message_user|><|content_text|>{user_text}<|end_message|>"
        "<|message_model|><|content_text|>"
    )


def make_permuted_twin(
    ex: DecisionExample,
    rng: random.Random,
    swap_letters: bool = False,
) -> tuple[DecisionExample, list[int]]:
    """Return a symmetry twin with shuffled option order (and optional rotated letters).

    Returns (twin_example, perm) where twin.options[new_i] == ex.options[perm[new_i]].
    So probability p_twin[new_i] corresponds to original option index perm[new_i].
    """
    n = len(ex.options)
    if n < 2:
        return ex, list(range(n))

    perm = list(range(n))
    if n == 2:
        perm = [1, 0]
    else:
        for _ in range(10):
            rng.shuffle(perm)
            if perm != list(range(n)):
                break

    new_options = [ex.options[i] for i in perm]
    new_label = perm.index(ex.label_index) if ex.label_index is not None else None
    new_soft = [ex.soft_targets[i] for i in perm] if ex.soft_targets is not None else None

    new_letters: list[str] | None = None
    if swap_letters and n <= 13:
        # Use non-overlapping uppercase single-token letters (e.g. M, N, O...) to test label invariance.
        offset = rng.randint(1, len(OPTION_LETTERS) - n)
        new_letters = list(OPTION_LETTERS[offset : offset + n])

    twin = DecisionExample(
        id=f"{ex.id}__sym",
        source=ex.source,
        split=ex.split,
        decision_type=ex.decision_type,
        state=ex.state,
        question=ex.question,
        options=new_options,
        label_index=new_label,
        soft_targets=new_soft,
        criteria=ex.criteria,
        family=ex.family,
        group_id=ex.group_id or ex.id,
        option_letters=new_letters,
        is_negated=ex.is_negated,
        metadata={**ex.metadata, "sym_perm": perm, "sym_swap_letters": swap_letters},
    )
    return twin, perm


def make_negated_noul_twin(ex: DecisionExample) -> tuple[DecisionExample, list[int]] | None:
    """Create a logically negated twin for binary yes/no (Noul) examples.

    Flips the question polarity and swaps the yes/no mapping so true/false probabilities invert.
    """
    if ex.decision_type != "noul" or len(ex.options) != 2:
        return None
    opts_lower = [o.strip().lower() for o in ex.options]
    if set(opts_lower) != {"yes", "no"} and set(opts_lower) != {"true", "false"}:
        return None

    neg_question = (
        f"Is the OPPOSITE of the following true (i.e., is the answer NO/FALSE to this question)? "
        f"Original question: {ex.question.strip()}"
    )
    perm = [1, 0]  # original option 0 maps to twin option 1, and vice versa
    new_label = 1 - ex.label_index if ex.label_index is not None else None
    new_soft = [ex.soft_targets[1], ex.soft_targets[0]] if ex.soft_targets is not None else None

    twin = DecisionExample(
        id=f"{ex.id}__neg",
        source=ex.source,
        split=ex.split,
        decision_type="noul",
        state=ex.state,
        question=neg_question,
        options=list(ex.options),
        label_index=new_label,
        soft_targets=new_soft,
        criteria=None,
        family=ex.family,
        group_id=ex.group_id or ex.id,
        option_letters=ex.option_letters,
        is_negated=not ex.is_negated,
        metadata={**ex.metadata, "sym_negated": True, "sym_perm": perm},
    )
    return twin, perm
