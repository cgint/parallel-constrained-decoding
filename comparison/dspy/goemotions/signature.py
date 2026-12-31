"""GoEmotions multi-label emotion classification signature (28 canonical fields)."""
from __future__ import annotations

import dspy

# Label a text with all the emotions it expresses, from a fixed set of 28.
# The docstring below is the prompt instruction DSPy sends to the model. It is
# kept byte-identical to the historical prompt used by DSPyStructuredAdapter in
# comparison/multi_field/adapters.py (parity requirement 2026-10-02) even though
# a more descriptive instruction would be possible. The 28 fields and their
# descriptions are the canonical GoEmotions fields from
# comparison/multi_field/dataset.py (normalize), in the canonical emotions.txt
# order; multiple emotions can be present at once and neutral is a field like
# any other.


class GoEmotionsLabels(dspy.Signature):
    """Return every field as a native JSON value matching its declared type."""

    context: str = dspy.InputField(desc="Text to classify.")
    admiration: bool = dspy.OutputField(desc="Whether the text expresses admiration.")
    amusement: bool = dspy.OutputField(desc="Whether the text expresses amusement.")
    anger: bool = dspy.OutputField(desc="Whether the text expresses anger.")
    annoyance: bool = dspy.OutputField(desc="Whether the text expresses annoyance.")
    approval: bool = dspy.OutputField(desc="Whether the text expresses approval.")
    caring: bool = dspy.OutputField(desc="Whether the text expresses caring.")
    confusion: bool = dspy.OutputField(desc="Whether the text expresses confusion.")
    curiosity: bool = dspy.OutputField(desc="Whether the text expresses curiosity.")
    desire: bool = dspy.OutputField(desc="Whether the text expresses desire.")
    disappointment: bool = dspy.OutputField(desc="Whether the text expresses disappointment.")
    disapproval: bool = dspy.OutputField(desc="Whether the text expresses disapproval.")
    disgust: bool = dspy.OutputField(desc="Whether the text expresses disgust.")
    embarrassment: bool = dspy.OutputField(desc="Whether the text expresses embarrassment.")
    excitement: bool = dspy.OutputField(desc="Whether the text expresses excitement.")
    fear: bool = dspy.OutputField(desc="Whether the text expresses fear.")
    gratitude: bool = dspy.OutputField(desc="Whether the text expresses gratitude.")
    grief: bool = dspy.OutputField(desc="Whether the text expresses grief.")
    joy: bool = dspy.OutputField(desc="Whether the text expresses joy.")
    love: bool = dspy.OutputField(desc="Whether the text expresses love.")
    nervousness: bool = dspy.OutputField(desc="Whether the text expresses nervousness.")
    optimism: bool = dspy.OutputField(desc="Whether the text expresses optimism.")
    pride: bool = dspy.OutputField(desc="Whether the text expresses pride.")
    realization: bool = dspy.OutputField(desc="Whether the text expresses realization.")
    relief: bool = dspy.OutputField(desc="Whether the text expresses relief.")
    remorse: bool = dspy.OutputField(desc="Whether the text expresses remorse.")
    sadness: bool = dspy.OutputField(desc="Whether the text expresses sadness.")
    surprise: bool = dspy.OutputField(desc="Whether the text expresses surprise.")
    neutral: bool = dspy.OutputField(desc="Whether the text expresses neutral.")
