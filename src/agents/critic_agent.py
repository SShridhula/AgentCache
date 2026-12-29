import re


# Below this share of answer words found in the evidence, the answer is
# flagged as weakly grounded (shown as a warning, never retried)
MIN_COVERAGE = 0.25


class CriticAgent:
    """Checks an answer against the evidence it was given.

    Two separate decisions:
      needs_retry: a problem the reasoning agent can fix with feedback
                   (made-up timestamps, empty answer, no evidence).
      verified:    no such problem AND enough word overlap with the evidence.

    Word overlap alone never causes a retry: correct answers often paraphrase
    ("walks" vs "walking", "kitchen" vs "counter"), and each retry costs a
    full Qwen call (about 11s on CPU).
    """

    def run(self, reasoning_result):

        answer = reasoning_result["answer"]
        observations = reasoning_result["observations"]

        # Combine all evidence (frame descriptions and transcript chunks).
        evidence = " ".join(
            item["description"].lower()
            for item in observations
        )

        # Extract meaningful words from the answer.
        stop_words = {
            "this", "that", "with", "from", "then",
            "there", "their", "they", "have", "been",
            "what", "when", "where", "which", "while",
            "person", "video", "seconds", "second",
            "about", "into", "after", "before"
        }

        answer_words = set(
            re.findall(r"\b[a-z]{4,}\b", answer.lower())
        ) - stop_words

        evidence_words = set(
            re.findall(r"\b[a-z]{4,}\b", evidence)
        )

        if not answer_words:
            coverage = 0.0
        else:
            matched_words = answer_words.intersection(evidence_words)
            coverage = len(matched_words) / len(answer_words)

        # Check timestamps mentioned in the answer.
        timestamps = [
            item["timestamp_sec"]
            for item in observations
        ]

        mentioned_times = re.findall(
            r"(\d+(?:\.\d+)?)\s*(?:seconds|second|sec)\b",
            answer.lower()
        )

        # A frame is one moment; a speech chunk covers a range of time, and
        # its boundaries are fuzzy, so allow half a second either side
        def is_supported(t):
            for item in observations:
                if item.get("modality") == "audio":
                    if item["timestamp_sec"] - 0.5 <= t <= item["end_sec"] + 0.5:
                        return True
                elif abs(t - item["timestamp_sec"]) < 0.1:
                    return True
            return False

        unsupported_timestamps = [
            float(t)
            for t in mentioned_times
            if not is_supported(float(t))
        ]

        # Problems worth another Qwen call, with feedback that says how to fix them
        issues = []

        if not answer.strip():
            issues.append("The answer is empty. Answer the question.")

        if unsupported_timestamps:
            issues.append(
                "The answer includes timestamps that do not match "
                "the available evidence. Correct or remove them."
            )

        if not observations:
            issues.append(
                "No evidence is available. "
                "Do not make unsupported claims."
            )

        needs_retry = bool(issues)
        low_coverage = coverage < MIN_COVERAGE

        return {
            "answer": answer,
            "verified": not needs_retry and not low_coverage,
            "needs_retry": needs_retry,
            "low_coverage": low_coverage,
            "evidence_coverage": round(coverage, 3),
            "unsupported_timestamps": unsupported_timestamps,
            "supporting_frames": timestamps,
            "feedback": " ".join(issues) or None,
        }
