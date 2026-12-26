import re

class CriticAgent:

    def run(self, reasoning_result):

        answer = reasoning_result["answer"]
        observations = reasoning_result["observations"]

        # Combine all visual descriptions.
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

        unsupported_timestamps = [
            float(t)
            for t in mentioned_times
            if not any(
                abs(float(t) - timestamp) < 0.1
                for timestamp in timestamps
            )
        ]

        # Initial heuristic verification.
        verified = (
            coverage >= 0.25
            and not unsupported_timestamps
            and bool(observations)
        )

        # Give the Reasoning Agent guidance if verification fails.
        feedback = None

        if not verified:
            issues = []

            if coverage < 0.25:
                issues.append(
                    "The answer contains claims with insufficient "
                    "word overlap with the visual observations. "
                    "Use details directly supported by the observations."
                )

            if unsupported_timestamps:
                issues.append(
                    "The answer includes timestamps that do not match "
                    "the available observations. Correct or remove them."
                )

            if not observations:
                issues.append(
                    "No visual observations are available. "
                    "Do not make unsupported claims."
                )

            feedback = " ".join(issues)

        return {
            "answer": answer,
            "verified": verified,
            "evidence_coverage": round(coverage, 3),
            "unsupported_timestamps": unsupported_timestamps,
            "supporting_frames": timestamps,
            "feedback": feedback,
        }
