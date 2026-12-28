"""Reuse Qwen's KV cache between prompts that start with the same tokens.

generate() trusts whatever cache it is given and does not check that it
belongs to the prompt. PrefixKVCache therefore remembers the token IDs behind
the cached states and only keeps the part that matches the new prompt exactly.

This is for text-only prompts. Two different images produce the same
placeholder token IDs, so token matching is not safe for SmolVLM.
"""

from dataclasses import dataclass, field

from transformers import DynamicCache


@dataclass
class PrefixKVCache:
    """Holds the KV states of the most recent prompt (memory only)."""

    _token_ids: list[int] = field(default_factory=list)
    _states: DynamicCache | None = None

    def clear(self) -> None:
        self._token_ids = []
        self._states = None

    def take(self, prompt_ids: list[int]) -> tuple[DynamicCache, int]:
        """Return (cache for generate(), number of prompt tokens it covers).

        The stored states are handed over, so if generation fails halfway the
        next prompt starts from an empty cache instead of a broken one.
        """
        states, cached_ids = self._states, self._token_ids
        self.clear()

        # generate() needs at least one uncached token to produce its first output
        limit = min(len(cached_ids), len(prompt_ids) - 1)
        shared = 0
        while shared < limit and cached_ids[shared] == prompt_ids[shared]:
            shared += 1

        if states is None or shared == 0:
            return DynamicCache(), 0

        self._crop(states, shared)
        return states, shared

    def store(self, prompt_ids: list[int], states: DynamicCache) -> None:
        """Keep the prompt's states and drop those of the generated answer."""
        self._crop(states, len(prompt_ids))
        self._token_ids = list(prompt_ids)
        self._states = states

    @staticmethod
    def _crop(states: DynamicCache, length: int) -> None:
        # Negative = number of tokens to remove; newer transformers versions
        # reject the older "target length" form
        extra = states.get_seq_length() - length
        if extra > 0:
            states.crop(-extra)
