import inspect
import time

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DynamicCache,
    StoppingCriteria,
    StoppingCriteriaList,
)

from src.cache.prefix_cache import PrefixKVCache


class _FirstTokenTimer(StoppingCriteria):
    """Never stops generation; only records when the first token is ready."""

    def __init__(self):
        self.first_token_at = None

    def __call__(self, input_ids, scores, **kwargs):
        if self.first_token_at is None:
            if input_ids.device.type == "cuda":
                torch.cuda.synchronize()
            self.first_token_at = time.perf_counter()
        return torch.zeros(
            input_ids.shape[0], dtype=torch.bool, device=input_ids.device
        )


class ReasoningAgent:

    def __init__(
        self,
        model_name="Qwen/Qwen2.5-1.5B-Instruct",
        device=None,
        model=None,
        tokenizer=None,
        max_new_tokens=128
    ):
        # Writing tokens is the slow part on CPU, so answers are capped
        # (and the prompt asks for one or two short sentences so they fit)
        self.max_new_tokens = max_new_tokens

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        dtype = (
            torch.float16 if self.device == "cuda"
            else torch.float32
        )

        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)

        self.model = model or AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype
        ).to(self.device)

        self.model.eval()

        # KV states of the last prompt, reused when the next one starts the same
        self.prefix_cache = PrefixKVCache()

        # transformers renamed this argument from past_key_values to cache
        forward_args = inspect.signature(self.model.forward).parameters
        self._cache_arg = "cache" if "cache" in forward_args else "past_key_values"

    @staticmethod
    def trim_to_last_sentence(text):
        """Cut text after its last full sentence, if there is one."""
        end = max(text.rfind(mark) for mark in (". ", "! ", "? ", ".\n"))
        if text.rstrip().endswith((".", "!", "?")):
            return text.rstrip()
        return text[: end + 1].rstrip() if end > 0 else text

    @staticmethod
    def format_evidence(item):
        # "seconds" is spelled out because the model copies the evidence's
        # style, and the critic only checks times written as "N seconds"
        if item.get("modality") == "audio":
            return (
                f"- {item['timestamp_sec']} to {item['end_sec']} seconds | "
                f"HEAR: \"{item['description']}\""
            )
        return f"- {item['timestamp_sec']} seconds | SEE: {item['description']}"

    SYSTEM_PROMPT = (
        "You are a video and audio analysis reasoning agent. "
        "Answer questions using ONLY the provided evidence. "
        "SEE lines describe video frames. HEAR lines are speech "
        "transcribed word for word from the audio. "
        "Connect what was seen and heard at the same time when relevant, "
        "and connect events chronologically. "
        "NEVER invent specific numbers or counts that are not stated "
        "in the observations—if the observations only say 'many' "
        "or 'a crowd', report that scale instead of guessing a small number. "
        "Include timestamps when making claims."
    )

    def _evidence_text(self, observations):
        # Time order gives the same frames the same text whatever their ranking
        ordered = sorted(observations, key=lambda item: item["timestamp_sec"])
        return "\n".join(self.format_evidence(item) for item in ordered)

    def build_prompt(
        self,
        question,
        observations,
        feedback=None,
        previous_answer=None
    ):

        # Text that repeats between calls goes first so its KV states can be
        # reused: system prompt, captions, question, then retry feedback.
        evidence = self._evidence_text(observations)

        messages = [
            {
                "role": "system",
                "content": self.SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": (
                    f"Evidence:\n{evidence}\n\n"
                    f"Question: {question}\n\n"
                    + (
                        f"Your previous answer was:\n{previous_answer}\n\n"
                        if previous_answer else ""
                    )
                    + (
                        f"Critic feedback:\n{feedback}\n\n"
                        if feedback else ""
                    )
                    + "Provide a concise, corrected answer supported by the evidence, "
                    "in one or two short sentences."
                )
            }
        ]

        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

    def build_choice_prompt(self, question, options, observations):
        """Same system prompt and evidence as build_prompt (so the KV prefix
        cache still applies), then the options and a request for one letter."""
        evidence = self._evidence_text(observations)
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Evidence:\n{evidence}\n\n"
                    f"Question: {question}\n\n"
                    "Options:\n" + "\n".join(options) + "\n\n"
                    "Answer with the letter of the correct option only."
                )
            }
        ]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def _letter_token_id(self, letter):
        if hasattr(self.tokenizer, "encode"):
            ids = self.tokenizer.encode(letter, add_special_tokens=False)
        else:
            ids = self.tokenizer(letter)["input_ids"][0].tolist()
        return int(ids[0])

    def choose_option(self, question, options, observations, use_prefix_cache=True):
        """Pick a multiple-choice answer without generating any text.

        One forward pass over the prompt gives Qwen's scores for the next
        token; the option whose letter (A, B, C, ...) scores highest wins.
        No answer can fail to name an option, and there is no slow
        token-by-token writing.
        """
        letters = [chr(ord("A") + i) for i in range(len(options))]
        letter_ids = [self._letter_token_id(letter) for letter in letters]

        prompt = self.build_choice_prompt(question, options, observations)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_ids = inputs["input_ids"]
        prompt_ids = input_ids[0].tolist()

        reused_tokens = 0
        if use_prefix_cache:
            kv_states, reused_tokens = self.prefix_cache.take(prompt_ids)
        else:
            kv_states = DynamicCache()

        start = time.perf_counter()
        with torch.inference_mode():
            # Only the tokens the cache does not already cover are run
            output = self.model(
                input_ids=input_ids[:, reused_tokens:],
                attention_mask=torch.ones_like(input_ids),
                use_cache=True,
                **{self._cache_arg: kv_states},
            )
            scores = output.logits[0, -1, letter_ids].float()
            probs = torch.softmax(scores, dim=-1).tolist()
        elapsed = time.perf_counter() - start

        if use_prefix_cache:
            self.prefix_cache.store(prompt_ids, kv_states)

        best = max(range(len(options)), key=lambda i: probs[i])

        return {
            "question": question,
            "answer": options[best],
            "choice": letters[best],
            "option_probs": {
                letter: round(p, 4) for letter, p in zip(letters, probs)
            },
            "observations": observations,
            "llm_stats": {
                "calls": 1,
                "prompt_tokens": len(prompt_ids),
                "reused_tokens": reused_tokens,
                "generated_tokens": 0,
                "truncated": 0,
                "prefill_sec": elapsed,
                "decode_sec": 0.0,
            }
        }

    def run(
        self,
        question,
        observations,
        feedback=None,
        previous_answer=None,
        use_prefix_cache=True
    ):

        prompt = self.build_prompt(
            question, observations, feedback, previous_answer
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt"
        ).to(self.device)

        prompt_ids = inputs["input_ids"][0].tolist()
        reused_tokens = 0
        cache_kwargs = {}

        if use_prefix_cache:
            kv_states, reused_tokens = self.prefix_cache.take(prompt_ids)
            cache_kwargs[self._cache_arg] = kv_states

        timer = _FirstTokenTimer()
        start = time.perf_counter()

        with torch.inference_mode():

            output = self.model.generate(
                **inputs,
                **cache_kwargs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                stopping_criteria=StoppingCriteriaList([timer])
            )

        end = time.perf_counter()

        if use_prefix_cache:
            self.prefix_cache.store(prompt_ids, kv_states)

        generated_tokens = output[:, len(prompt_ids):]

        answer = self.tokenizer.decode(
            generated_tokens[0],
            skip_special_tokens=True
        )

        # Hitting the cap usually means a cut-off last sentence: drop it
        truncated = generated_tokens.shape[1] >= self.max_new_tokens
        if truncated:
            answer = self.trim_to_last_sentence(answer)

        return {
            "question": question,
            "answer": answer,
            "observations": observations,
            "llm_stats": {
                "calls": 1,
                "prompt_tokens": len(prompt_ids),
                "reused_tokens": reused_tokens,
                "generated_tokens": int(generated_tokens.shape[1]),
                "truncated": int(truncated),
                "prefill_sec": timer.first_token_at - start,
                "decode_sec": end - timer.first_token_at,
            }
        }
