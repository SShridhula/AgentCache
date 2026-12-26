
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


class ReasoningAgent:

    def __init__(
        self,
        model_name="Qwen/Qwen2.5-1.5B-Instruct",
        device=None
    ):
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        dtype = (
            torch.float16 if self.device == "cuda"
            else torch.float32
        )

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype
        ).to(self.device)

        self.model.eval()

    def run(
        self,
        question,
        observations,
        feedback=None,
        previous_answer=None
    ):

        evidence = "\n".join(
            [
                f"Timestamp: {item['timestamp_sec']} seconds. "
                f"Observation: {item['description']}"
                for item in observations
            ]
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a video analysis reasoning agent. "
                    "Answer questions using ONLY the provided visual observations. "
                    "Connect events chronologically when relevant. "
                    "NEVER invent specific numbers or counts that are not stated "
                    "in the observations—if the observations only say 'many' "
                    "or 'a crowd', report that scale instead of guessing a small number. "
                    "Include timestamps when making claims."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f"Video observations:\n{evidence}\n\n"
                    + (
                        f"Your previous answer was:\n{previous_answer}\n\n"
                        if previous_answer else ""
                    )
                    + (
                        f"Critic feedback:\n{feedback}\n\n"
                        if feedback else ""
                    )
                    + "Provide a concise, corrected answer supported by the evidence."
                )
            }
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt"
        ).to(self.device)

        with torch.inference_mode():

            output = self.model.generate(
                **inputs,
                max_new_tokens=250,
                do_sample=False
            )

        generated_tokens = output[
            :, inputs["input_ids"].shape[1]:
        ]

        answer = self.tokenizer.decode(
            generated_tokens[0],
            skip_special_tokens=True
        )

        return {
            "question": question,
            "answer": answer,
            "observations": observations
        }
