import torch
from transformers import AutoProcessor, AutoModelForVision2Seq


class VisionAgent:

    def __init__(
        self,
        model_name="HuggingFaceTB/SmolVLM-500M-Instruct",
        device=None
    ):

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.processor = AutoProcessor.from_pretrained(model_name)

        self.model = AutoModelForVision2Seq.from_pretrained(
            model_name,
            torch_dtype=(
                torch.float16 if self.device == "cuda"
                else torch.float32
            )
        ).to(self.device)

        self.model.eval()

    def describe_frame(self, image):

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {
                        "type": "text",
                        "text": (
                            "Describe what is happening in this image. "
                            "Identify visible objects, people, and actions. "
                            "Only describe information that is visually "
                            "observable."
                        )
                    }
                ]
            }
        ]

        prompt = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True
        )

        inputs = self.processor(
            text=prompt,
            images=[image],
            return_tensors="pt"
        ).to(self.device)

        with torch.inference_mode():

            output = self.model.generate(
                **inputs,
                max_new_tokens=120
            )

        # Remove input tokens to decode only the generated response.
        generated_tokens = output[
            :, inputs["input_ids"].shape[1]:
        ]

        description = self.processor.batch_decode(
            generated_tokens,
            skip_special_tokens=True
        )[0].strip()

        return description

    def run(self, retrieved_frames):

        observations = []

        for frame in retrieved_frames:

            description = self.describe_frame(
                frame["image"]
            )

            observations.append({
                "frame_id": frame["frame_id"],
                "timestamp_sec": frame["timestamp_sec"],
                "score": frame["score"],
                "description": description
            })

        return observations
