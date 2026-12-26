import torch

try:
    from transformers import AutoModelForImageTextToText as AutoVLMModel, AutoProcessor
except ImportError:
    from transformers import AutoModelForVision2Seq as AutoVLMModel, AutoProcessor


class VisionAgent:
    PROMPT_VERSION = "v2"

    def __init__(
        self,
        model_name="HuggingFaceTB/SmolVLM-500M-Instruct",
        device=None,
    ):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(model_name)
        if hasattr(self.processor, "image_processor") and hasattr(self.processor.image_processor, "do_image_splitting"):
            self.processor.image_processor.do_image_splitting = False
        self.model = AutoVLMModel.from_pretrained(
            model_name,
            torch_dtype=(torch.float16 if self.device == "cuda" else torch.float32),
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
                            "In 2 to 3 concise sentences, describe what is happening in this image. "
                            "Mention visible objects, people, and actions only."
                        ),
                    },
                ],
            }
        ]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=prompt, images=[image], return_tensors="pt").to(self.device)

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=60,
                do_sample=False,
                repetition_penalty=1.15,
                no_repeat_ngram_size=3,
            )

        generated_tokens = output[:, inputs["input_ids"].shape[1]:]
        description = self.processor.batch_decode(
            generated_tokens, skip_special_tokens=True
        )[0].strip()
        return description

    def run(self, retrieved_frames, vlm_cache=None, cache_key=None):
        observations = []
        new_entries_added = False

        for frame in retrieved_frames:
            cached_desc = None
            if vlm_cache is not None and cache_key is not None:
                cached_desc = vlm_cache.get(cache_key, frame["frame_id"])

            if cached_desc is not None:
                description = cached_desc
                cache_hit = True
            else:
                description = self.describe_frame(frame["image"])
                cache_hit = False
                if vlm_cache is not None and cache_key is not None:
                    vlm_cache.put(
                        cache_key,
                        frame["frame_id"],
                        frame["timestamp_sec"],
                        description,
                    )
                    new_entries_added = True

            observations.append({
                "frame_id": frame["frame_id"],
                "timestamp_sec": frame["timestamp_sec"],
                "score": frame["score"],
                "description": description,
                "vlm_cache_hit": cache_hit,
            })

        if new_entries_added and vlm_cache is not None and cache_key is not None:
            vlm_cache.save(cache_key)

        return observations