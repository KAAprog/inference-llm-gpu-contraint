from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.streamers import BaseStreamer

MODEL_PATH = str(
    Path(__file__).resolve().parent.parent / "models" / "Meta-Llama-3-8B"
)
print("MODEL_PATH =", MODEL_PATH)

tok = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, torch_dtype=torch.float16, device_map="cuda"
)


class Debug(BaseStreamer):
    def __init__(self):
        self.n = 0

    def put(self, v):
        self.n += 1
        if self.n <= 2:
            print(f"put#{self.n} len={len(v.tolist())} -> {v.tolist()[:6]}")

    def end(self):
        pass


ids = tok("Bonjour le monde", return_tensors="pt").input_ids.to("cuda")
print("prompt len =", ids.shape[1])
model.generate(ids, max_new_tokens=8, do_sample=False, streamer=Debug())
