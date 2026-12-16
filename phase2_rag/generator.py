"""
LLM wrapper: loads an open-weights chat model (default Qwen2.5-1.5B-Instruct), optionally
in 4-bit NF4 (bitsandbytes) and optionally with a LoRA adapter from Phase 3.

`use_adapter=False` temporarily disables the adapter, so ONE loaded model can serve both
"Base RAG" and "LoRA RAG" (used by the evaluation notebook and the Gradio toggle).
"""
from __future__ import annotations

import contextlib
import time

import torch

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


class LLM:
    def __init__(self, model_name: str = BASE_MODEL, adapter_path: str | None = None, load_in_4bit: bool = True,
                 hf_token: str | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.tok = AutoTokenizer.from_pretrained(model_name, token=hf_token)
        kwargs = {"token": hf_token}
        if torch.cuda.is_available():
            kwargs["device_map"] = "auto"
            if load_in_4bit:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16)
            else:
                kwargs["torch_dtype"] = torch.float16
        else:  # CPU fallback (slow, but lets you smoke-test the pipeline without a GPU)
            kwargs["torch_dtype"] = torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        self.has_adapter = False
        if adapter_path:
            self.load_adapter(adapter_path)
        self.model.eval()

    def load_adapter(self, adapter_path: str):
        from peft import PeftModel

        self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()
        self.has_adapter = True

    @torch.no_grad()
    def chat(self, messages: list[dict], max_new_tokens: int = 384, use_adapter: bool = True) -> dict:
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)
        ctx = self.model.disable_adapter() if (self.has_adapter and not use_adapter) else contextlib.nullcontext()
        t0 = time.time()
        with ctx:
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      repetition_penalty=1.05, pad_token_id=self.tok.eos_token_id)
        new = out[0, inputs["input_ids"].shape[1]:]
        return {"text": self.tok.decode(new, skip_special_tokens=True), "latency_s": time.time() - t0,
                "prompt_tokens": int(inputs["input_ids"].shape[1]), "new_tokens": int(new.shape[0])}
