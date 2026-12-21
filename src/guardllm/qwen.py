"""Text-only Transformers generation inside the owned target worker."""
import logging
from pathlib import Path
import time

from .lang import tr
from .model import inference_device, inference_dtype
from .model_paths import ModelLoadProgress, resolve_model_path


class QwenGenerator:
    def __init__(self, model_path, device, dtype, max_input_tokens):
        self.requested_model = self.model_path = model_path
        self.device, self.dtype = device, dtype
        self.max_input_tokens = max_input_tokens
        self.load_progress = ModelLoadProgress()
        self.model = None

    def metadata(self):
        progress = self.load_progress.value or {}
        state = 'downloading' if progress.get('stage') == 'download' else 'loading'
        return {'model_path': self.model_path, 'device': self.device, 'progress': progress,
                'state': 'ready' if self.model is not None else state}

    def _load(self):
        if self.model is not None:
            return
        self.device = inference_device(self.device)
        self.model_path = resolve_model_path(self.requested_model, progress=self.load_progress,
                                             log=logging.getLogger(__name__).info)
        self.load_progress('loading', path=self.model_path)
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path, dtype=inference_dtype(self.device, self.dtype),
            device_map={'': self.device} if self.device != 'auto' else 'auto',
        ).eval()
        self.load_progress('ready', path=self.model_path)

    def generate(self, text, *, max_new_tokens, seed=None, on_progress=None):
        self._load()
        import torch
        from transformers import TextStreamer

        started = time.perf_counter()
        prompt = self.tokenizer.apply_chat_template(
            [{'role': 'user', 'content': text}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        inputs = self.tokenizer(prompt, return_tensors='pt', add_special_tokens=False,
                                return_token_type_ids=False)
        length = inputs.input_ids.shape[-1]
        if length > self.max_input_tokens:
            raise ValueError(tr('msg.the.input.including.its.template.has.tokens.exceeding.shorten.the',
                                p0=length, p1=self.max_input_tokens))
        inputs = inputs.to(self.model.device)
        streamer = None
        if on_progress is not None:
            class Progress(TextStreamer):
                count = 0

                def on_finalized_text(self, text, stream_end=False):
                    if text:
                        self.count += len(text)
                        on_progress(self.count)

            streamer = Progress(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        if seed is not None:
            torch.manual_seed(seed)
        with torch.inference_mode():
            generated = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens,
                                            streamer=streamer, return_dict_in_generate=False)
        tokens = generated[0, length:].tolist()
        content = self.tokenizer.decode(tokens, skip_special_tokens=True)
        if not content.strip():
            raise RuntimeError(tr('msg.qwen.did.not.return.a.valid.text.answer.no.output.audit.was.run'))
        eos = self.model.generation_config.eos_token_id
        truncated = len(tokens) >= max_new_tokens and tokens[-1] not in (eos if isinstance(eos, list) else [eos])
        return {'model': Path(self.requested_model).name, 'response': content,
                'finish_reason': 'length' if truncated else 'stop', 'truncated': truncated,
                'usage': {'prompt_tokens': length, 'completion_tokens': len(tokens),
                          'total_tokens': length + len(tokens)},
                'latency_ms': round((time.perf_counter() - started) * 1000, 1)}
