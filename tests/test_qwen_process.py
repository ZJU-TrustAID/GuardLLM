import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from guardllm.cancellation import Cancellation, Cancelled, scope
from guardllm.generation import ManagedQwen


@pytest.fixture
def target(tmp_path):
    (tmp_path / 'config.json').write_text('{}')
    (tmp_path / 'transformers.py').write_text('''
import os, time
from types import SimpleNamespace

class AutoTokenizer:
    @classmethod
    def from_pretrained(cls, path): return cls()
    def apply_chat_template(self, messages, **options):
        assert options == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return messages[0]['content']
    def __call__(self, prompt, **options):
        return SimpleNamespace(input_ids=SimpleNamespace(shape=(1, 3)), to=lambda device: {'prompt':prompt})
    def decode(self, tokens, **options): return 'private answer'

class AutoModelForCausalLM:
    generation_config = SimpleNamespace(eos_token_id=[2])
    @classmethod
    def from_pretrained(cls, path, dtype, device_map):
        model = cls()
        model.device = device_map['']
        if model.device == 'mps':
            assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and dtype == 'float16'
        if model.device == 'cuda:0':
            assert os.environ['CUDA_VISIBLE_DEVICES'] == '5'
        return model
    def eval(self): return self
    def generate(self, prompt, streamer, **options):
        assert not options['do_sample']
        if streamer: streamer.on_finalized_text('private answer')
        if prompt == 'hang': time.sleep(300)
        if prompt == 'crash': os._exit(7)
        return Tokens()

class Tokens:
    def __getitem__(self, key):
        assert key[1].start == 3
        return SimpleNamespace(tolist=lambda:[5, 2])

class TextStreamer:
    def __init__(self, *args, **kwargs): pass
''')
    (tmp_path / 'torch.py').write_text('''
from contextlib import nullcontext as inference_mode
from types import SimpleNamespace
backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True))
float16, float32 = 'float16', 'float32'
''')
    client = ManagedQwen(str(tmp_path), device='mps', worker_env={'PYTHONPATH': str(tmp_path)})
    try:
        yield client
    finally:
        client.unload(reason='shutdown')


@pytest.mark.parametrize('device', ['cpu', 'mps', 'cuda:5'])
def test_target_reuses_and_releases_worker(target, device):
    target.device = device
    with pytest.raises(ValueError):
        target.generate(' ')
    assert target.process is None
    progress = []
    result = target.generate('hello', on_progress=progress.append)
    assert progress == [len('private answer')]
    assert result['response'] == 'private answer' and result['finish_reason'] == 'stop'
    assert target.metadata()['device'] == device and target.metadata()['loaded']
    worker = target.process
    target.generate('again')
    assert target.process is worker
    target.unload('idle')
    assert worker.poll() is not None and target.process is None
    target.generate('reloaded')
    assert target.process is not worker


def test_cancel_generation_then_retry(target):
    token = Cancellation()
    started = Event()

    def generate():
        with scope(token):
            return target.generate('hang', on_progress=lambda count: started.set())

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(generate)
        assert started.wait(5)
        token.cancel()
        with pytest.raises(Cancelled):
            future.result(timeout=3)
    assert target.process is None and target.state == 'unloaded'
    assert target.generate('again')['response'] == 'private answer'


def test_crashed_worker_restarts_only_on_next_request(target):
    with pytest.raises(RuntimeError):
        target.generate('crash')
    assert target.process is None and target.state == 'error'
    assert target.generate('again')['response'] == 'private answer'


def test_real_cpu_target(tmp_path):
    transformers = pytest.importorskip('transformers')
    tokenizers = pytest.importorskip('tokenizers')
    vocab = {'<pad>': 0, '<eos>': 1, 'hello': 2, 'answer': 3}
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token='<pad>'))
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, pad_token='<pad>', eos_token='<eos>')
    tokenizer.chat_template = "{{ messages[0]['content'] }}"
    tokenizer.save_pretrained(tmp_path)
    config = transformers.GPT2Config(vocab_size=4, n_positions=64, n_embd=16, n_layer=1,
                                      n_head=1, pad_token_id=0, eos_token_id=1, bos_token_id=2)
    model = transformers.GPT2LMHeadModel(config)
    model.generation_config.suppress_tokens = [0, 1, 2]
    model.save_pretrained(tmp_path)
    target = ManagedQwen(str(tmp_path), device='cpu')
    try:
        progress = []
        result = target.generate('hello', max_new_tokens=32, on_progress=progress.append)
        assert result['response'].split() == ['answer'] * 32
        assert result['truncated'] and result['usage']['completion_tokens'] == 32
        assert progress and all(isinstance(count, int) for count in progress)
    finally:
        target.unload(reason='shutdown')
