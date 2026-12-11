"""Small residual adapters for Qwen3.5 OCR models."""
import os
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText, AutoProcessor

EXTRACT = 'Extract the text in the image.'
QUESTION = 'What is in this picture?'
FULL = 'Transcribe all visible text in reading order, including headers, tables and footers. Return only the text.'
ROOT = Path(__file__).resolve().parent

def name(ac):
    return 'Ultimate-OCR-5' + ('-Autocorrect' if ac else '')

def load(ac, base=None):
    v4 = name(ac).replace('-5', '-4')
    stage = Path(os.getenv('OCR4_DIR', '/Volumes/SDrive/Ultimate-ocr-v4/build/stage')) / v4
    src = base or (str(stage) if stage.is_dir() else 'Lucasgitguy-co/' + v4)
    torch.set_num_threads(int(os.getenv('OCR_THREADS','4')))
    proc = AutoProcessor.from_pretrained(src)
    net = AutoModelForImageTextToText.from_pretrained(src, dtype=torch.float32).eval()
    net.requires_grad_(False)
    return net, proc

def inputs(proc, im, question=EXTRACT, target=None):
    prompt = ('<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>' + question
              + '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
    x = proc(text=[prompt], images=[im], return_tensors='pt')
    if target is not None:
        ids = proc.tokenizer.encode(target, add_special_tokens=False)
        ids.append(proc.tokenizer.convert_tokens_to_ids('<|im_end|>'))
        y = torch.tensor([ids])
        for k, extra in [('input_ids', y), ('attention_mask', torch.ones_like(y)),
                         ('mm_token_type_ids', torch.zeros_like(y))]:
            if k in x:
                x[k] = torch.cat([x[k], extra], 1)
        return x, y
    return x

class Delta(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.a = nn.Linear(layer.in_features, 8, bias=False)
        self.b = nn.Linear(8, layer.out_features, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.layer(x) + 2 * self.b(self.a(x))

def adapt(net, checkpoint=None):
    for i, block in enumerate(net.model.language_model.layers):
        if i >= 16:
            block.mlp.down_proj = Delta(block.mlp.down_proj)
            if hasattr(block,'self_attn'):
                for key in ['q_proj','v_proj','o_proj']:
                    setattr(block.self_attn, key, Delta(getattr(block.self_attn, key)))
    params = {k:v for k,v in net.named_parameters() if v.requires_grad}
    if checkpoint:
        weights = load_file(checkpoint)
        if params.keys() != weights.keys():
            raise ValueError('Adapter does not match model')
        with torch.no_grad():
            for k,v in params.items():
                v.copy_(weights[k])
    return params

@torch.inference_mode()
def generate(net, proc, im, prompt=EXTRACT, limit=768):
    x = inputs(proc, im, prompt)
    out = net.generate(**x, max_new_tokens=limit, do_sample=False, use_cache=True, repetition_penalty=1.)
    return proc.decode(out[0,x['input_ids'].size(1):], skip_special_tokens=True).strip()
