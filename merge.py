"""Merge trained residuals into the corresponding original v4 tensors once."""
import argparse
import shutil
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent

def ocr_template(chat):
    # Image chat clients may supply a default question for an empty prompt.
    anchor='    {%- elif message.role == "user" %}'
    replacement='    {%- elif message.role == "user" %}\n        {%- if content.endswith(\'What is in this picture?\') %}\n            {%- set content = content[:-24] + \'Extract the text in the image.\' %}\n        {%- endif %}'
    if chat.count(anchor)!=1:
        raise ValueError('Unexpected base template')
    return chat.replace(anchor,replacement)

def merge(base, out, model):
    if base.resolve() == out.resolve():
        raise ValueError("Choose a separate output directory")
    folder = ROOT/'weights'/model
    local=folder/'adapter.safetensors'
    delta = load_file(local if local.is_file() else ROOT/(model+'-adapter.safetensors'))
    tensors = load_file(base/'model.safetensors')
    changed = []
    torch.set_num_threads(4)
    for k in sorted(delta):
        if not k.endswith('.a.weight'):
            continue
        key = k.removesuffix('a.weight')
        dst = key + 'weight'
        original = tensors[dst]
        update = 2 * delta[key+'b.weight'] @ delta[k]
        merged = (original.float() + update).to(original.dtype)
        if not torch.isfinite(merged).all() or torch.equal(merged, original):
            raise ValueError(dst)
        tensors[dst] = merged
        changed.append(dst)
    if len(changed)!=14 or len(delta)!=28:
        raise ValueError('Unexpected parameter count')
    out.mkdir(parents=True,exist_ok=True)
    for fn in ['config.json','chat_template.jinja','processor_config.json','tokenizer_config.json','tokenizer.json','generation_config.json']:
        shutil.copyfile(base/fn,out/fn)
    template=out/'chat_template.jinja'
    template.write_text(ocr_template(template.read_text()))
    for fn in ['LICENSE','NOTICE']:
        shutil.copyfile(ROOT/fn,out/fn)
    metrics=folder/'training.json'
    if not metrics.is_file():
        metrics=ROOT/(model+'-training.json')
    shutil.copyfile(metrics,out/'training.json')
    save_file(tensors, out/'model.safetensors.tmp',metadata={'format':'pt'})
    (out/'model.safetensors.tmp').replace(out/'model.safetensors')
    print(model, 'merged',len(changed),'projections')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model',choices=['Ultimate-OCR-5','Ultimate-OCR-5-Autocorrect'])
    p.add_argument('--base',type=Path,default=Path('/Volumes/SDrive/Ultimate-ocr-v4/build/stage'))
    p.add_argument('--output',type=Path,default=ROOT/'build')
    args=p.parse_args()
    merge(args.base/args.model.replace('-5','-4'),args.output/args.model,args.model)
