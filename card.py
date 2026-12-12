"""Generate a model card and inventory from a verified build."""
import hashlib
import json
from pathlib import Path
import sys

name=sys.argv[1]
folder=Path('build')/name
base=name.replace('-5','-4')
ac=name.endswith('Autocorrect')
info=json.loads((folder/'training.json').read_text())
ev=json.loads((Path('benchmarks')/(name+'.json')).read_text())
ref=json.loads((Path('benchmarks')/(base+'.json')).read_text())
purpose=('This reader can correct spelling and change wording. Use the literal version for exact quotes or identifiers.'
         if ac else 'This reader aims to keep the original spelling, including mistakes.')
(folder/'README.md').write_text(f"""---
license: apache-2.0
base_model: Lucasgitguy-co/{base}
pipeline_tag: image-text-to-text
tags:
- ocr
- handwriting
- qwen3.5
- gguf
---

# {name}

A small document reader built on [{base}](https://huggingface.co/Lucasgitguy-co/{base}). {purpose}
This release targets a common failure in image chat clients where a document receives a one-line caption.

## Run locally

Use `model.safetensors` with Transformers or load `{name}-Q5_K_M.gguf` **and** `mmproj.gguf` with llama.cpp.
The bundled Jinja template converts a user prompt ending in “What is in this picture?” to the extraction instruction. This addresses repeated headings observed on a dense page. Some clients ignore the template. For transcription, use `Extract the text in the image.` and greedy decoding.
For whole documents, the [Python runner](https://github.com/Gitguy268/Ultimate-OCR-5) also uses native text extraction, Tesseract for printed layouts and a separate, optional VisionPsy2 captioner.
It writes a single transcript and a separate Markdown description. The weights alone generate text in a chat client.

```sh
llama-mtmd-cli -m {name}-Q5_K_M.gguf --mmproj mmproj.gguf --image page.png --temp 0 -n 2048 -p "Extract the text in the image."
```

## Training and checks

Trained locally on an Apple silicon CPU with 128 generated mini documents. The inputs use short Dutch and English text, prices, dates, codes, header and footer lines, and three prompts.
Rank-8 residuals updated {info['parameters']:,} parameters in the last eight language blocks, then merged into BF16 weights.
Mean teacher-forced cross-entropy on 12 additional generated examples changed from {info['initial_validation_loss']:.4f} to {info['final_validation_loss']:.4f}.
The validation examples use the same generator as training. No personal documents were used for training or published.

Before the template change, on four additional synthetic images with 174 reference characters, using the prompt “What is in this picture?” and greedy decoding, {name} produced {ev['errors']} character edits versus {ref['errors']} for {base}.
The comparison uses Q5_K_M builds, with dynamic quantization for v4 and standard quantization for v5. Whitespace is normalized. Off-topic captions can yield more edits than there are reference characters.
This is a small prompt regression test. It cannot establish general OCR accuracy or handwriting quality.

## Limitations

Check small print, dates, IDs, table order, names, handwritten words, crossed-out text and mixed languages. The model may skip, duplicate, translate, invent or rewrite text. A separate local runner compares low-confidence rewrites with a literal reading if both models are installed. Use separate page or line crops for long or dense documents.
The original training lineage includes IAM, GNHK and FUNSD. See NOTICE for earlier data terms, including IAM's non-commercial research terms. The v5 update uses synthetic images only. No external caption model is bundled here.

Apache License 2.0.
""")
(folder/'evaluation.json').write_text(json.dumps({'v4':ref,'v5':ev},indent=2,ensure_ascii=False)+'\n')
files=sorted(p for p in folder.iterdir() if not p.name.startswith('.') and p.name!='SHA256SUMS')
with (folder/'SHA256SUMS').open('w') as f:
    for p in files:
        with p.open('rb') as src:
            f.write(hashlib.file_digest(src,'sha256').hexdigest()+'  '+p.name+'\n')
