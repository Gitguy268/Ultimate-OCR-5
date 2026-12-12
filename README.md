# Ultimate-OCR-5

Turn images and documents into **one UTF-8 transcript** and **one Markdown visual description**. Everything runs locally after setup.

| Reader | Best use | Checkpoints |
| --- | --- | --- |
| Ultimate-OCR-5 | Literal text, receipts, forms, identifiers and handwriting | [BF16 and Q5_K_M](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-5/tree/main) |
| Ultimate-OCR-5-Autocorrect | Prose when spelling corrections are welcome | [BF16 and Q5_K_M](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-5-Autocorrect/tree/main) |

## Run on a Mac

Use Python 3.12 and a recent llama.cpp build with llama-mtmd-cli. Install the system utilities and the Python dependencies, then fetch the desired models. The download includes the optional VisionPsy2 captioner unless you pass `--no-vision`.

```sh
brew install llama.cpp tesseract poppler
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch.py --autocorrect
python ocr.py scan.jpg report.pdf --out results
python ocr.py note.png --handwriting --autocorrect --out corrected
```

Open `results/text.txt` for the text. Open `results/description.md` for the layout, pictures and possible transcription errors. A new output directory protects earlier runs. Pass several files together to combine them in argument order. Use `--lang nld+eng` with the corresponding Tesseract language packs. Use `--force-ocr` if a PDF has a broken text layer.

**Webia** users should load the Q5_K_M file and its matching mmproj.gguf, start a new conversation and send the image with “Extract the text in the image.” Greedy decoding is recommended. The models also saw “What is in this picture?” during training. A full-page test still caused a repeated heading, so the bundled Jinja templates now map a user prompt ending in that question to the extraction instruction. Clients that ignore templates need the explicit prompt. Use the runner for verification. A plain chat session can skip fields or change dates. The two-file workflow and visual captioner run in the Python command.

## What happens to a document

* Native text comes directly from text files, Office XML and PDF text layers. Scanned pages are rendered with Poppler. Embedded raster graphics in Office documents and text PDFs are processed separately. Some images may duplicate text or represent masks.
* For printed pages, Tesseract supplies text rows and table spacing. A v5 reading helps recover diacritics, missing spaces and damaged lines. Conflicting mixed letter and digit codes get a contrast-enhanced crop check, up to eight lines per page. Check all flagged text before relying on it.
* The handwriting flag bypasses print OCR. Unusual writing, shadows, strikeouts and non-English handwriting remain difficult. Autocorrect can translate, change names, numbers or meaning. When both models are installed, the runner compares low-confidence Autocorrect readings to the literal output and falls back on large changes or changed protected tokens. Use the literal model for records.
* [VisionPsy2-850M](https://huggingface.co/qvac/VisionPsy2-850M-GGUF) runs separately for pictures and visual layout. Captions can misinterpret an image or invent details. If the captioner is missing, the report states that only structural data was available.

### Format coverage

Pillow decodes JPEG, PNG, GIF, multipage TIFF, BMP, WebP and other supported formats. macOS sips can convert HEIC and some camera formats to a primary frame. The runner also handles PDFs, DOCX, PPTX, XLSX, OpenDocument archives and UTF-8 text. Office XML is read in file order. Spreadsheet cells use stored values. Styling, shapes, charts, hidden content and reading order may differ from a rendered page. Export complex layouts to PDF for a page view. Legacy DOC, RTF and HTML use textutil on macOS. Some older formats can be converted by an installed LibreOffice. Unsupported and encrypted files can fail. Long model outputs are limited to 2,048 generated tokens per image. For dense pages, try separate crops. No system guarantees every glyph or every file format.

## Training and evaluation

The two models start from the corresponding [v4](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-4) and [v4 Autocorrect](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-4-Autocorrect) checkpoints. Each run trained 450,560 parameters on an Apple silicon CPU, using rank-8 updates in 14 language projections. The vision encoder stayed frozen. Each model saw 128 synthetic mini documents with prices, codes, dates, headings, footers, repeated fields and short phrases. Autocorrect has spelling edits in some targets. No personal documents or teacher predictions entered v5 training.

For a **prompt regression test**, four previously unseen synthetic pages in Trebuchet MS were sent with “What is in this picture?” using greedy llama.cpp decoding. The original regression results were measured before the template change. The 174 reference characters include spaces after whitespace normalization. Both v4 Q5 readers responded with captions. See the model cards and evaluation.json for the predictions, character edit counts and loss values. This small test measures a particular chat failure. It does not measure general OCR accuracy, multilingual support or handwriting quality. The v4 GGUFs used dynamic quantization and v5 uses standard Q5_K_M.

```sh
python -m unittest -v
python evaluate.py build/Ultimate-OCR-5
python -m pip install -r requirements-training.txt
python train.py
python merge.py Ultimate-OCR-5 --base /path/to/parent-of-v4-model-directories
```

Training reads v4 from OCR4_DIR or the local SDrive staging directory if present, falling back to Hugging Face. The generator needs the six .ttf fonts listed in train.py, normally in the macOS Supplemental fonts folder. The two small adapter files contain residual parameters for model.py. For GGUF export set LLAMA_CPP to a compatible llama.cpp source checkout and run `bash build.sh Ultimate-OCR-5` or `bash build.sh Ultimate-OCR-5-Autocorrect`. The conversion environment also needs the llama.cpp Python requirements.

## License

Apache License 2.0. See LICENSE and NOTICE, including v4's training data history. IAM has non-commercial research terms. No IAM files, fonts, personal images or third-party caption weights are distributed in this source repository.
