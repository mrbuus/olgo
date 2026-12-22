# The embedded model and data

## model/e5-mn-en.bin

The weights of [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)
(Wang et al., "Multilingual E5 Text Embeddings", 2024), released under the MIT licence. Olgo did not
train this network. It only runs it, with its own code in `src/model.rs`.

- Source used: the int8 ONNX file in the npm package `dsh-plugin-discover-model` 0.1.0, which
  repackages `Xenova/multilingual-e5-small`. The package is by a third party; its SHA-256 for
  `model_quantized.onnx` is `f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193`.
  It was not compared with the file on Hugging Face.
- Changes, made by `tools/build_model.py`: 40,852 of 250,002 vocabulary pieces are kept (Latin,
  Cyrillic, digits, punctuation), which covers 99.72% of the tokens in Mongolian Wikipedia, part of
  Simple English Wikipedia and a sample of Python code. The other weights are unchanged.
- Size: 39.4 MB instead of 118 MB, plus a 17 MB tokenizer.

Other languages in Latin or Cyrillic script still work to some degree, but were not measured.
Chinese, Arabic and other scripts become "unknown" tokens in vector search.

## data/

`mn_words.txt` (word counts), `en_words.txt` and `langid.bin` (letter statistics) are computed by
`tools/build_lang.py` from the Mongolian and Simple English Wikipedia dumps of 2023-06-01, as published by
TensorFlow Datasets. Wikipedia text is available under CC BY-SA 3.0.

## eval/

See `eval/README.md`.
