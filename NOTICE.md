# Notice

loupy-freetoken is a derived work of FreeToken, https://github.com/FlashML-org/FreeToken, by FlashML and its
contributors, under the Apache License 2.0. It was ported from version 0.2.5, commit
74060703679d958bd426499e2527accf44992043.

Changes: the parts listed in `docs/porting-status.md` were written again in Loup, for the CPU. Files name the upstream
files that they follow. Upstream's Python, CUDA and Triton sources are not part of this repository.

`source/jinja` follows the documented behaviour of Jinja2 and of the `transformers` chat templates, and
`source/tokenizer` that of Hugging Face's `tokenizers`; no source of theirs is included.
`source/tokenizer/unicode_data.loup` is generated from the Unicode Character Database.
