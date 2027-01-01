# Paired Romanian text pilot

These 26 original pairs vary register (8 pairs), abbreviation (6), expressive punctuation (6) or synthetic OCR noise (6). Register pairs preserve the requested fact and adjust the wording. The remaining pairs apply a local text change. OCR probes are controlled perturbations, rather than scans or samples of OCR output. In the TSV, backslash followed by n marks a line break.

The pilot is inspired by the parallel variety design in [Alostad and Almutairi](https://doi.org/10.3390/bdcc10100356). It is a small, deliberately selected set for Romanian-language review. It can complement the planned M3 morphology set by measuring changes in full sentences.

## Tokenization

Run from the repository root after installing the locked environment.

```bash
.venv/bin/python experiments/romanian-pairs/tokenization.py \
  --registry tokenizers.yaml rogpt2 qwen3 gemma-2 utf8-bytes
```

The script compares the same pairs for each tokenizer, uses the repository's word rules and resamples both sides together within each phenomenon. Overhead is 100 × (variant tokens / standard tokens − 1). Negative overhead means the variant uses fewer tokens. Bootstrap intervals describe this pilot. The synthetic and selected examples limit generalisation to natural Romanian text. Example pieces are decoded one ID at a time and may contain replacement characters for partial UTF-8 bytes.

| Tokenizer | Register | Abbreviation | Punctuation | OCR |
|---|---:|---:|---:|---:|
| RoGPT2 | −6.4% | +5.7% | 0.0% | +17.4% |
| Qwen3 | −18.9% | −5.1% | 0.0% | +6.5% |
| Gemma 2 | −12.5% | −0.9% | 0.0% | +8.5% |
| UTF-8 byte reference | −23.9% | −12.1% | +5.9% | +2.3% |

The register rewrites were shorter in this pilot. The drop for the UTF-8 byte reference provides context for interpreting lower tokenizer counts.

## Inference Lab

```bash
python3 experiments/romanian-pairs/make_cases.py --out /tmp/rai-romanian-pairs
```

The script writes 28 custom case files under the selected output directory. Use that directory with the Inference Lab CLI and the explicit local live-run controls. The numeric cases use the numberLocale option from [Inference Lab PR #3](https://github.com/Romanian-AI-Initiative/rai-inference-lab/pull/3). The cases remain draft materials with custom provenance.

A local Qwen2.5 0.5B Instruct GGUF pilot used llama.cpp on CPU. The Inference Lab CLI graded 8 cases PASS, 19 FAIL and 1 INCOMPLETE. All eight register, abbreviation and punctuation pairs agreed in their grading status. The text grader requires a short answer, so some responses contain the correct fact and fail the output-format requirement. Measuring answer correctness separately would be useful in a larger pilot.
