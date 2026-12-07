# Tiny Language Models at 33M Parameters

ECE 661 (Fall 2026) course project, Topic 9. Thomas Tang and Michael Wang.

We train four models at the size of TinyStories-33M under one recipe and change one thing at a time:
how text is generated (left to right or masked diffusion) and how depth is obtained (four blocks, or
the same four blocks applied twice). They are compared with the released TinyStories checkpoints
(1M–33M) and two Gemini models.

| Model | Val. loss | BLiMP | LAMBADA | MMLU | Figs 9–11 successes (of 24) |
|---|---|---|---|---|---|
| TinyStories-33M (released) | 1.46 | 64.3 | 11.7 | 24.5 | 19 |
| Transformer (ours) | 1.36 | 62.4 | 11.8 | 23.3 | 11 |
| Looped | 1.33 | 63.4 | 11.5 | 23.2 | 12 |
| Diffusion | ≤ 2.03 | 55.8 | 8.3 | 25.0 | 2 |
| Looped diffusion | ≤ 1.95 | 56.2 | 8.4 | 23.7 | 3 |

The full table is in [results/summary.md](results/summary.md), the figures in
[results/figures](results/figures), the report in [report/report.pdf](report/report.pdf) and the
poster in [poster/poster.pdf](poster/poster.pdf).

## Layout

- `tinylm/`: model, data, training and sampling (JAX/Flax). One model with two switches, `loop` and `objective`.
- `eval/`: benchmarks through lm-evaluation-harness, Gemini MMLU, the TinyStories Figs 9–11 and 14–17 replications, figures.
- `app.py`: Gradio demo that shows stories from all models side by side.
- `results/`: every number and figure used in the report, so figures and the demo run without a TPU.

## Running

```bash
pip install -r requirements.txt
python -m eval.figures     # all figures and results/summary.md from results/
python app.py              # demo from cached outputs
```

Training and evaluation of our models ran on one Cloud TPU v6e chip. The module docstrings give the
command for each step; `python -m tinylm.train mdlm --tiny --overfit --data data --out ckpt/tiny` is a
smoke test that runs on a CPU in seconds.

```bash
python poster/make_poster.py       # poster/poster.pptx from the course template
cd report && tectonic report.tex   # report/report.pdf
```

## License

Code is under the [MIT License](LICENSE). `poster/template.pptx` is the course's poster template and
`report/neurips_2026.sty` is the NeurIPS 2026 style file; both belong to their authors.
