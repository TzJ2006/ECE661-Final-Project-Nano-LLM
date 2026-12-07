# Poster talk notes (about 3 minutes, then about 2 minutes of Q&A)

Every number here is on the poster or in `report/report.pdf`. Each of us is graded on Q&A separately,
so both should be able to answer everything below.

## Talk (about 400 words)

**Thomas, about 1:20. Question and method (left column).**

TinyStories showed that a transformer with 33 million parameters can write coherent children's stories.
But every TinyStories model is a left-to-right transformer. We asked what two other design choices are
worth at this size: masked diffusion, which changes how text is generated, and looping, which changes
how depth is obtained.

Our project is one model with two switches. The network is the same LLaMA-style stack: 4 blocks, width
768, 28.3 million non-embedding parameters, as in TinyStories-33M. The first switch is the objective:
left to right, or masked diffusion. The second is the loop: the 4 blocks are applied once or twice with
shared weights, so the parameter count stays the same and only compute grows. That gives a 2×2 of four
models. Data, tokenizer, training recipe, the 500M-token budget and the seed are identical, so every
difference comes from one switch.

**Michael, about 1:40. Results (middle and right columns).**

The 2×2 table is the main result. Our baseline transformer reaches a validation loss of 1.36. The
released TinyStories-33M checkpoint gets 1.46 on the same batches, and BLiMP is close, 62.4 against
64.3, so the baseline is at the level of the original.

Looping twice lowers the loss by 0.03 and adds one BLiMP point, for 1.45 times the compute. It helps
the diffusion model's loss more, by 0.08.

Diffusion is clearly behind at this size: 6 to 7 BLiMP points lower, and it passes 2 or 3 of the 24
completion prompts from the paper, where the left-to-right models pass 11 or 12.

On the right, we put every model on one MMLU scale. All models trained on TinyStories, from 1M to 33M,
are at chance, 23 to 25 percent. Gemini is at 94 to 95. So what separates tiny models is grammar and
validation loss, not knowledge benchmarks.

We also replicated the paper's memorization analysis, with prompts from training stories and from
validation stories. The two agree. Completions overlap less with the closest training story than real
story endings do, so the models are not copying.

Conclusion: at 33M parameters the left-to-right transformer is still the best choice, looping is a
small gain for more compute, and masked diffusion is not competitive yet.

## Likely questions

- **Why is everything at chance on MMLU?** The corpus is children's stories and contains no school
  knowledge. This is why BLiMP and validation loss are our main measures.
- **Your loss is lower than TinyStories-33M, but it passes 19 completions and you pass 11. Why?** We do
  not know the cause. Our models saw each story about once. The loss comparison also slightly favors
  us, because the batches are random 512-token windows, which is how we trained. The labels come from
  an LLM judge on 24 prompts, so a difference of one or two prompts means nothing, but 11 against 19
  is real. The gap is largest on the reasoning prompts (3 of 9 against 6 of 9).
- **Can you compare the diffusion loss with the left-to-right loss?** The diffusion number is an upper
  bound on the negative log-likelihood, so the true gap is smaller than the curves show. BLiMP and the
  completion tests confirm that a real gap remains.
- **How does a diffusion model answer a benchmark question?** With LLaDA's Monte-Carlo likelihood
  bound, 16 samples per answer. It is exact for one-token answers such as MMLU letters and an estimate
  otherwise, which may explain part of the gap on multi-token benchmarks.
- **How does it generate?** It starts from all mask tokens and commits the most confident predictions
  over 64 steps.
- **Why 1.45× compute and not 2×?** Only the 4 blocks run twice. The embedding and the output head run
  once (420M against 609M FLOPs per token).
- **Is the looping gain significant?** We cannot say. One seed per model, and the gain is 0.03 in loss
  and one BLiMP point.
- **Is looping a fair comparison?** Parameters are equal, compute is not. We did not train an 8-block
  model with separate weights as a compute-matched control.
- **Why does looping help diffusion more?** We only observed it (0.08 against 0.03 in loss). On BLiMP
  the diffusion gain is smaller (0.4 against 1.0), so we do not claim an explanation.
- **Diffusion has 54% unseen 5-grams. Is it more creative?** No. Its text has repeated words and broken
  phrases, and those also produce unseen n-grams. 4% of its 2-grams are unseen, against 0.2% for the
  baseline.
- **How long did training take?** 17 to 33 minutes per model on one Cloud TPU v6e chip.
- **What from the proposal was not done?** The 5M and 15M sizes, Mamba, quantization and top-K token
  filtering. The demo runs locally and is not hosted.
- **Who did what?** See "Team contributions" at the end of the report.
