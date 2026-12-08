# Manuscript fixes (CCS9 Manuscript Template-3.pdf)

Paste-ready wording. Page numbers are from that PDF. None of the cited percentages have been
checked against the original papers: verify each before submitting.

## 1. Research question 1 (p. 12) and objective 1 (p. 13)

> To compare, **using published benchmark results and institutional hardware profiling**,
> lightweight 8B open-source LLMs against smaller (3B–4B) and larger (9B–27B+) models in baseline
> hallucination rates and institutional hardware feasibility.

Research question: "Based on published benchmark results and institutional hardware profiling,
how do lightweight 8B open-source LLMs compare ...?"

## 2. Cross-benchmark comparison, introduction (p. 9)

Replace from "Critically, rather than cherry-picking" to the end of the Qwen3-8B / "5.97
percentage points apart" sentence (continues onto p. 10):

> Rather than selecting high-hallucination checkpoints, this study selects two strong 8B
> open-source models with published baseline evidence. Llama-3.1-8B-Instruct recorded the lowest
> hallucination rate among the lightweight open-source models evaluated on HalluLens
> PreciseWikiQA (48.37% non-refusal; Bang et al., 2025) and on FaithBench (54.10% Unwanted; Bao
> et al., 2025). Chaduvula et al. (2026) report a 42.4% baseline for Qwen3-8B before preference
> tuning. Because these figures come from different benchmarks with different tasks and metrics,
> they are not compared with one another. The two models are compared only within a single
> source, the Vectara HHEM grounded summarization leaderboard (Hughes et al., 2023), which lists
> Qwen3-8B at 4.8% and Llama-3.1-8B-Instruct at 5.4%.

Check the HHEM citation: a 2023 reference is being used for a 2025 model's score. Cite the
leaderboard version and access date.

## 3. Related literature (p. 50)

Replace "(within 5.97 percentage points of Llama-3.1-8B-Instruct's 48.37% HalluLens baseline)"
with:

> (measured on a different benchmark from the HalluLens and FaithBench figures above, and so not
> directly comparable with them)

## 4. Synthesis paragraph (pp. 51–52): this one has a number error

The text says "68% to 85% across weaker 7B to 9B checkpoints". 68.29% is **Gemma-2-27B**. The
7B–9B figures you cite are 76.01%, 81.19% and 85.22%, so it should read **76% to 85%**.

Also remove "aligned with ... HHEM ... at 5.4% and 4.8%": rates near 5% do not "align" with
rates near 48%. Suggested:

> ... suffer substantial baseline error rates: 48.37% for Llama-3.1-8B-Instruct on HalluLens
> (54.10% on FaithBench) and 42.4% for Qwen3-8B in the F-DPO evaluation (Chaduvula et al., 2026).
> On HalluLens, weaker 7B to 9B checkpoints range from 76% to 85% (Bang et al., 2025). The HHEM
> grounded summarization leaderboard, which uses a different task and metric, reports 5.4% and
> 4.8% for the two selected models.

## 5. Scope and delimitation (pp. 83–84)

Replace "represent the strongest, lowest-hallucination 8B open-source models ... with closely
matched error baselines" and "competitive baselines" with:

> were selected as strong 8B open-source models from two independent model families, each with
> published baseline evidence (see Chapter 1). Baselines taken from different benchmarks are not
> treated as directly comparable.

## 6. Memory measurement (p. 91), to match the system

> Peak RAM is the highest reading, sampled every second while each summary is generated, of the
> benchmark process plus the Ollama server and model runner. This includes the evaluation
> grader, so it overstates the memory a deployed pipeline would need. Peak VRAM is the GPU memory
> Ollama reports for the loaded model (0 when it runs on the CPU).

## 7. NLI threshold (Table 4, p. 86): decide first

Held-out SciFact dev split, 319 pairs, claims citing the benchmark papers excluded:

| Premise given to the gate | Best cutoff | F1 at best | F1 at 0.70 | Supported claims kept at 0.70 |
|---|---|---|---|---|
| Annotated evidence sentences | 0.57 | 0.47 | 0.45 | 30% |
| Whole abstract (closer to a chunk) | 0.46 | 0.26 | 0.23 | 13% |

The system still uses 0.70. If you adopt a calibrated value, state which premise it was
calibrated on. Whatever the cutoff, report that this gate rejects most truly supported SciFact
claims: it is precise (about 95%) but has low recall.
