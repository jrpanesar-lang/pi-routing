# Analysis plan: Storage or Retrieval? Locating Proactive Interference Inside Large Language Models

**Frozen:** Tuesday 1 December 2026, 20:20 HKT, before any main-run data were collected.
**Authors:** Joshua Panesar (decisions), with Claude (Anthropic) as AI assistant.

Everything below was agreed after the pilot (Pilots A and B, 1 Dec 2026) and before the main run. The pilot data are not analysed. Any analysis not listed here is reported as exploratory.

## 1. Question and hypotheses

**Research question.** When earlier values of a key interfere with retrieving its current value, does the interference act while the new value is stored, while it is retrieved, or both?

**Task.** The model reads a list of 24 lines such as `tavoki: lamp`. A later line for the same code word replaces the earlier one. The new line for the target code word is always line 18. The model is then asked for the target's current partner word.

**Load (k).** k = 0, 1, 2, 4 or 8 earlier (old) values of the target, placed at random among lines 1–16.

**Routing (attention masks).** Token groups: O = old target lines, N = new line (line 18), X = all other list lines, R = everything after the list (question and "Answer:").

| Condition | Cut (query group cannot see key group) | Who can see the old lines |
|---|---|---|
| natural | nothing | everyone |
| both | X→O | line 18 and the question |
| storage only | X→O, R→O | only line 18 |
| retrieval only | X→O, N→O | only the question |
| neither | X→O, N→O, R→O | nobody |
| clean | no mask; old target lines get other code words | (no old values exist) |
| dummy storage | N→D (D = 2 random non-target lines from lines 1–16) | control |
| dummy retrieval | R→D | control |

**Hypotheses**, all measured against neither:

- **H1, retrieval competition:** retrieval cost = log P(neither) − log P(retrieval only) > 0.
- **H2, storage damage:** storage cost = log P(neither) − log P(storage only) > 0.
- **H3, update tagging:** protection = log P(both) − log P(retrieval only) > 0. Opening the storage route, once the retrieval route is open, helps.

## 2. Settings (fixed)

- Models: Qwen/Qwen2.5-1.5B-Instruct, 3B-Instruct and 7B-Instruct. bfloat16, eager attention, one NVIDIA L4 GPU (Google Colab). PyTorch 2.14.1, Transformers 5.22.1.
- Masks: a custom 4D additive mask passed as `attention_mask` (0 = may attend, most negative bfloat16 value = blocked). Checks S0–S2 are run for every model before its data are collected.
- Measure: log P(correct), from one forward pass at "Answer:", renormalised over the 24 partner words of the list.
- Code words, partner words, prompt, generator and all settings are saved to `config.json` at the start of the main run.

## 3. Planned analysis (decisions A1–A9)

**A1. Data.** Main run only. 300 lists per k (seed = 1000 × k + i, i = 0–299). The same lists for all three models. All 8 conditions at every k. Pilot seeds (≥ 700,000) never overlap.

**A2. Sample size.** 300 lists per k per model. This was changed from the proposed 150 for more robust estimates.

**A3. Pairing.** Every contrast is computed within each list, then averaged over lists.

**A4. Smallest effect of interest.** 0.5 nats. Smaller effects are called negligible.

**A5. Confirmatory tests.** For each model and each k ∈ {1, 2, 4, 8}: the mean of the per-list differences for H1, H2 and H3, each with a 95% bootstrap CI.
- A test *passes* at a load level if its mean is > 0.5 and its CI lower bound is > 0.
- A hypothesis is *supported* in a model if it passes at both k = 4 and k = 8.
- If one of these two levels fails a validity check (A9), the decision uses the other level alone. If both fail, no decision is made.

**A6. Model size (planned).** At k = 2: ratio = mean storage cost ÷ mean retrieval cost, per model. Supported if:
- the point estimates are ordered 1.5B > 3B > 7B, and
- the 95% bootstrap CI of ratio(1.5B) − ratio(7B) lies above 0, and
- k = 2 is valid in all three models.

Lists are resampled jointly across models, because the lists are the same. The same comparison is also shown in accuracy (descriptive).

**A7. Error types (descriptive, no test).** For each model, k and condition:
- counts of the model's top answer: current value, old value, or partner of another code word;
- intrusion share (the share of wrong probability on old values);
- mean probability of the first and of the most recent old value.

Caveat: in storage only, the question cannot see old words directly, so old-value intrusions through line 18 are a conservative test.

**A8. Statistics.** Python. Bootstrap with 10,000 resamples of lists, percentile 95% CIs, NumPy generator seed 2036. An R mixed model (lme4, list as random effect) is an optional robustness check and is reported as such.

**A9. Validity checks.** A model × k cell is valid only if:
- S0–S2 passed for that model;
- natural accuracy at k = 0 is ≥ 90%;
- at k = 0, all route conditions and clean equal natural (maximum difference < 10⁻⁶ nats);
- at that k, |mean(clean − neither)| < 0.5;
- at that k, both |mean(dummy − natural)| < 0.5.

Invalid cells are reported but not used for A5 or A6 decisions.

## 4. Exploratory (labelled as such)

- How all costs change across k (figures).
- Guo et al.'s ln k law in natural.
- First vs most recent old value across model sizes.
- Accuracy-based versions of A5.

## 5. Changes made after the pilot (disclosed in the report)

1. H3 was restated. We first predicted that the storage route *alone* would help. In the pilot it never did (cost ≥ 0), but it helped when the retrieval route was also open. The test is now the interaction in A5.
2. The smallest effect of interest was raised from 0.1 to 0.5 nats, because harmless controls varied by up to ±0.25 nats.
3. The dummy controls hide 2 fixed lines (D15). The first version hid k lines, which at k = 8 removed every non-target line before line 18. The new control passed at k = 2, 4 and 8 in all three models on pilot lists.
4. The statistics moved from a planned R mixed model to bootstrapped paired differences (A8).
5. The sample size was raised from 150 to 300 lists per k.
