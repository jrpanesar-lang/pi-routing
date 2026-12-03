[README.md](https://github.com/user-attachments/files/35803168/README.md)
# Storage or Retrieval? Locating Proactive Interference Inside Large Language Models

Code, data and figures for this study. The write-up is in `paper.pdf`.

## Question

Proactive interference (PI) means that old information makes newer information harder to recall. Does PI arise when the new information is stored, or when it is retrieved? In a transformer the two stages can be separated with attention masks.

## Result

In three Qwen2.5 models (1.5B, 3B and 7B), PI arose mainly at retrieval. The retrieval route, the question reading the old values, carried most of the cost and produced almost all intrusions of old values. The storage route added a smaller cost of a different kind.

![Main results](figures/fig2_effects.png)

## Contents

| Path | What it is |
|---|---|
| `pi_routing.ipynb` | The full notebook: pilots, main run, analysis, figures, tables and supplement |
| `ANALYSIS_PLAN.md` | Analysis plan, frozen on 1 December 2026 before the main run |
| `main/` | Raw results (36,000 evaluations), validity checks, test results, `config.json` |
| `figures/`, `tables/` | Figures and tables of the paper |
| `supplement/` | Supplementary Materials (Tables S1–S8, Figures S1–S4). Table S8 describes the result files. |

## How to rerun

1. Open `pi_routing.ipynb` in Google Colab with a GPU (we used one NVIDIA L4).
2. Allow access to Google Drive. Results are written to `MyDrive/pi_routing/`.
3. Run the cells from top to bottom:
   - cells 0–16: setup and pilots (they also define functions used later)
   - cells 17–22: main run and analysis
   - cells 24–37: figures, tables and supplement

All lists come from fixed seeds and each trial is one deterministic forward pass, so a rerun reproduces every number in the paper.

## Software

- Python 3.13.16, PyTorch 2.14.1 (CUDA 13.0), Transformers 5.22.1
- Models from Hugging Face (downloaded 1 December 2026):
  - `Qwen/Qwen2.5-1.5B-Instruct`
  - `Qwen/Qwen2.5-3B-Instruct`
  - `Qwen/Qwen2.5-7B-Instruct`
- Precision and attention: bfloat16, eager attention
- Packages: see `requirements.txt`

## Authorship and AI use

Joshua Panesar chose the research question and made all design and analysis decisions. The code and this documentation were written with the help of Claude (Anthropic). See the AI Use Statement in the paper.

## Licence

- Code: MIT
- Data and figures: CC BY 4.0
