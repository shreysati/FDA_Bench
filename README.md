# FDA_Bench

Do language models answer from the drug label in front of them, or from what they remember?

FDA_Bench is a benchmark of 516 multiple-choice questions about 30 US prescription drug labels from openFDA. Each question is asked in up to five conditions: with the full label in the prompt, with no label ("closed book"), with no label and the drug's name replaced by "Drug X" ("drug hidden"), and on a copy of the label where one value has been changed, with and without a notice saying so. Comparing the conditions separates reading the label from remembering the drug and from guessing off the answer options.

**Website with the results, figures and benchmark card:** <https://shreysati.github.io/FDA_Bench/>

## Main results

- With the label, four of the five models score 95 to 100% at every level, and every model gives the edited value on at least 94% of the edited-label questions. Reading the label is close to solved for these questions.
- Without the label, scores drop by 2 to 66 points, and the models spread out: 9 of 10 model pairs differ in closed book and all 10 differ with the drug hidden.
- With the drug's name hidden, GPT-6.2 Sol still scores 77 to 86%, against 20% by chance. A lot of what looks like memory comes from the answer options.

## Repository layout

```
config/                 Run settings: which questions, which models, how many runs
  pilot.yaml            Test run (100 requests)
  full.yaml             Full run (7,740 requests)
  cache_*.yaml          Two small runs that checked prompt caching works and doesn't change answers
data/
  00-simulated_data/    Simulated labels, questions and responses, used to build the pipeline
  01-raw_data/          Downloaded labels, the hand-labelling sheet, the level 4 edits,
                        and every model response (responses/full.jsonl)
  02-analysis_data/     The questions for each level, label text and results tables
  drug_list.csv         The 30 drugs (15 common, 15 less common)
scripts/                Numbered scripts, run in order (see below)
src/fda_bench/          Shared code for reading labels and scoring (with confidence intervals)
tests/                  Tests for the scoring code
website/                The Quarto website: index.qmd, styles, figures and tables
docs/                   The rendered website, served by GitHub Pages
```

## Reproducing the benchmark

You need [uv](https://docs.astral.sh/uv/), [Quarto](https://quarto.org/) and an [OpenRouter](https://openrouter.ai/) API key. Every script has a preamble that says what it does, what it needs and what it writes.

1. Install the packages: `uv sync`
2. Put your OpenRouter key in a file called `.env` in the repository folder: `OPENROUTER_API_KEY=sk-or-...` (the file is ignored by git).
3. Build the questions:

   ```
   uv run python scripts/01-download_data.py
   uv run python scripts/02-build_level1_items.py
   uv run python scripts/03-make_labelling_sheet.py
   uv run python scripts/04-build_level_2_3_items.py
   uv run python scripts/07-build_level_4_items.py
   uv run python scripts/08-build_masked_items.py
   ```

   Script 01 saves the labels, so later runs use the same versions even after the FDA updates them. Script 03 makes the blank sheet for the level 2 and 3 questions; the filled-in sheet is `data/01-raw_data/hand_labels.csv`.

4. Check the pipeline without spending money, then do the test run:

   ```
   uv run python scripts/05-query_models.py config/pilot.yaml --dry-run
   uv run python scripts/05-query_models.py config/pilot.yaml
   ```

5. Do the full run (about US$35), score it and make the figures and the website:

   ```
   uv run python scripts/05-query_models.py config/full.yaml
   uv run python scripts/06-score_responses.py config/full.yaml
   uv run python scripts/09-make_figures.py config/full.yaml
   quarto render website
   ```

   Script 05 saves each response as it arrives. If it stops, run it again and it only sends the requests that are missing.

6. Run the tests: `uv run pytest`

The confidence intervals come from resampling labels 2,000 times and the model comparisons from 10,000 sign flips, both with seed 853, so the results tables come out the same on every run. The model replies themselves will differ if you query the models again.

The code is formatted and checked with Ruff (`uv run ruff format` and `uv run ruff check`).

## Models tested

All five were called through OpenRouter with their provider's default settings, each question three times, between 3 and 4 December 2026 (Toronto time).

| Model | OpenRouter identifier |
|:--|:--|
| GPT-6.2 Sol | `openai/gpt-6.2-sol` |
| DeepSeek V4 Pro | `deepseek/deepseek-v4-pro-0813` |
| Claude Haiku 5.5 | `anthropic/claude-haiku-5.5` |
| Command A+ | `cohere/command-a-plus` |
| Mistral Small 4 | `mistralai/mistral-small-2603` |

## Data

The drug labels come from the openFDA drug label API and were downloaded on 30 November 2026. FDA drug labels are public US government documents. The questions, edits and answers in this repository are released under the MIT licence along with the code.

## Statement on LLM usage

We used Claude Opus 5.5 (Anthropic, model identifier `claude-opus-5-5`) between 22 November and 6 December 2026, through the Claude app's agent mode. This works as a coding agent: it wrote, ran and tested code in its own workspace, and it read and edited the files in this repository. We used it to:

- write and debug the Python scripts, the scoring code and the tests;
- draft the level 2 and 3 questions, answers and wrong options from the label text, which we then checked against the labels one by one and rewrote or replaced where needed;
- design the website (its styles, figures, tables and JavaScript);
- fix the website text's grammar and punctuation;

Because Claude drafted the level 2 and 3 questions, Claude Haiku 5.5 may have an advantage on them; the website lists this as a limitation. The five models in "Models tested" were only used as the subjects of the benchmark. 

Grammarly was also used to review the website text's grammar and punctuation, as well as rephrasing awkward or wordy sentences.

## Software

Python, pandas, NumPy, PyArrow, PyYAML, Requests, python-dotenv, the OpenAI Python library, Matplotlib, tabulate, pytest, Ruff, uv and Quarto. Full citations are in the reference list on the website and in `website/references.bib`.

## Author

Shrey Sati, University of Toronto: shrey.sati@mail.utoronto.ca
