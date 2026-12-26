<h1 align="center">BenchPress</h1>

<p align="center">
  <em>Evaluation Planning with Cognitive-Ability Tags Aligned to LLM Benchmark Score Patterns</em>
</p>

<p align="center">
  <b>https://ssu-nlp.github.io/BenchPress/</b>
</p>

<p align="center">
  <a href="https://youtu.be/zF_kGEbVKsI">Demo video</a>
</p>

<p align="center">
  <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/"><img src="https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey" alt="License: CC BY-NC-SA 4.0"></a>
</p>

<p align="center">
  <img src="assets/system_overview.png" alt="BenchPress system overview: Leaderboard Scores and Benchmark Corpus feed the Autotagging Loop (read benchmark item, tag cognitive abilities, build benchmark profile), which produces neighbor benchmarks, a customized benchmark set, and cognitive ability tags." width="100%">
</p>

## How it works

The system is a closed alignment loop with four LLM roles, driven by a single objective: the
cosine similarity between two benchmarks' ability-tag profiles should track how similarly the
two benchmarks rank models.

- **Mapper** — a lightweight model that tags each benchmark item on every ability axis. It runs
  at high concurrency and produces the raw per-item labels that aggregate into ability profiles.
- **Executer** — regenerates the ability vocabulary each iteration, proposing candidate axis
  sets of varying size.
- **Maker** — reduces per-item evidence into stable per-benchmark profiles via a cached
  map-reduce pass.
- **Improver** — proposes revisions to the tagging prompt and vocabulary. Samples are accepted
  only when they pass an alignment-improvement gate; otherwise the previous state is kept.

The loop optimizes an alignment loss (`L_align`, the error between tag-similarity and
score-ranking-similarity over benchmark pairs) alongside rank-correlation diagnostics
(`ρ_align`) and a tagging-quality term (`Δ_tag`). A candidate survives an iteration only if it
improves these metrics, so the vocabulary is grounded in observed score behavior rather than in
human intuition about categories.

Two stages produce the final artifacts:

- **Pre-experiment (Part 1)** — `autotagging_loop/pretrain.py` runs a single global alignment
  loop and emits the seed taxonomy: `final/I_star.txt` plus `data/cognitive_abilities.json`
  (the seed ability vocabulary).
- **Main experiment (Part 2)** — `autotagging_loop/main.py` (via the runner) reuses those seed
  artifacts and runs the validated loop over held-out splits of benchmarks and models, with
  best-iteration selection tuned for stability and generalization.

## Quickstart

Requires **Python ≥ 3.10** and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/SSU-NLP/BenchPress.git
cd BenchPress
uv sync
cp .env.example .env    # fill in your API keys
```

The `.env` file configures two provider endpoints: a small model for the Mapper and a larger
model shared by the Executer, Maker, and Improver. Each role in `benchpress_config.json` names
its own `base_url_env` / `api_key_env`, so roles can point at different providers without any
code changes.


## Running the demo locally

The demo has two parts. The Composer is the publishing backend; the Builder is the frontend.

```bash
# Publishing requires Hugging Face credentials (skip if you only want to preview)
uv run hf auth login --token "$HF_TOKEN"

# Composer — publishing backend → http://127.0.0.1:7860
uv run python benchpress/space/app.py

# Builder — frontend → http://localhost:5173/BenchPress/
cd benchpress/benchboard && npm install && npm run dev
```

The Composer requires no account, login, or user-provided token to preview compositions.
Publishing does require Hugging Face credentials: `uv run hf auth login` login once before starting
app.py and the Composer will pick up your credentials automatically. 
Generated demo repositories are public and prefixed with `demo-`.
See `benchpress/space/README.md` for the relevant Space secrets and deployment steps.

## Citation

```bibtex
@misc{jang2026benchpress,
  title  = {BenchPress: Capability-Targeted Evaluation Planning from LLM Benchmark Score Patterns},
  author = {Jang, Giyoon and Cho, Seonghyeon and Kim, Doyun and Song, Minsoo and
            Song, Jihun and Choo, Kyojun and Nam, Chailin and Park, Chanjun},
  year   = {2026},
  url    = {https://github.com/SSU-NLP/BenchPress}
}
```

## Acknowledgments

This work was supported by Korea Internet & Security Agency(KISA) grant funded by the Korea government(PIPC) (No.RS-2026-25526342, Development of Technologies for Preventing Sensitive Information Inference and Risk Assessment in Foundation Model Operations). This work was supported by the National Research Foundation of Korea(NRF) grant funded by the Korea government(MSIT) (RS-2026-25483747). Additionally, this research was supported by Culture, Sports and Tourism R&D Program through the Korea Creative Content Agency grant funded by the Ministry of Culture, Sports and Tourism in 2026 (Project Name: Develop AI agent technology to connect knowledge through public cultural facility-based discussion and communication, Project Number: RS-2026-25520645). This work was supported by the Institute of Information & Communications Technology Planning & Evaluation(IITP)-Innovative Human Resource Development for Local Intellectualization program grant funded by the Korea government(MSIT) (IITP-2026-RS-2022-00156360). Lastly, we gratefully acknowledge VESSL for providing GPU resources.

<p align="center">
  <img src="assets/vessl_logo.svg" alt="VESSL AI Logo" width="200"/>
</p>

## License

Released under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-nc-sa/4.0/) (CC BY-NC-SA 4.0). See [LICENSE](LICENSE) for the full text.

Anyone may use, share, and adapt this work for research and other non-commercial purposes, with attribution and under the same license. Commercial use is not permitted.
