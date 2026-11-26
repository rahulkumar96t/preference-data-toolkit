# preference-data-toolkit

[![CI](https://github.com/rahulkumar96t/preference-data-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/rahulkumar96t/preference-data-toolkit/actions/workflows/ci.yml)

A Python package and CLI (`prefkit`) for the human-feedback step of RLHF. It takes raw pairwise
preference judgments (A vs B, possibly several raters per item), measures how much the raters
agree, checks for length, position and rater-level bias, aggregates the labels (majority vote or
Dawid-Skene), ranks the systems that produced the responses (Bradley-Terry and Elo with
bootstrap intervals), and exports filtered DPO and reward-model pairs. It runs on two public
human-preference datasets and on a seeded synthetic set with planted rater problems. A full
report takes about 15 seconds on a laptop CPU.

## Problem

Preference data is noisy in ways that are easy to miss. Raters disagree, some raters are careless
or systematically wrong, longer answers win more often regardless of quality, and the response
shown first can have an edge. A reward model or a DPO run trained on this data learns all of it.
Before training, you want answers to four questions:

1. How much do the raters agree, and on which items do they not?
2. Is there evidence of length or position bias, and which raters drive it?
3. What is the best single label per item when raters disagree?
4. What is left after filtering, and what did each filter remove?

## Data

Both datasets are downloaded at runtime by `prefkit download` from a fixed Hugging Face commit
(the `resolve/<sha>/` URL, never `main`). Each file is checked against a pinned SHA-256 and stored
in the gitignored `data/raw/` folder.

| | HelpSteer2 preference subset | MT-bench human judgments |
|---|---|---|
| source | [`nvidia/HelpSteer2`](https://huggingface.co/datasets/nvidia/HelpSteer2), `preference/preference.jsonl.gz` | [`lmsys/mt_bench_human_judgments`](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments), `human` split (parquet) |
| revision | `990b2711a36180dd19d9c94b8627844866f8982a` | `f7d2896d2cc5d80f8b55c2bbc722613555233c25` |
| file | 15,339,272 bytes, SHA-256 `a5cd4860…f236907c379f42eff1ba18da55204b` | 738,612 bytes, SHA-256 `4877bc46…f4c473032694a01322f5769` |
| licence | CC-BY-4.0 | CC-BY-4.0 |
| size | 9,125 response pairs (8,677 train, 448 val), 30,812 individual preferences | 3,355 judgments on 80 questions x 2 turns, 6 chat models |
| raters | 1-6 per pair (mostly 3); **no rater ids** | 65 judge ids (`author_*`, `expert_*`; mostly graduate students per the card), 1-7 per item, 4-205 judgments each |
| label | strength -3 (response 1 much better) .. +3 (response 2 much better) | model A wins / model B wins / tie |
| order shown | "Response 1" then "Response 2" (assumed: response 1 first) | `model_a` assumed shown first; 582 items appear in both orders |
| source field | none | model name |

Full SHA-256 values are in [`datasets.py`](src/prefkit/datasets.py) and
[`reports/metrics.json`](reports/metrics.json).

- **HelpSteer2-Preference** (Wang et al., 2024, arXiv:2410.01257) publishes every individual
  preference in `all_preferences_unprocessed`, plus the authors' own aggregate
  (`preference_strength`, the mean of the three most similar preferences), kept here as a
  reference label. The adapter treats each individual preference as one judgment.
- **MT-bench human judgments** (Zheng et al., 2023, *Judging LLM-as-a-judge with MT-Bench and
  Chatbot Arena*, arXiv:2306.05685). An item is (question, turn, unordered model pair). One
  duplicated (judge, item) row is dropped, leaving 3,354 judgments on 1,814 items. Model names
  become `model-1` … `model-6` (alphabetical order of the original names) in everything this
  repository writes, so committed reports do not carry third-party product names;
  `prefkit rank mtbench --show-names` prints the mapping locally.
- **Synthetic** ([`synthetic.py`](src/prefkit/synthetic.py)), seeded and documented. True labels come
  from a Davidson model (Bradley-Terry with ties) over 8 sources. Response lengths are independent
  of quality. Presentation order is random. 30 raters: 15 careful (85 % accurate), 5 noisy (60 %),
  3 spammers (uniform random), 3 "flippers" (swap A and B 80 % of the time), 2 position-biased
  (pick the first-shown response 60 % of the time) and 2 length-biased (pick the longer one 60 %
  of the time). Each item gets 3 raters. Ground truth is known, so recovery can be measured.

## Approach

```mermaid
flowchart LR
    hf[("Hugging Face files<br/>pinned commit + SHA-256")] --> ds["datasets.py<br/>download + adapters"]
    gen["synthetic.py<br/>seeded generator,<br/>planted truth + bad raters"] --> ps
    own[("your own JSON lines")] --> ps
    ds --> ps[("schema.py<br/>PreferenceSet:<br/>items + judgments")]
    ps --> agr["agreement.py<br/>Cohen, Fleiss,<br/>Krippendorff, entropy"]
    ps --> bia["bias.py<br/>length, position,<br/>rater outliers"]
    ps --> agg["aggregate.py<br/>majority vote,<br/>Dawid-Skene EM"]
    ps --> rnk["ranking.py<br/>Bradley-Terry, Elo,<br/>prompt bootstrap"]
    agg --> exp["export.py<br/>ordered filters<br/>+ removal counts"]
    exp --> out[("DPO jsonl<br/>reward-model jsonl")]
    agr & bia & agg & rnk & exp --> rep["report.py + plots.py<br/>metrics.json, summary.md,<br/>summary.png"]
```

- **Schema.** Two tables: items (prompt, response A, response B, optional sources and split, and
  whether both responses answer the same context) and judgments (item, rater, choice in
  {A, tie, B}, optional strength, which response was shown first). Labels have a fixed order
  (A, tie, B), which doubles as an ordinal scale of how much A is preferred.
- **Agreement.** Cohen's kappa per rater pair, Fleiss' kappa (generalised to a varying number of
  raters per item), Krippendorff's alpha (nominal, ordinal and interval, coincidence-matrix form,
  missing values allowed), per-item label entropy, and pooled pairwise agreement with and without
  ties. All written from the formulas with numpy.
- **Bias.** Length: share of decisive judgments won by the longer response, and a logistic
  regression (IRLS, Wald errors) of "A wins" on log2(length A / length B). Position: share won by
  the first-shown response, with a binomial test. Raters: three one-rater-versus-rest binomial
  tests (low agreement with the other raters' majority, first-shown preference, longer-response
  preference), Bonferroni-corrected over raters with at least 20 judgments.
- **Aggregation.** Majority vote (an item with a split plurality becomes a tie) and Dawid-Skene
  EM with per-rater 3x3 confusion matrices, initialised from the soft majority vote, Laplace
  smoothing on every cell.
- **Ranking.** Bradley-Terry by the MM algorithm (Hunter, 2004), ties as half wins, a 0.5-game
  prior per ordered pair. Elo with K = 4, averaged over 100 random match orders. Both on the Elo
  scale (400 points = 10x odds). 95 % intervals from a bootstrap that resamples prompts, not
  judgments, because judgments on one prompt are correlated.
- **Export.** Filters run in a fixed order and each records how many items it removed: responses
  that continue different contexts, identical or empty responses, ties, too few raters, agreement
  below a threshold, too long (characters), duplicate pairs (if duplicates disagree on the winner,
  all copies go). DPO rows are `prompt / chosen / rejected`; reward-model rows add `id`,
  `agreement`, `n_raters` and `margin` (mean signed strength toward the chosen side).

## Results

Measured on an Apple M4 Pro (12 cores, 24 GB), CPU only, Python 3.12.11, numpy 2.5.5,
scipy 1.18.1. Command: `uv run prefkit report --out reports` (all items, both splits of each
dataset; 1,000 bootstrap replicates; 20 synthetic seeds). Run time: 15.4 s wall, 14.9 s user CPU,
292 MiB peak RSS (`/usr/bin/time -l`). Inside that, 11.4 s is the synthetic benchmark and 1.6 s is
the MT-bench ranking bootstrap. Other jobs were running on the machine (load average 11-14). A
second run gave identical numbers. Everything below is in
[`reports/metrics.json`](reports/metrics.json) and [`reports/summary.md`](reports/summary.md).

![Length effect, MT-bench ranking, synthetic aggregation](reports/summary.png)

### Agreement (items with two or more judgments)

| | HelpSteer2 preference | MT-bench human |
|---|---:|---:|
| items (all / with 2+ judgments) | 9,125 / 9,124 | 1,814 / 960 |
| judgments | 30,812 | 3,354 |
| Fleiss' kappa (A / tie / B) | 0.503 | 0.494 |
| Krippendorff's alpha, nominal | 0.452 | 0.485 |
| Krippendorff's alpha, ordinal (signed strength; B < tie < A) | 0.565 | 0.576 |
| pairwise agreement, all pairs | 68.8 % | 65.5 % |
| pairwise agreement, both judgments decisive | 68.8 % | 82.7 % |
| unanimous items | 58.4 % | 59.8 % |
| Cohen's kappa, rater pairs with >= 10 shared items | n/a (no rater ids) | 13 pairs, median 0.544, range 0.03-0.86 |

- **HelpSteer2 raters never chose 0.** All 30,812 individual strengths are +-1, +-2 or +-3, yet the
  published label is 0 (tie) for 2,007 of 9,125 pairs: ties come from averaging. On the 7,118
  pairs with a decisive published label, the majority direction of the individual preferences
  matches it on 7,116 (99.97 %), which checks the adapter's sign convention.
- **Moderate agreement on both.** Kappa and alpha near 0.5 mean raters agree well above chance but
  disagree on about a third of pairs. On MT-bench, most disagreement involves a tie: two judges
  who both pick a side agree 82.7 % of the time. The dataset card describes human-human agreement
  at about this level (just over 80 %).

### Bias

| | HelpSteer2 preference | MT-bench human |
|---|---:|---:|
| longer response wins (decisive judgments) | 56.5 % of 30,787 (95 % CI 56.0-57.1) | 69.3 % of 2,550 (67.4-71.0) |
| logistic slope per doubling of length ratio | 0.141 +- 0.007 (odds x1.15), p = 3e-81 | 0.480 +- 0.026 (odds x1.62), p = 4e-74 |
| first-shown response wins | 47.3 % of 30,812, p = 1e-20 | 50.2 % of 2,575, p = 0.84 |
| raters flagged | n/a | 1 of 65 (position: 77.5 % first-shown over 40 decisive judgments) |

- These are associations. A longer answer is often a better answer, so a positive slope on real
  data does not prove that raters reward length for its own sake. The synthetic set, where length
  is independent of quality by construction, shows the checks find a planted effect: with 2 of 30
  raters length-biased, the pooled longer-wins rate is 52.0 % (p = 0.005, seed 0) and both biased
  raters are flagged in every seed (below).
- On HelpSteer2, response 2 wins 52.7 % of decisive preferences. Response 1 was always listed
  first, so a slot effect and the way responses were assigned to slots cannot be told apart. On
  MT-bench, where both orders occur, there is no overall position effect.

### Aggregation: majority vote vs Dawid-Skene

Synthetic data, 2,000 items x 3 raters per seed, accuracy against the planted labels (A / tie / B),
20 seeds:

| rater pool | majority vote | Dawid-Skene | difference (mean +- sd) | seeds where DS is better |
|---|---:|---:|---:|---:|
| planted bad raters (15 careful, 5 noisy, 3 spammers, 3 flippers, 2 position, 2 length) | 0.757 | 0.878 | +0.121 +- 0.010 | 20 / 20 |
| careful and noisy only (20 careful, 10 noisy) | 0.873 | 0.898 | +0.025 +- 0.007 | 20 / 20 |

- Dawid-Skene learns that flippers say B when the answer is A and reads their votes in reverse;
  majority vote counts them against the truth. It also gives spammers and noisy raters less
  weight. Without spammers, flippers or biased raters the gain shrinks to 2.5 points.
- Dawid-Skene's estimated per-rater accuracy has a Spearman correlation of 0.936 +- 0.026 with the
  raters' actual accuracy.
- Outlier flags over 20 seeds (600 rater instances): spammers and flippers 100 % flagged for low
  agreement; position raters 100 % flagged for position; length raters 100 % flagged for length;
  careful raters 0 % flagged; noisy raters 2 % flagged.
- On MT-bench (no ground truth), Dawid-Skene and majority vote give the same label on 88.5 % of
  1,814 items. 204 of the 209 differences are split votes that majority vote calls a tie and
  Dawid-Skene resolves to one side using the judges' estimated reliability. Estimated judge
  accuracy: median 0.644, range 0.40-0.83.

### Ranking

MT-bench, 3,354 judgments on 160 prompts (question x turn), 1,000 prompt-level bootstrap
replicates for Bradley-Terry and 200 for Elo:

| rank | model | Bradley-Terry | 95 % CI | Elo | 95 % CI |
|---:|---|---:|---|---:|---|
| 1 | model-4 | 1176 | 1151-1203 | 1175 | 1136-1220 |
| 2 | model-2 | 1111 | 1084-1139 | 1109 | 1070-1154 |
| 3 | model-3 | 1104 | 1084-1122 | 1104 | 1061-1142 |
| 4 | model-6 | 990 | 970-1011 | 990 | 953-1026 |
| 5 | model-1 | 868 | 841-895 | 869 | 833-911 |
| 6 | model-5 | 751 | 719-780 | 753 | 712-794 |

Bradley-Terry and Elo give the same order. The intervals of ranks 2 and 3 overlap almost fully:
this data does not separate those two models. Elo intervals are wider because Elo adds
match-order noise.

Synthetic recovery of the planted strengths, Kendall tau between fitted Bradley-Terry strengths
and the true ones (mean over 20 seeds):

| setting | raw judgments | majority labels | Dawid-Skene labels | true labels (no rater noise) |
|---|---:|---:|---:|---:|
| 8 sources, strength sd 1.0 (default) | 0.925 | 0.914 | 0.946 | 0.943 |
| 12 sources, strength sd 0.3 (close) | 0.670 | 0.685 | 0.776 | 0.801 |

When sources are close in strength, rater noise costs ranking accuracy, and fitting on
Dawid-Skene labels recovers most of the gap to noise-free labels.

### Export

`uv run prefkit export helpsteer2 --format dpo --out data/exports/helpsteer2_dpo.jsonl --max-chars 6000`
writes a 31 MB file in about 1 s wall (0.96-0.99 s warm, 15.6 s on the first run after a
reboot); the reward-model file and the strict variant take about the same:

| HelpSteer2, 9,125 items in | default | strict (`--min-agreement 0.75 --min-raters 3`) |
|---|---:|---:|
| identical or empty responses | -1 | -1 |
| majority vote is a tie | -184 | -184 |
| fewer than 3 raters | | -627 |
| agreement below 0.75 | | -2,524 |
| longer than 6,000 characters (prompt + longer response) | -239 | -160 |
| duplicate pairs | 0 | 0 |
| **pairs written** | **8,701** | **5,629** |

In the default file, 175 of 8,701 pairs (2.0 %) have a margin <= 0: the majority picked one side,
but the mean strength is zero or favours the other (for example two "slightly better" against
one "much better"). The reward-model file keeps the margin so a trainer can filter or weight these.

MT-bench exports 609 pairs by default: 904 turn-2 items go first, because each model's second
answer follows its own first answer, so the two responses do not share a prompt.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned in `.python-version`.

```bash
make install   # uv sync --locked
make data      # prefkit download: both files, SHA-256 checked (about 16 MB)
make report    # reports/metrics.json, reports/summary.md, reports/summary.png
make export    # data/exports/helpsteer2_{dpo,rm}.jsonl (+ .summary.json each)
make test
```

`prefkit download --dataset mtbench --url <mirror>` fetches from a mirror; the checksum is still
enforced.

## Usage

```bash
uv run prefkit agreement mtbench                  # kappa, alpha, entropy, Cohen pairs
uv run prefkit bias helpsteer2                    # length + position (+ raters when ids exist)
uv run prefkit aggregate mtbench                  # majority vs Dawid-Skene, rater accuracy
uv run prefkit rank mtbench --bootstrap 1000      # Bradley-Terry + Elo with intervals
uv run prefkit export helpsteer2 --format rm --aggregator reference \
    --out data/exports/helpsteer2_rm_published.jsonl   # use the dataset's own labels
uv run prefkit synth --out data/synthetic.jsonl --seed 1
uv run prefkit report --datasets helpsteer2,mtbench,synthetic --out /tmp/report
```

Every analysis command prints JSON. Any command also accepts a path to your own data as JSON
lines, one judgment per line:

```json
{"item_id": "q17", "prompt": "...", "response_a": "...", "response_b": "...",
 "rater_id": "r04", "choice": "a", "strength": 2, "shown_first": "b",
 "source_a": "model-x", "source_b": "model-y"}
```

`choice` is `a`, `b` or `tie`. `rater_id`, `strength`, `shown_first` and the sources are
optional; checks that need them are skipped when they are missing.

## Design decisions and trade-offs

- **Items and judgments are separate tables.** Long texts are stored once per item, not once per
  rater, and per-item and per-rater grouping are single passes. Metrics run on integer arrays.
- **Ties are real labels.** The scale is A < tie < B, so ordinal alpha and Dawid-Skene treat a tie
  as its own class. When the majority vote is split, the item becomes a tie instead of being broken
  at random. A contested item carries no usable preference, and the export drops ties anyway.
- **Dawid-Skene starts from the majority vote.** EM on confusion matrices has a label-switching
  symmetry. Starting from the soft majority vote pins the permutation as long as raters are better
  than chance on average. Laplace smoothing keeps raters with few judgments (6 MT-bench judges
  have fewer than 20) from getting 0/1 confusion estimates.
- **Rater flags are binomial tests, not z-scores.** MT-bench judges have 4 to 205 judgments
  (median 44). A z-score on their rates treats them alike. A one-rater-versus-rest binomial test with a Bonferroni correction
  takes the count into account. On the synthetic set it flags no careful rater in 20 seeds.
- **Bootstrap over prompts.** On MT-bench, every judgment on a question shares the question's
  difficulty. Resampling judgments would give intervals that are too narrow. The bootstrap draws
  prompts and weights their judgments by how often each was drawn.
- **Bradley-Terry first, Elo for comparison.** Bradley-Terry does not depend on match order and
  the MM update converges without step-size tuning. Elo is included because people know the
  scale; averaging over 100 orders with a small K brings it close to Bradley-Terry.
- **Agreement metrics from the formulas, checked against references.** No extra dependency. Unit
  tests use textbook values. During development, Krippendorff's alpha, Fleiss' kappa and Cohen's
  kappa were also compared against the `krippendorff`, `statsmodels` and `scikit-learn`
  implementations on random data, and matched to 1e-9. Those packages are not dependencies.
- **Pinned data, light dependencies.** numpy, scipy, pyarrow and matplotlib only; no pandas, no
  torch. Data comes from a fixed commit with a checksum. The report is deterministic: two runs gave
  identical metrics.

## Testing

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest -q
```

51 tests, 5.0 s by pytest's timer (7.3 s wall with start-up), no network.

- **Agreement:** Krippendorff's alpha on the Krippendorff (2011) example (nominal 0.743, ordinal
  0.815, interval 0.849), Fleiss' kappa on the classic 10 x 14 example (0.210) and a hand-computed
  varying-raters case, Cohen's kappa on a 2x2 textbook table (0.4), pairwise agreement and entropy
  by hand.
- **Statistics:** logistic regression recovers known coefficients; Wilson intervals and binomial
  tests.
- **Bias:** constructed sets with a known longer-wins rate and slot preference; planted raters in
  the synthetic set are flagged and careful raters are not.
- **Aggregation:** majority-vote tie rules; Dawid-Skene beats majority vote on planted noise,
  learns the flippers' confusion matrix and matches unanimous raters.
- **Ranking:** Bradley-Terry recovers exact strengths from expected win counts and matches a
  logistic-regression MLE; the prior keeps an unbeaten source finite; Elo conserves points;
  bootstrap intervals bracket the estimate and are reproducible per seed.
- **Data:** both adapters run on raw-format samples in `tests/fixtures/`, copied verbatim from
  the pinned files (CC-BY-4.0): 35 HelpSteer2 rows (31 KB) and 116 MT-bench rows from 4 questions
  and 5 of the 6 models (11 KB). Download is tested through a `file://` URL: checksum match,
  reuse of a verified copy, and a mismatch that leaves no file behind.
- **Export:** every filter on a hand-built set, conflicting duplicates, margins, DPO and
  reward-model formats, the three aggregators.
- **CLI:** `report` end to end on the fixtures (JSON, Markdown, PNG under 300 KB), plus every
  other command and the missing-data error.

## Limitations and roadmap

- HelpSteer2 has no rater ids, so pairwise Cohen's kappa, Dawid-Skene and rater flags only run on
  MT-bench and the synthetic set. HelpSteer2 added a 4th and 5th rater when the first three
  disagreed. Items with more raters are therefore harder, and agreement pooled over all ratings is
  lower than a fixed three-rater design would show. This is not corrected for.
- The presentation order is an assumption for HelpSteer2 ("Response 1" first) and an inference
  for MT-bench (`model_a` first). Neither dataset card states it.
- Dawid-Skene assumes a rater's errors depend only on the true label. Position- and length-biased
  raters break that assumption. It still helps on the synthetic set, but it does not model them.
- The synthetic gains depend on the planted rater mix. With no adversarial raters the improvement
  over majority vote is 2.5 points, not 12.
- `--max-chars` counts characters, not tokens. A tokenizer-based limit belongs in the training
  repository, which knows its tokenizer.
- Possible next steps: item difficulty in the aggregation model (GLAD), a Davidson tie model in
  Bradley-Terry, agreement restricted to the first three HelpSteer2 raters, and an adapter for
  datasets with per-rater ids at larger scale.

## Next steps in the pipeline

The exported files feed the next two stages, built as separate repositories:

- [reward-model-training](https://github.com/rahulkumar96t/reward-model-training): trains a
  pairwise reward model on preference pairs like `helpsteer2_rm.jsonl`.
- [dpo-lora-finetune](https://github.com/rahulkumar96t/dpo-lora-finetune): preference-tunes a small
  language model with DPO and LoRA on `prompt / chosen / rejected` pairs like
  `helpsteer2_dpo.jsonl`.

## Project layout

```
src/prefkit/
  schema.py      Item, Judgment, PreferenceSet; JSON-lines interchange
  datasets.py    pinned downloads with SHA-256; HelpSteer2 and MT-bench adapters
  synthetic.py   seeded generator with planted truth and rater kinds
  agreement.py   Cohen, Fleiss, Krippendorff, entropy, pairwise agreement
  bias.py        length bias, position bias, rater outlier tests
  aggregate.py   majority vote, Dawid-Skene EM
  ranking.py     Bradley-Terry (MM), Elo, prompt-level bootstrap
  export.py      ordered filters, DPO / reward-model JSON lines
  stats.py       Wilson intervals, binomial tests, IRLS logistic regression
  report.py      full report and synthetic benchmark
  plots.py       summary figure
  cli.py         prefkit command
reports/         output of `prefkit report` (metrics.json, summary.md, summary.png)
tests/           unit and end-to-end tests; fixtures/ holds the two small data samples
```

## License

MIT, see [LICENSE](LICENSE). The datasets are not part of this repository except for the two
small test samples, which are CC-BY-4.0 and attributed above (HelpSteer2: Wang et al., 2024;
MT-bench human judgments: Zheng et al., 2023).
