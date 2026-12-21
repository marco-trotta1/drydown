# Reproduce Drydown

Use Python 3.13 and [uv](https://docs.astral.sh/uv/) from the repository root. The lock file records the dependency versions.
Use a clean clone to compare the outputs. The commands overwrite the corresponding local results.

## Score the release

```sh
uv sync --frozen --extra national
make test
make reproduce
```

After installation, the scoring code needs no network connection. Set `UV_OFFLINE=1` to check this.
`make national` verifies the extract and neural weights, fits the trees, scores the saved neural networks and draws the figures.
`make pilot` fits the five-site classifiers, evaluates GFS and AIFS and runs the field replacement analysis.
`make paper` renders the figures and the reviewed [research note](paper/report.md).
The prose and tables in the note describe this release. They do not change automatically when you run a new experiment.

Use the [national ledger](results/national/ledger.csv.gz) to inspect each 48-hour decision.
For example, run the following check with the project Python.

```python
import pandas as pd

rows = pd.read_csv("results/national/ledger.csv.gz")
for model in ("history", "weather", "balance", "residual"):
    flag = rows[model + "_alert"]
    print(model, int(flag.sum()), int((flag * rows.event).sum()))
```

## Refit the neural models

`make fit` overwrites the 60 sets of weights and training logs. Run it in a separate checkout.
Use `make score` to evaluate a refit without requiring the release hashes.
Use `make paper` to redraw the figures. Keep the reviewed prose separate from new results.

Use `uv run --frozen --extra national python -m national.train --kind balance` to refit one architecture.
The release trained the four architectures concurrently. Each process used one CPU thread and deterministic PyTorch operations.
Timing columns vary across runs. Numeric results can differ across hardware and library builds.
The model parameters are plain NumPy arrays. No model requires pickle.

Each network has 6,345 trainable parameters. The history encoder maps 73 inputs to 48 and then 24 channels.
The shared step maps 32 inputs through 32 hidden units to 17 outputs.
The sensor lags are 0, 6, 12, 24, 48 and 168 hours. The model includes missingness indicators.
Missing inputs use the local seasonal median or 0.25 if no median exists.
The current 5 cm observation is mandatory. Missing targets contribute no training loss.
Use AdamW with learning rate 0.005, batch size 2,048 and gradient norm limit 1.
Stop after five epochs without improvement or 30 total epochs.
Select the lowest 2019 validation CRPS separately for each fold and seed. The seeds are 8325, 8326 and 8327.
The published probabilities average the three seed probabilities.
The [training logs](models/) contain per-epoch validation scores, selection flags and elapsed seconds.

## Rebuild the data

This path transfers tens of gigabytes. Use the released extracts for normal evaluation.
First populate the pilot cache with the [pilot instructions](data/README.md).
Then run `make raw`. The downloaders reuse completed files. Repeat a failed stage to resume.
The [source guide](data/national/README.md) specifies the variables and time conventions.
The station archive can change after retrieval. Check the hash differences before refitting.

The [raw manifest](data/national/raw.sha256.gz) records the NOAA files and directories, grid metadata and cropped arrays.
The gridded entries hash decoded crops. They do not hash the original global byte streams.
Use `gzip -dc data/national/raw.sha256.gz | shasum -a 256 -c -` from the root after retrieval.
The [fit revision](data/national/fit-revision.txt) identifies the code when training began.
The [release manifest](data/national/SHA256SUMS) covers the extract files and weights.

## Read the outputs

| File in results/national | Interpretation |
|---|---|
| decline.csv, crossing.csv | Hits, recall, precision, Brier score and distinct episodes by budget and lead |
| *_pairs.csv | Recall difference against the named reference with station and calendar-month intervals |
| *_reliability.csv | Predicted and observed fractions in each nonempty probability bin |
| issuance.csv | All warnings spent, including alerts with missing verification |
| fixed.csv, cutoffs.csv | Fixed score thresholds by fold and results on verified days |
| slices.csv, timing.csv | Subgroups of the original decisions and the hourly verification audit |
| continuous.csv | Error in m³/m³ by depth and lead. Positive gain reduces MAE against persistence |
| seeds.csv | Individual fits at 48 hours, before probability averaging |
| transfer.csv | Matched scores under changes of forecast source. Positive Brier gain means less error |
| external.csv, external_scores.csv | Frozen national networks on the five-site pilot calendar |

The intervals resample whole stations or shared year-month blocks 3,000 times with seed 8325.
Alerts remain fixed. The two interval types describe separate sources of variability.
They condition on the fitted models, the threshold estimates and this sample.
Draws without events cannot define recall. The paired files report the valid draw counts.
Do not read the exploratory contrasts as independent hypothesis tests.

## Exploratory follow-up

After seeing the primary results, I repeated the weather swaps through the winning tree classifier.
`followup.csv` records these comparisons and separate temperature-only and rain-only refits.
`changes.csv` counts shared and switched warnings. `priority.csv` tests a fixed rule that ranks forecasts below 1 mm first.
`priority_issuance.csv` includes days without later verification for the rain-prioritized wetness rule.

On the release CPU, median fitting times across 15 runs per architecture were 16.8 seconds for the balance model and 12.1 for the residual.
Their ranges were 13.6–19.4 and 7.0–14.6 seconds. Two passes over 96,434 test starts each took about 0.58 seconds for the balance model and 0.41 for the residual.
The primary tree suite took 240 and 243 seconds to fit and score 90 models across two runs. This is local execution with no paid compute or forecast API. Electricity and network costs were unmetered.
