# NFL 4th Down Coach Tendency Predictor

Predicts what an NFL head coach will actually do on 4th down (go for it,
punt, or attempt a field goal), based on their real historical decisions,
the game situation, and how much head-coaching experience they have. This
models actual tendency, not the win-probability-optimal choice.

## Why tendency, not optimal decision

Plenty of public models already answer "what should a coach do here." This
one answers a different question: "what will this specific coach actually
do here," learned from their real decision history. The two often disagree,
and that gap is part of the point.

## How it works

1. **Ingest**: pulls play by play and schedule data from nflverse
   (`nfl_data_py`) for 2010 through the most recent completed season,
   cached locally as parquet.
2. **Feature engineering**: filters play by play down to genuine 4th down
   decisions (excludes penalty-negated plays, kneels, and other noise),
   attaches the head coach who made the call, and builds situational
   features (down and distance, field position, score, time, timeouts,
   home/away, and career decisions coached so far). Career decisions is
   counted from the start of the loaded data window (2010), not from a
   coach's actual first game as a head coach, so a coach whose tenure
   started earlier will show an artificially low count in their early
   loaded seasons.
3. **Modeling**: trains two tendency models side by side on a time-based
   split (train on earlier seasons, test on the most recent ones, no
   leakage):
   - An XGBoost baseline with coach as a categorical feature.
   - A PyTorch model with a learned per-coach embedding. It normalizes its
     situational features, whose raw scales differ by orders of magnitude:
     season runs 2010 to 2024, game seconds remaining runs 0 to 3600. It
     trains in shuffled mini batches rather than one full batch step per
     epoch.
   - Averaging the two models' predicted probabilities beats either model
     alone. That ensemble adds no extra training. See Results below.
   - A separate conversion model, trained on situation alone with no coach
     feature, predicts the odds a 4th down attempt succeeds if a team goes
     for it. Whether a conversion works is a property of the down, distance,
     and field position, not of who called the play, so this model is
     situation-only rather than coach-specific like the two above.
4. **Cold start**: a coach's first 4th down decision as a head coach comes
   with zero track record, regardless of background. The two models handle
   this differently. The XGBoost model treats an unseen coach as a missing
   categorical value and routes the prediction through whatever default
   split direction it learned during training. The embedding model has no
   learned vector for an unseen coach, so it substitutes the mean of every
   trained coach's embedding in its place. Neither of these is shrinkage;
   shrinkage is a separate step described next.
5. **Analysis**: produces a per-coach tendency report comparing each
   coach's observed decision rate against a coach-agnostic situational
   baseline rate, blended by sample size using empirical Bayes shrinkage
   (`weight = n / (n + k)`), so the report regresses a coach's early
   decisions toward the baseline instead of showing noisy extremes. The
   same report also carries each coach's real go-for-it success rate: a raw
   observed rate with no shrinkage, since whether a conversion works is
   treated as a property of the situation, not the coach.
6. **Findings**: writes five aggregations to `findings.json`, which powers
   the findings page: situational go-for-it splits by distance, conversion
   odds by distance from the conversion model, the league-wide go-for-it
   rate trend by season, the top coaches by go-for-it rate within each
   distance bucket, and a win-probability outcome breakdown by whether the
   team was trailing, tied, or leading. The leaderboard applies a minimum
   sample size.

## Results

Validated against real nflverse data, not synthetic test fixtures:
trained on 2010-2023, held out the entire 2025 season as a test set the
models never saw.

| Model | Test accuracy | Test log loss |
|---|---|---|
| XGBoost baseline | 88.3% | 0.295 |
| PyTorch embedding | 87.6% | 0.301 |
| Ensemble (average of both) | 88.9% | 0.271 |

For context, always guessing the most common decision (usually punt, roughly
55-65% of situations) would only get accuracy into the 50s or 60s, so both
models are learning real situational signal, not just the majority class.

Shrinkage behaves as designed in the tendency report. A coach with only 15
decisions on record gets shrunk hard toward the situational baseline
(`shrinkage_weight` around 0.6); a coach with 1,500+ decisions barely moves
off their own observed rate (`shrinkage_weight` above 0.99).

The pregame point spread was tested as a feature and rejected: it made no
measurable difference, because in-game context like score and time already
dominates the decision. The embedding model was also undertrained on real
data at first, at 46% accuracy, worse than random guessing, until its
features were normalized, which is why that normalization step exists.

## Setup

Requires Python 3.11 (nfl_data_py's pinned pandas version has no Python 3.12
wheel).

```bash
py -3.11 -m venv .venv
.venv/Scripts/python -m pip install --upgrade pip
.venv/Scripts/python -m pip install -e ".[dev]"
```

## Running the tests

```bash
.venv/Scripts/python -m pytest
```

All tests use small synthetic fixtures rather than live data, so they run
offline in a few seconds.

## Running the full pipeline

```bash
.venv/Scripts/python scripts/run_pipeline.py
```

This downloads and caches 2010-2024 play by play and schedule data on first
run (a few hundred MB, several minutes), then trains the models and prints
a coach tendency report. Pass `--model-dir models` to also save the trained
models to disk (`baseline/`, `baseline_no_coach/`, `embedding/`,
`conversion/`) along with `findings.json`, so a later run, or a future web
app, can load them instead of retraining or recomputing from scratch.

To reproduce the Results numbers above (train 2010-2023, test on 2025):

```bash
.venv/Scripts/python scripts/run_pipeline.py --train-start 2010 --train-end 2024 --val-end 2025 --test-end 2026
```

To regenerate the artifacts committed in `api/models/`, run the retrain
script. It picks the season window itself, 2010 through the current season
with no held-out val/test split, and sanity checks the result before
writing anything:

```bash
.venv/Scripts/python scripts/retrain.py
```

The same thing through `run_pipeline.py` takes the season after the current
one as every end flag, because `--train-end`, `--val-end`, and `--test-end`
are all exclusive. For the 2026 season that means:

```bash
.venv/Scripts/python scripts/run_pipeline.py --train-start 2010 --train-end 2027 --val-end 2027 --test-end 2027 --model-dir api/models
```

Passing no season flags at all uses `run_pipeline.py`'s defaults
(`--train-end 2021`), which trains on a much smaller slice of seasons and
would produce a `findings.json` with a truncated league trend, not the full
span the committed artifacts have.

## Backend API

The trained models are also served behind a small FastAPI backend, so a web
app can get predictions without retraining anything. The committed serving
artifacts in `api/models/` were produced by running the full pipeline with
`--model-dir api/models` against the complete dataset.

Run it locally:

```bash
.venv/Scripts/python -m pip install -e ".[api]"
.venv/Scripts/python scripts/run_api.py
```

Endpoints:
- `GET /` - health check
- `GET /coaches` - every coach's decision tendency profile plus their real
  go-for-it success rate and attempt/conversion counts
- `GET /coaches/{name}` - one coach's profile
- `POST /predict` - given a situation and a coach, returns the model's
  predicted decision, that coach's career average, a coach-agnostic league
  baseline, and a `conversion_probability` for that situation from the
  situation-only conversion model
- `GET /findings` - pre-computed situational splits, conversion odds by
  distance, league-wide trend by season, the coach-bucket leaderboard, and
  the win-probability outcome breakdown that power the findings page

Interactive docs are available at `/docs` once the server is running.

## Frontend

A static Astro site in `frontend/` consumes the backend API: a home page, a
situation predictor, a coach tendency browser, a findings page of
league-wide patterns pulled from the data, and a methodology page. Requires
Node >= 22.12.

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

`frontend/.env` needs `PUBLIC_API_URL` pointing at a running backend (see
`frontend/.env.example`).

## Deployment

Backend deploys to [Render](https://render.com) as a free-tier Python web
service, using the `render.yaml` blueprint at the repo root. Frontend
deploys to [Netlify](https://netlify.com), using `frontend/netlify.toml`,
with `frontend` set as the site's base directory.

Model freshness is automatic: `.github/workflows/Retrain.yml` runs every
Tuesday, retrains on all available seasons, and only commits the refreshed
`api/models/` if a sanity check against a fixed historical holdout still
clears a reasonable accuracy floor. A passing run's commit lands on `master`
and both Render and Netlify redeploy on push, so coach tendencies stay
current through the season with no manual step.

GitHub disables a public repository's scheduled workflows after 60 days
without repository activity, which an offseason of unchanged models would
otherwise trigger. The workflow guards against that by refreshing
`.github/last-retrain.txt` on any run that has nothing else to commit and
finds the newest commit more than 45 days old. It checks out using a
`KEEPALIVE_PAT` repository secret so those pushes register as account
activity, which a push authenticated with the default `GITHUB_TOKEN` may
not. The secret wants a fine-grained token scoped to this repository alone
with read and write access to contents, and the schedule depends on it
being renewed before it expires.
