# Frozen RL allocation predictor

This package serves the verified PPO release `ppo-20261022T034824Z-5ab6610b` as a standalone,
offline inference API.

The API requires the included trained release at startup. It does not fall back
to a bootstrap model, watch for new releases, or run a release publisher. Its
only route is `POST /predict`, which uses the same 252-row request and eight-
weight response contract as the main package API. Successful responses include
`X-RL-Model-Version`.

## Run

Use Python 3.11 or newer. From this package directory, install the included
runtime dependencies and run the loopback-only service:

```sh
python -m pip install -r requirements.txt
QUANT_RL_ROOT="$PWD/rl_releases" python -m uvicorn starter.rl_server:app --host 127.0.0.1 --port 8745
```

The included `data/market_data.csv` file is the public dataset window used to
warm and verify inference at startup.
