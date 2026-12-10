# TokenLoom

## Local Python 3.11

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m tokenloom demo
PYTHONPATH=src python3 -m tokenloom bench --count 1000
PYTHONPATH=src python3 -m tokenloom fuzz --times 10
```

## Training job workflow

TokenLoom receives tokenizer dumps and packs token IDs with their loss masks and attention resets. The loader issues batches to individual training steps and stores receipts.

```sh
export PYTHONPATH=src
python3 -m tokenloom ingest may examples/normal.tokens --width 6 --chunk 1
python3 -m tokenloom report may
python3 -m tokenloom issue train 7 may 0
python3 -m tokenloom consume train 7
python3 -m tokenloom step train 7
python3 -m tokenloom serve
```

Use `--root DIR` before the subcommand to select a state directory. `GET /routes` lists endpoints. The CLI also exposes a wire index, fragment gaps, per-token trace, loss windows and corpus validation.

## Optional Docker Compose

Start the HTTP service with `docker compose up --build`.
