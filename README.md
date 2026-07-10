# Iriath Grid — Worker Node

Iriath Grid is Iriath Technologies' distributed AI training platform. It trains
neural network models (currently **NUMEN**) across many machines — laptops,
desktops, spare GPUs — instead of a single data center, using pipeline-parallel
sharding across worker nodes coordinated by a master.

This repo is the **worker**: the piece you run to donate compute to a training
run. It benchmarks your hardware, registers with a master node, receives a
shard of the model, and trains on it. If the master restarts or drops your
connection, the worker keeps retrying and re-registers automatically — you
don't have to babysit it.

## Why contribute

Training large models usually requires renting a data center. Iriath Grid is
betting that a large enough pool of ordinary machines — contributed by people
who care about making AI development cheaper and more accessible — can do
real training work instead. Every worker that joins makes the next training
run bigger and faster.

## Requirements

- Python 3.10+
- CPU is enough for small model presets; an NVIDIA GPU (CUDA build of
  `torch`) gives a large speedup and is recommended if you have one.
- A stable-ish network connection — the worker tolerates drops, but obviously
  can't train while disconnected.

## Running a worker

```sh
pip install -r requirements.txt --break-system-packages   # or use a venv
python3 worker/main.py --masters <master-host>:<port>
```

The master address for the current active training run is shared with
contributors directly — see [Contributing](CONTRIBUTING.md) for how to get
one.

## How it works (brief)

- `worker/main.py` — entry point: benchmarks hardware, opens an encrypted
  session (Ed25519 + X25519) with a master, and runs the training loop.
- `worker/benchmark/` — hardware scanning, used to decide what shard/preset
  size your machine can handle.
- `worker/training/` — model, trainer, and pipeline-parallel trainer.
- `worker/attestation/` — worker identity/attestation tokens.
- `common/` — crypto, networking, sharding, tokenizer, and dataset code
  shared with the master.

## Status

Active development. Expect rough edges — this is a real research training
system, not a polished product yet. Bug reports and questions are welcome.

## License

TBD.
