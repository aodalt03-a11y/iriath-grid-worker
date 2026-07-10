# Contributing to Iriath Grid

## Run a worker (no code changes needed)

1. Install Python 3.10+ and the dependencies:
   ```sh
   pip install -r requirements.txt --break-system-packages   # or use a venv
   ```
2. Ask in [community/channel TBD] for the current master's address, then:
   ```sh
   python3 worker/main.py --masters <master-host>:<port>
   ```
3. Leave it running. The worker benchmarks your hardware once at startup, gets assigned a shard,
   and trains it. If your connection drops or the master restarts, it keeps retrying and
   re-registers automatically — nothing to babysit.

An NVIDIA GPU (with a CUDA build of `torch`) speeds this up a lot; CPU-only works for smaller
model presets.

## Contribute code

- `worker/` — worker entry point, hardware benchmarking, training/pipeline logic, attestation.
- `common/` — crypto, networking, sharding, tokenizer, dataset code shared with the master.

Open an issue or start a discussion before a large change — the scheduler and wire protocol are
under active development and change shape often. Small fixes and test additions are always
welcome without asking first.

## Questions / getting stuck

This is early — expect rough edges. If the worker won't connect or crashes, include the log
output and your `python3 --version` / OS when asking for help.
