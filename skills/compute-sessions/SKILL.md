---
name: compute-sessions
description: Run compute-heavy work (model training, GPU experiments, large data jobs) on the SLURM cluster via the `cs` CLI — creates a container session on the cluster, syncs the project into it, and streams commands with real exit codes. Use when a task needs a GPU or more compute than the local machine, or when the user mentions compute sessions, the cluster, or `cs`.
---

# Compute sessions (`cs`)

`cs` runs commands in a **session**: a container job on the cluster, with the project mirrored into its `/workdir`. `cs --help` and `cs <cmd> --help` are authoritative and render the live config (partitions, GPU types) — consult them for flags, valid values, transfer path rules, and exit codes.

## Workflow

From the project root:

```bash
cs create                              # allocate a session, sync the project, print the session id
cs run <id> uv run python train.py     # streams output; exits with the command's exit code
cs deactivate <id>                     # release when done (workdir persists; `cs activate <id>` re-enters)
```

- `cs sync <id>` re-mirrors edited project files before a re-run; .gitignored data (datasets, weights, .env) needs `cs upload`. File commands and logs (`sync`, `upload`, `download`, `ls`, `cp`, `logs`) work in every session state — also pending and inactive.
- Resources are set per activation — pass them to `cs create` / `cs activate`; to change them, `cs deactivate <id>` then `cs activate <id> --gpus 2 ...` (without resource flags, `cs activate` reuses the previous ones). The partition suffix is a hard wall-clock limit that kills the whole session mid-run — size it to the job (the default partition is short; `cs list` shows TIME-LEFT). A session gets the cluster's default of 1-2 CPU cores unless you pass `--cpus N`.
- `--gpu-type`: omit it unless the job does not fit otherwise (memory) — high-end GPUs are scarce, and pinned requests often wait many times longer than open ones.
- Allocation takes seconds to hours: background the blocking `cs create`/`cs activate`, or use `--no-wait` and block later with `cs show -w`.
- Keep the default idle timeout. A longer one does not protect against laptop sleep — it only holds the GPU idle longer when a local watcher dies. Queue the job on the cluster instead (below).

## Running and monitoring

- Default: run the **streaming** `cs run` as a background task (your harness's background-Bash facility) — completion is pushed to you with the real exit code. For jobs that might outlive the local cs process (laptop sleep, harness restarts): `cs run -d`, then `cs logs -f <id> <cmd_id>` as the background task. After a lost stream, `cs commands <id>` lists ids with their command text, `cs logs -f` re-attaches, `cs kill <id> <cmd_id>` stops one.
- Unattended jobs: `cs create --no-wait`, then `cs run -d --deactivate-after <id> bash job.sh` — on a pending session the command is queued and starts on its own once the session is active, and the session ends when it is done. No local launcher or watcher has to stay alive. To be told when it ends, run `cs logs -f <id> <cmd_id>` as a background task — it waits for a queued command too and exits with its code; no polling loop.
- Chains: `cs run -d --after <cmd_id> <id> bash eval.sh` starts once that command has exited 0 (the wait happens in the session, so no local watcher is needed; it is queued too on a pending session). If the earlier command fails or is killed, this one does not run and exits 125.
- **Never pipe `cs run`'s own output** through `| tail` / `| grep`: the pipe replaces the command's exit code (a killed job then reads as success) and an early-closing filter kills the stream. Cap output with `cs run --tail N` instead.
- Each `cs run` is a recorded command and resets the idle timer — monitor via logs (reading them never resets it), not by re-running probes in a loop.
- The command's stderr goes to stderr (`cs run` and `cs logs`).
- Progress bars (tqdm `\r` updates) reach a pipe or file as a snapshot line at most every 30 s; the full log stays in `cs logs`.
- For anything multi-line or with tricky quoting: write a script, `cs sync <id>`, `cs run <id> bash script.sh`. Local stdin is not forwarded — upload input files instead.
- A pipe inside the remote command reports its last stage's exit code: `set -o pipefail` when an earlier stage must fail the run.
- Stop only your own local followers (by PID or exact ids) — other agents may run `cs logs -f` on the same machine.

## Container environment

- Sessions are independent: each has its own home, venv and processes. Move files between sessions with `cs cp`.
- No system python — use `uv run` / `uv sync`. The project venv lives at `/cs-venv/venv` (uv targets it automatically; no `uv venv` needed) and persists across deactivate/activate.
- Torch: the driver runs wheels up to CUDA `$CS_CUDA_VERSION` (env var set in every GPU session) — pin torch's index to match (e.g. `[tool.uv.sources]` → https://download.pytorch.org/whl/cu128); the default wheels target newer CUDA and won't run. Guard the pin with a `sys_platform == 'linux'` marker so local (mac) `uv run` keeps working.
- HF downloads go to the shared cache at `~/.cache/huggingface` — leave HF_HOME and cache_dir alone unless the project needs its own cache.
- Don't put secrets (API tokens) in `cs run` command strings — they are visible to every process in the session (`ps`). `cs upload` an env file and source it instead.

## Semantics worth knowing

- Deactivate sessions when finished — idle sessions hold hardware; there is an idle auto-shutdown, but don't rely on it.
- `cs` needs ssh and write access to `~/.ssh`: run it outside any command sandbox.
- Exit 2 means the request was invalid as given (fix the call: arguments, ids, paths, session state); 125 means cs itself failed. `cs show` names why an inactive session stopped.
