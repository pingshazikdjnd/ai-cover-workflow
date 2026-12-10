# AGENTS.md — AI Cover Workflow Engineering Guide

## 1. Architecture & Workflow Overview
Windows-first local FastAPI web console (`127.0.0.1:8765`) with a zero-build vanilla frontend (`frontend/`), orchestrating two external CLIs:

- **Google Drive I/O (0 GPU)** via bundled `bin/rclone.exe` + project-local `rclone.conf` (`backend/drive_manager.py`): upload tracks/models, list batches, gender grouping (`moveto`), Range audio preview cache, remote persistence verification, and output downloads.
- **GPU Compute** via `uv tool`-installed `google-colab-cli` (`backend/colab_manager.py`): OAuth login, GPU runtime lifecycle, Drive mounting, and remote execution of `colab_scripts/*.py`.

End-to-end pipeline:
`Upload raw audio (rclone)` → `3-stage UVR separation (Colab GPU)` → `Dry vocal preview & male/female grouping (rclone)` → `HF/local RVC model import & Applio batch cover (Colab GPU)` → `Verify Drive flush (rclone MD5) & auto-stop GPU` → `Download outputs (rclone)`.

### Module Map
- `backend/server.py` — FastAPI routes, global `_job_lock`, pure-ASGI `LocalOriginGuardMiddleware`, idle GPU reaper (`_idle_reaper_loop`), emergency shutdown hook (`_emergency_shutdown_sync`).
- `backend/config.py` — `AppConfig` / `DriveFolderConfig` schemas and atomic `config.json` persistence.
- `backend/colab_manager.py` — `colab` CLI wrapper, stream parser, interactive OAuth/Drive-mount capture, GPU/session/orphan state tracking.
- `backend/drive_manager.py` — `rclone` CLI wrapper, token refresh lock, bounded-concurrency `lsjson`, safe `moveto` ordering/rollback, MD5 flush verification, preview cache.
- `backend/gpu_reaper.py` — Console-detached fallback GPU stopper (`.gpu_state.json`, `.gpu_reaper.log`).
- `backend/jobs.py` — Single-active-job `LogHub` and SSE event broadcasting.
- `backend/proc_utils.py` — Cross-platform process-tree termination (Windows `taskkill /F /T`) and bounded waits.
- `backend/hf_manager.py` — HuggingFace repository URL parsing and weight/index inspection.
- `colab_scripts/` — Remote Linux scripts (`drive_ops.py`, `hf_download.py`, `run_uvr_pipeline.py`, `run_applio_batch.py`) invoked via `colab exec`.
- `frontend/` — Vanilla JS/HTML/CSS SPA (`app.js`, `index.html`, `styles.css`), no bundler/transpiler.
- `start.ps1` / `start.bat` — Windows bootstrapper (`.venv`, dependencies, `rclone` & `google-colab-cli` install, exit `finally` GPU reaper).

---

## 2. Run & Test Commands
- **Start locally**: `.\start.ps1`
- **Run full test suite** (`pytest` and `httpx` are not installed into `.venv`; do not run bare `.venv\Scripts\python.exe -m pytest`):
  ```powershell
  uv run --no-project --offline --python .venv\Scripts\python.exe --with pytest --with httpx python -m pytest -q
  ```
  (Drop `--offline` on first run if local wheel cache is empty.)

### Testing Rules
- Non-`GET`/`HEAD`/`OPTIONS` HTTP requests must include header `{"X-Requested-With": "ai-cover-console"}` and target `127.0.0.1` or `localhost`.
- Always isolate state with `monkeypatch` + `tmp_path` (`CONFIG_PATH`, `GPU_STATE_PATH`, `GPU_REAPER_LOG_PATH`, `DOWNLOADS_DIR`, `UPLOAD_TMP_DIR`, `RCLONE_CONF`, and server global `hub`/`colab`/`gdrive`). Never hit real Google/Colab/HF endpoints or mutate repo-root runtime files.

---

## 3. External CLI Contracts & Non-Obvious Pitfalls

### 3.1 `google-colab-cli` (`colab.exe`)
- **Version pin**: Keep `google-colab-cli` pinned to a verified compatible range in both `start.ps1` and `backend/colab_manager.py` (do not install unpinned).
- **Windows UTF-8**: Always inject `PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8`, `PYTHONUNBUFFERED=1` in child env (upstream reads `.py` files without explicit encoding).
- **`whoami` side effects & two-phase status probing**: `whoami` is a hidden debug command that prompts stdin when logged out and unconditionally refreshes tokens when logged in. Never run `whoami` and `sessions` concurrently; serialize probes with `_status_probe_lock`, call `sessions` only after `whoami` confirms login, skip `sessions` while `mount_drive` or `exec_json_script` is active, and never overwrite `logged_in=True` to `False` on a `sessions` failure/timeout.
- **Explicit re-login**: Because `whoami` silently reuses existing OS Keyring credentials, account switching must clear credentials first (`POST /api/auth/login?force_relogin=true` or explicit `logout`).
- **Auto-update noise & timeouts**: Non-whitelisted `colab` subcommands may perform synchronous update checks and print banners to stdout. Remote structured results must remain wrapped in `___JSON_START___` / `___JSON_END___`.
- **`drivemount` exit code trap**: `colab drivemount` returns `exit=0` even on failure; verify output contains `mounted at /content/drive`.
- **`exec` hang guard**: Preserve `first_line_timeout` and `FATAL_HUNG_LINE_TOKENS` process-tree kill; never replace streaming with unbounded `communicate()`.
- **Unmanaged `[?]` orphan runtimes**: `colab stop --all` only iterates local `sessions.json` and misses server-side `[?] <endpoint>` sessions. Keep parsing `[?] <endpoint>` into `orphan_endpoints`, prevent `acknowledge_orphan()` / frontend activity keepalive from silently dismissing unmanaged orphans, and explicitly run `colab stop -s <endpoint>` during full stop.

### 3.2 `rclone` (`bin/rclone.exe`)
- **Config isolation & `authorize` arg contract**: Always target project-local `rclone.conf`. For `start_auth`, keep positional args `["rclone", "authorize", "--", "drive", ...]` intact (tested by regression suite) and pass `RCLONE_CONFIG=<RCLONE_CONF>` via subprocess env; diagnose `127.0.0.1:53682` bind conflicts clearly.
- **10-second token refresh threshold**: `rclone` uses Go `golang.org/x/oauth2` (`defaultExpiryDelta = 10s`) and ignores refresh attempts when `remaining > 10s`. Keep `_token_needs_refresh` `leeway_sec < 10.0` (e.g., `9.0`), verify token/expiry actually advanced after refresh, and back off if unchanged.
- **`rclone.conf` write serialization**: Coordinate token refreshes (`_ensure_fresh_token`, `get_status` when near expiry) and `_write_remote_token` through `_token_refresh_lock`, clean up in-flight read-only `rclone` probes before committing a new auth token, and keep short retries around Windows `os.replace`.
- **Custom OAuth credentials (2026 shared `client_id` retirement)**:
  - Keep `AppConfig` tolerant of partial values and keep `_write_remote_token` stripping both `client_id`/`client_secret` if either is blank (tested contract), while enforcing paired completeness (`400`) and returning `reauth_required` at `PUT /api/config`.
  - Preserve user-configured `scope` and `team_drive` in `rclone.conf` when updating tokens.
- **Google Drive & Windows filesystem quirks**:
  - `lsjson` on missing dirs exits `3` (`directory not found`) → treat as empty list; cap concurrent `lsjson` fan-out (`Semaphore(3)` in `get_batch_detail`).
  - Drive allows duplicate filenames in one folder: `wait_for_remote_files` must match against all duplicate entries (list per path), and `apply_gender_grouping` must keep pre-move occupancy checks, cycle temp-swap, rollback-on-failure, and duplicate warnings.
  - Windows `rclone copy` rewrites illegal characters (`:`, `?`, `*`, etc.) via `--local-encoding`; never assume remote names map 1:1 to `(dest_dir / name).is_file()`.

---

## 4. Core Engineering Invariants
1. **Security & CSRF**: Keep `LocalOriginGuardMiddleware` as pure ASGI (never `BaseHTTPMiddleware`, which breaks `request.is_disconnected()`). Never leak OAuth tokens or `rclone_client_secret` into logs or `/api/config` responses. Validate all local/remote paths (`validate_local_target_dir`, `_validate_preview_target`, `DriveFolderConfig`).
2. **GPU Billing Safety**:
   - `PUT /api/config` changing `session_name` while a GPU is active must return `200`, clear `drive_mounted`, and keep `active_session_name` + `.gpu_state.json` bound to the running session; `ensure_ready` / `mount_drive` / `exec_json_script` must operate on the active running session rather than overwriting the ledger with an unstarted name.
   - Always verify remote Drive persistence (`wait_for_remote_files`) before auto-stopping GPU after UVR/Applio jobs.
   - Register every spawned subprocess in `_live_procs` and terminate via `backend/proc_utils.py`.
3. **Proxy Contract**: Only direct (`""`) and `http://`/`https://` proxies are supported across backend, `urllib`, `rclone`, `colab`, and `start.ps1`; explicitly strip `ALL_PROXY`/`all_proxy` when direct or HTTP proxy is configured.
4. **Remote Script Protocol (`colab_scripts/`)**: Inputs arrive as base64 JSON in `JOB_CONFIG_B64`; progress uses `HF_PROGRESS|<pct>|<detail>` or tqdm lines; final result is printed between `___JSON_START___` and `___JSON_END___`.
5. **Repo Hygiene**: Preserve existing file line endings (avoid unintended CRLF↔LF full-file rewrites). Any behavior change to CLI handling, locking, config validation, or GPU lifecycle must include automated regression tests and pass the full `pytest` suite.