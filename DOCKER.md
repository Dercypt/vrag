# Running vrag with Docker (Windows)

Everything vrag needs runs in one container: Python, the three Hugging Face models, spaCy and
its own copy of Ollama. Nothing has to be installed on Windows except Docker Desktop.

## What you need

- Windows 10 or 11, **16 GB RAM**, about **20 GB free disk**
- Internet for the **first start only** (about 12 GB of downloads)

## One-time setup

1. **Install Docker Desktop**: <https://www.docker.com/products/docker-desktop/>.
   Keep the default "Use WSL 2" option. Restart when it asks, then open Docker Desktop once
   and wait until it says *Engine running*.

2. **Give Docker enough memory.** By default Docker gets only half your RAM (8 GB), and an
   8B model plus the verifier needs more. Press `Win + R`, type `notepad %UserProfile%\.wslconfig`,
   press Enter, let Notepad create the file, paste this, and save:

   ```ini
   [wsl2]
   memory=12GB
   ```

   Then open PowerShell and run `wsl --shutdown`, and restart Docker Desktop.

3. **Unzip the `vrag` folder** somewhere simple, for example `C:\vrag`.

## Start it

Double-click **`start.bat`** in the folder, or open PowerShell in the folder and run:

```powershell
docker compose up --build
```

The **first start takes a while** (around 20 to 60 minutes, depending on internet speed): it
builds the image, then downloads `llama3.1:8b-instruct-q4_K_M` and `qwen3:8b`. When you see

```
 vrag is ready. Open http://localhost:8000 in your browser.
```

open <http://localhost:8000>. (Ignore the `127.0.0.1:8765` line printed after it: that
is an address inside the container.) Every later start takes under a minute and **works without
internet**: all models are stored on your computer.

To stop: press `Ctrl + C` in the window, or run `docker compose down`.

## Run the full benchmark from the command line

Stop the UI first (`docker compose down`). Two copies running at once would load two 8B models
and run out of memory. Then:

```powershell
docker compose run --rm vrag --corpus data/benchmark_corpus --output-dir outputs/corpus
```

Other commands work the same way, with any `run.sh` option after `vrag`:

```powershell
docker compose run --rm vrag --doctor
docker compose run --rm vrag --pdf pdfs/yourfile.pdf --output-dir outputs/run1
```

Results (`telemetry.csv`, `summary.json`) appear in the **`outputs`** folder next to `start.bat`.

## It is slow

Without a supported GPU, the 8B models run on the CPU, so one summary can take several
minutes. If the laptop has an **NVIDIA** GPU with current drivers, start with this instead:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

## Problems

| Symptom | Fix |
| --- | --- |
| `docker: command not found` / `cannot connect to the Docker daemon` | Open Docker Desktop and wait for *Engine running*. |
| Container stops during a run, or you see `exit code 137` | Not enough memory: do setup step 2, and close other big programs. |
| `port is already allocated` | Something else uses port 8000. Close it, or change `127.0.0.1:8000:8000` to `127.0.0.1:8080:8000` in `docker-compose.yml` and open <http://localhost:8080>. |
| Want to start completely fresh | `docker compose down -v` (deletes the downloaded LLMs, so the next start downloads them again). |
