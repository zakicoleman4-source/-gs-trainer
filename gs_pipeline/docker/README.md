# gs-trainer — running the container

This is everything needed to run the Metashape → Gaussian Splat trainer on a
GPU machine. No command line beyond a single `docker run`.

## 1. Prerequisites (one-time host setup)

The machine needs an **NVIDIA GPU** (8 GB VRAM minimum, 24 GB recommended) and:

1. **NVIDIA driver** — `nvidia-smi` must print your GPU. If it doesn't, install
   the driver for your card first.
2. **Docker** — 20.10 or newer.
3. **NVIDIA Container Toolkit** — this is what lets Docker see the GPU. Without
   it, the container starts but training fails. Install + verify:
   ```bash
   # Ubuntu/Debian
   sudo apt-get install -y nvidia-container-toolkit
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   # Verify Docker can see the GPU:
   docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
   ```
   That last command must print your GPU. If it does, you're ready.

## 2. Run it

```bash
docker run -d --gpus all \
  --name gs-trainer \
  -p 8501:8501 \
  --shm-size 8g \
  -e MAX_UPLOAD_GB=20 \
  -v gs_inbox:/data/inbox \
  -v gs_outbox:/data/outbox \
  -v gs_logs:/data/logs \
  -v gs_work:/data/work \
  swdsfd/gs-trainer:latest
```

Then open **http://localhost:8501** (or `http://<server-ip>:8501` from another
machine). The landing page shows a green **"GPU ready"** line when everything is
wired correctly — if it shows a red "No GPU detected" banner, fix step 1.3 above.

## 3. Use it

1. In Metashape: **Tools → Run Script → `export_for_splat.py`**. This writes a
   `*_splat_bundle.zip` (cameras + dense cloud + undistorted photos).
2. Drag that `.zip` onto the web page.
3. Review the preflight summary, pick **Auto** (default) or **Maximum**, hit
   **Start training**.
4. Watch the live dashboard. When it finishes, download **`scene.ply`** (and
   `scene.splat` for web viewers like SuperSplat / PlayCanvas).

Outputs also land on disk in the `gs_outbox` volume.

## 4. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Red **"No GPU detected"** banner | NVIDIA Container Toolkit not installed, or you forgot `--gpus all`. See step 1.3 and re-run. |
| **"trainer worker isn't responding"** warning | The worker process is down. `docker restart gs-trainer`. If it keeps happening, send the logs (below). |
| Page won't load at `:8501` | Port already in use, or firewall. Change `-p 8502:8501` and use `:8502`, or open the port. |
| Upload rejected as too large | Raise the limit: `-e MAX_UPLOAD_GB=40`. |
| Training fails with "out of memory" | The pipeline auto-retries at lower resolution. If it still fails, the scene is too big for this GPU — use a card with more VRAM or fewer/smaller photos. |
| "Bundle is not usable" at upload | The zip is missing `cameras.xml`, `dense.ply`, `images/`, or some photos don't match the cameras. Re-export from Metashape. |

### Getting logs for support
```bash
docker logs gs-trainer                       # container/supervisor output
docker exec gs-trainer ls -R /data/logs      # per-job logs (runner.err has tracebacks)
```

## 5. Health & lifecycle

- `docker ps` shows **healthy** once the UI is serving (first boot takes a
  couple of minutes to warm up CUDA — that's the `start-period`).
- The container runs both the UI and the trainer; only **one** job trains at a
  time on the GPU. Extra uploads queue automatically.
- Stop / start: `docker stop gs-trainer` / `docker start gs-trainer`. In-flight
  jobs interrupted by a stop are marked failed on restart and can be resubmitted.

## Image tags

- `swdsfd/gs-trainer:latest` — latest released build.
- `swdsfd/gs-trainer:vX.Y.Z` — pin a specific version for reproducibility.
