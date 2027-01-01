# UniMate Studio

An ultra-minimal, GPU-efficient web UI for running the **UniMate** 3D animation model (*One Unified Model to Animate Diverse Skeletons*, SIGGRAPH Asia 2026), built specifically for Google Colab (exposed via Gradio share link, ngrok, Cloudflare Tunnel, or localtunnel).

## Highlights

- **Spatial, zero-clutter viewport:** Full-bleed Three.js canvas with radial midnight-slate/light-slate studio floor, polar grid toggle (`G`), `Clay | Hybrid | Rig` display switcher (`1` / `2` / `3`), ice-cyan instanced skeleton overlay, and compact floating playback controls (`Space` play/pause, timeline scrubber, FPS readout, loop toggle).
- **Zero mesh re-upload:** `.glb`, `.gltf`, and `.fbx` models are parsed, normalized, and validated **client-side** in Three.js. Only compact `{ model_id, rig_config, prompt, skeleton_metadata }` JSON is sent to the Python/Colab backend.
- **Rig validation & fallback:** Inspects active bones, root joint, and naming convention (`Mixamo`, `VRM`, `Rigify`, `Unreal`, `Quadruped`, `Avian`, `Generic`). Unrigged meshes block generation with a clear alert and one-click **Load Demo Humanoid** fallback.
- **Colab VRAM hygiene:** Lazy checkpoint loading, single-model GPU residency, `fp16`/`bf16` autocast, intermediate tensor cleanup, `POST /api/gpu/purge` (**Clear VRAM** button in the GPU popover), single-job GPU locking, and structured `CUDA_OOM` / missing dependency errors with recovery hints.
- **Instant Mock Mode:** Run and test the complete UI, import/rig checks, retargeting, and baked `.glb` export on CPU with zero model downloads (`UNIMATE_MODE=mock`).
- **Baked `.glb` export:** Resets the rig to its clean bind/rest pose, embeds the active `AnimationClip`, and downloads a ready-to-use `.glb` directly from the browser.

## Repository Layout

```text
unimate-ui/
├── backend/
│   ├── main.py                 # FastAPI app, API routes, optional static SPA serving
│   ├── config.py               # Env-driven Settings loader
│   ├── schemas.py              # Pydantic request/response contracts
│   ├── gpu_monitor.py          # Lazy CUDA/MPS/CPU status & VRAM purge
│   ├── rig/
│   │   ├── presets.py          # Official Linzhan/UniMate checkpoints & rig presets
│   │   └── adapter.py          # Skeleton validation, role mapping, cond.npy builder
│   ├── inference/
│   │   ├── base.py             # CancellationToken & typed UniMate errors
│   │   ├── mock_engine.py      # Zero-GPU procedural kinematics engine
│   │   ├── unimate_engine.py   # Real UniMate wrapper (autocast, VRAM hygiene, cancel)
│   │   └── manager.py          # Async single-GPU job queue
│   ├── tests/test_api.py       # Backend test suite
│   ├── requirements.txt        # Minimal core deps (boots without CUDA)
│   └── requirements-colab.txt  # Optional Colab/tunnel/HF extras
├── frontend/
│   ├── src/
│   │   ├── components/         # Viewport3D, TopBar, PlaybackBar, PromptDock, etc.
│   │   ├── lib/                # Studio stage, overlay, loaders, retargeter, GLB exporter
│   │   ├── types/              # Shared TypeScript API contracts
│   │   ├── App.tsx
│   │   └── index.css           # Dark/light slate industrial design tokens
│   ├── index.html
│   ├── package.json
│   ├── tsconfig.json
│   └── vite.config.ts
├── colab/
│   ├── UniMate_Colab.ipynb     # One-click Colab notebook with #@param controls
│   └── launch_colab.py         # Server + tunnel launcher (gradio/ngrok/cloudflared/localtunnel)
├── scripts/dev.sh              # Local dev helper (backend + Vite dev server)
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```

## Quickstart (Local Mock Mode)

No GPU, PyTorch, or model weights are required to test the full studio workflow.

```bash
# 1. Install backend core dependencies
python3 -m pip install -r backend/requirements.txt

# 2. Install & build frontend
npm install --prefix frontend
npm run build --prefix frontend

# 3. Launch single-port app in mock mode
UNIMATE_MODE=mock uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

For hot-reloading during development, run `./scripts/dev.sh` instead.

## Running in Google Colab

1. Upload this repository folder (or host it on GitHub and set `REPO_URL`) and open [`colab/UniMate_Colab.ipynb`](colab/UniMate_Colab.ipynb) in Google Colab.
2. Select a GPU runtime (`T4`, `L4`, or `A100`).
3. Run Cells 1–3 to verify the GPU, install `backend/requirements-colab.txt`, and build `frontend/dist`.
4. *(Optional)* Toggle `ENABLE_REAL_UNIMATE = True` in Cell 4 to clone `Friedrich-M/UniMate` and download a checkpoint from `Linzhan/UniMate`.
5. Run Cell 5 and pick a tunnel provider (`gradio`, `cloudflared`, `ngrok`, or `localtunnel`). Open the printed HTTPS URL.

> **Using ngrok securely:** Store your token in **Colab Secrets** as `NGROK_AUTHTOKEN`. Never hardcode tokens inside notebooks or `.env` files committed to GitHub.

### CLI Launcher

```bash
python colab/launch_colab.py \
  --port 8000 \
  --mode auto \
  --precision auto \
  --tunnel gradio \
  --weights-dir ./weights \
  --repo-dir ./UniMate
```

## Wiring Real UniMate Weights

Copy `.env.example` to `.env` and configure:

```env
UNIMATE_MODE=real
UNIMATE_PRECISION=auto
UNIMATE_WEIGHTS_DIR=./weights
UNIMATE_REPO_DIR=./UniMate
UNIMATE_AUTO_DOWNLOAD=false
```

Supported `Linzhan/UniMate` checkpoints included in the UI selector:

| Model ID | Params | Est. VRAM | Best For |
| --- | --- | --- | --- |
| `unimate_uniml3d_f60_v3` | 74M | ~3.8 GB | Arbitrary skeletons (recommended) |
| `unimate_uniml3d_f60_v3_cross_attn` | 66M | ~3.4 GB | Cross-attention text conditioning |
| `unimate_mixamo_f60_v2` | 48M | ~2.6 GB | 22-joint Mixamo humanoids |
| `unimate_truebones_f60_v2` | 48M | ~2.6 GB | Quadrupeds, winged & creature rigs |

Note: Real inference constructs `cond.npy` in a temporary directory directly from the client's `skeleton_metadata` and calls `unimate.inference.sample` (direct Python hook if exposed, or cancellable subprocess). UniMate's internal quaternions (w-first `[w, x, y, z]`) are normalized and converted to Three.js `[x, y, z, w]` tracks before returning to the browser.

## API Contract

| Endpoint | Method | Description |
| --- | --- | --- |
| `/api/health` | `GET` | Service status, active mode (`mock`/`real`), readiness |
| `/api/gpu` | `GET` | Device name, VRAM allocated/reserved/total, precision |
| `/api/gpu/purge` | `POST` | Unload cached weights & run CUDA cache cleanup |
| `/api/models` | `GET` | Available UniMate checkpoints |
| `/api/rigs` | `GET` | Target rig/skeleton mapping presets |
| `/api/jobs/generate` | `POST` | Queue `{ model_id, rig_config, prompt, skeleton_metadata }` -> `202` job |
| `/api/jobs/{job_id}` | `GET` | Poll job progress, stage, result (`MotionPayload`), or structured error |
| `/api/jobs/{job_id}/cancel` | `POST` | Cooperatively cancel running generation |
| `/api/generate` | `POST` | Synchronous generation endpoint (local/API use) |

## Baked Export Notes

- **`.glb` (Binary glTF 2.0):** Exported natively in the browser via Three.js `GLTFExporter` with the active `AnimationClip` baked onto the rig. Legacy FBX materials (`Phong`/`Lambert`) are temporarily mapped to glTF-compatible PBR `MeshStandardMaterial` during export without altering viewport state.
- **`.fbx`:** For workflows specifically requiring binary `.fbx`, convert the exported `.glb` in Blender (`File → Import → glTF 2.0` → `Export → FBX`) or via Assimp/FBX SDK, since browsers do not ship a native FBX binary serializer.

## License & Credits

- **UniMate Studio UI & Backend:** [MIT License](LICENSE).
- **UniMate Foundation Model:** *UniMate: One Unified Model to Animate Diverse Skeletons* (SIGGRAPH Asia 2026) — [arXiv:2609.05415](https://arxiv.org/abs/2609.05415), [Friedrich-M/UniMate](https://github.com/Friedrich-M/UniMate), [Linzhan/UniMate](https://huggingface.co/Linzhan/UniMate). Model weights remain governed by their upstream license terms.
