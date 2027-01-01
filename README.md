# UnimateUI

A super-minimal, resource-efficient web UI for **UniMate** text-to-motion (3D animation) models — built to run the interface *and* the model on a single **Google Colab GPU**.

- One static `index.html` (three.js via CDN) + one stdlib-only `server.py` — no Gradio, no Streamlit, nothing to `pip install`.
- Viewport with **Clay / Hybrid / Rig** views, timeline, and a prompt box with model & rig pickers.
- **Import** `.glb` `.gltf` `.fbx` `.bvh` `.json` (button or drag & drop).
- Ships with a procedural demo motion generator so it works out of the box — swap in your model in one function.

## Quick start

### Local
```bash
git clone https://github.com/Matticip2k8/UnimateUI.git
cd UnimateUI
python3 server.py          # → http://localhost:8000
```

### Google Colab
Open [`UniMate_Colab.ipynb`](UniMate_Colab.ipynb) in Colab (Runtime → **T4 GPU**) and run the cells, or:
```python
!git clone https://github.com/Matticip2k8/UnimateUI.git
%cd UnimateUI
import server
server.colab(port=8000)          # UI inside the notebook; window=True opens a new tab
```

## Plug in your model
Replace `generate_motion` in `server.py` (or assign it at runtime):

```python
import server, torch
net = load_unimate('unimate-2.5-fast').cuda().half().eval()   # your loader

def my_generate(prompt, model, rig, frames=60, fps=20):
    with torch.inference_mode():
        return net.sample(prompt, frames).float().cpu().numpy()   # (T, 22, 3)

server.generate_motion = my_generate
server.colab()
```

**Output contract:** joint positions shaped `[T][22][3]` — metres, Y-up, facing +Z, SMPL / HumanML3D 22-joint order. Lists, numpy arrays and tensors (after `.cpu()`) are accepted.

Model/rig menu entries come from `MODELS` / `RIGS` in `server.py`.

## API
| Method | Path | Body / Response |
|---|---|---|
| `GET` | `/api/health` | `{ok, device, models[], rigs[]}` |
| `POST` | `/api/generate` | `{prompt, model, rig, frames?, fps?}` → `{fps, frames, parents, joints}` |

## Why it's light
- Renders **on demand** only (zero GPU when idle), playback capped at 30 fps, pixel ratio capped at 1.5.
- Built-in character = 4 instanced draw calls; no shadow maps (blob shadow); no `backdrop-filter`.
- Import loaders are lazy-loaded only when used; system fonts, no web-font downloads.

## Controls
`Enter` generate · `Shift+Enter` newline · `Space` play/pause · drag to orbit · `?prompt=wave%20hello` deep link.

## License
[MIT](LICENSE)
