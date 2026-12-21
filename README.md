# Video to Physics

Film a move on your phone. A simulated body re-performs it in MuJoCo with real physics:
it has to balance on its own two feet with human-scale joint strength, and nothing holds it up.

Everything runs on your own computer's CPU (an Apple M-series Mac is plenty). No GPU, no cloud, no purchase.

**Live demo:** https://sujalpradhan.github.io/video-to-physics/ (90-second narrated explainer plus side-by-side clips)

## Use the upload page

1. **Open Terminal** and go to this folder, for example:
   `cd video-to-physics` (after `git clone https://github.com/SujalPradhan/video-to-physics`)
2. **Start it:** `bash start.sh`
   The first run sets itself up (a few minutes). Later runs open in seconds.
   Your browser opens **http://127.0.0.1:7860** by itself.
3. **Drop in a video** in the left box (or click the built-in test clip below it).
4. **Click "Copy this move".** A 10 second clip takes roughly 1 to 2 minutes; the bar shows each step.
5. **Watch the result** on the right: your video beside the physics copy. Underneath you get the numbers
   and three downloads: the side-by-side video, the physically valid motion as a CSV, and a summary.
6. **Stop it** with Ctrl+C in the Terminal window. Every result stays in the `runs/` folder.

If `start.sh` says your Python is too old or too new: `brew install python@3.12`, delete the `.venv`
folder if there is one, then run `PYTHON=python3.12 bash start.sh`.

### Filming tips

- Whole body in frame (head to feet) the whole time, one person in the shot
- Phone propped up, not hand-held, about 3 m away at waist height
- Face the phone; plain background and good light help
- 3 to 15 seconds. Squats, jumping jacks, lunges, kicks, punches, dance steps and waves all work

### Options on the page

- **Keep the body in place:** ignore walking across the frame (good for moves done on the spot)
- **Rotate the video:** only if a phone clip comes out sideways
- **Physics effort:** Fast, Balanced (default) or Best. Best balances better on hard moves and takes about 2x longer

## Command line (same pipeline, no page)

```bash
.venv/bin/python run.py my_move.mp4            # results in runs/my_move/
.venv/bin/python run.py my_move.mp4 --in-place --quality best
```

Or run the steps one by one:

```bash
.venv/bin/python pose_from_video.py clip.mp4 out/pose.npz          # 1. body points per frame (MediaPipe)
.venv/bin/python retarget.py out/pose.npz out/reference.npz         # 2. joint angles for the sim body
.venv/bin/python track.py out/reference.npz out/physics.npz         # 3. physics re-performance (MPC)
.venv/bin/python render.py clip.mp4 out/pose.npz out/physics.npz out/side_by_side.mp4   # 4. video
```

## Files

| File | What it does |
|---|---|
| `portal.py` | The upload page (Gradio, runs locally) |
| `run.py` | Runs all four steps on one video |
| `pose_from_video.py` | Step 1: MediaPipe Pose Landmarker, 33 body points per frame |
| `retarget.py` | Step 2: landmarks to joint angles (bone directions, depth from 2D + bone lengths, left/right fix, flat feet, balance hint) |
| `track.py` | Step 3: physics tracking with a sampling-based MPC on MuJoCo |
| `render.py` | Step 4: side-by-side video |
| `humanoid.xml` | The simulated body: 72 kg, 23 torque-limited joints, free-floating pelvis |
| `make_test_clip.py` | Makes the self-made test clip in `samples/` |
| `WRITEUP.md` | How it works, what was hard, where it could go next |
| `docs/` | The demo page served by GitHub Pages |
| `explainer/make_explainer.py` | Builds the narrated explainer (Kokoro-82M voice via kokoro-onnx) |

`physics_motion.csv` columns: time, pelvis position (m) and rotation (quaternion), then each joint angle in degrees, 30 rows a second.

## Credits and licences

- Pose model: Google MediaPipe Pose Landmarker (heavy), Apache 2.0, downloaded from Google's model storage.
- Physics: MuJoCo (Apache 2.0). Upload page: Gradio (Apache 2.0).
- The test clip in `samples/` is self-made (rendered by `make_test_clip.py`), free to use.
- Demo clips on the page: living-room dance by Artem Podrez on Pexels (Pexels licence); jumping jacks footage shared by Coach Bobby Bluford under CC BY.
- Voiceover: Kokoro-82M (Apache 2.0).
