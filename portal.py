"""Upload page: drop in a phone video, get the physics copy back.

Start it with ./start.sh (or: python portal.py), then open http://127.0.0.1:7860
Everything runs on this computer; videos are not uploaded anywhere.
"""
import os
import re
import shutil
import time

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # keep everything on this computer

import gradio as gr  # noqa: E402

import run as pipeline  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
SAMPLE = os.path.join(HERE, "samples", "test_routine.mp4")

TIPS = """
**For a good result**
- Whole body in frame, head to feet, the whole time
- Phone on a shelf or tripod, not hand-held; about 3 m away, at waist height
- Face the phone (side-on works but is less accurate); plain background, good light
- 3 to 15 seconds; one person in the shot
- Moves that work well: squats, jumping jacks, lunges, kicks, punches, dance steps, waves
"""

HOW = """
**What you're seeing.** Left: your video with the body points MediaPipe found.
Right: a 72 kg simulated body in MuJoCo copying the move. Its pelvis is not held up by
anything; it has to balance on its own feet with human-scale joint strength. The faint
green figure is the target pose read from the video; where the two differ, physics
overruled the video (feet stay planted, the body keeps its balance).
"""


def slug(name):
    base = re.sub(r"[^A-Za-z0-9_-]+", "-", os.path.splitext(os.path.basename(name))[0]).strip("-") or "clip"
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{base[:40]}"


def copy_move(video, in_place, rotate, quality, max_seconds, progress=gr.Progress()):
    if not video:
        raise gr.Error("Add a video first.")
    outdir = os.path.join(RUNS, slug(video))
    os.makedirs(outdir, exist_ok=True)
    src = os.path.join(outdir, "input" + (os.path.splitext(video)[1] or ".mp4"))
    shutil.copy(video, src)
    rot = {"None": None, "90° clockwise": "90", "180°": "180", "90° counter-clockwise": "270"}[rotate]
    try:
        out_video, s = pipeline.run(src, outdir, in_place=in_place, rotate=rot, max_seconds=max_seconds,
                                    quality=quality.lower(), progress=lambda f, msg: progress(f, desc=msg))
    except RuntimeError as e:
        raise gr.Error(str(e))
    verdict = "It kept its balance the whole way." if not s["fell"] else \
        "It lost its balance at some point: try a slower move, or the 'Best' setting."
    report = (
        f"### Result\n{verdict}\n\n"
        f"- **Clip:** {s['seconds']} s, person found in {s['person_found_pct']}% of frames\n"
        f"- **Pose match:** body shape within {s['pose_error_cm']} cm of the target on average, "
        f"hip height within {s['height_error_cm']} cm\n"
        f"- **Time taken:** {s['total_s']:.0f} s (physics {s['physics_s']:.0f} s)\n"
        f"- **Saved in:** `{os.path.relpath(outdir, HERE)}`"
    )
    files = [os.path.join(outdir, f) for f in ("side_by_side.mp4", "physics_motion.csv", "summary.json")]
    return out_video, report, files


def past_runs():
    if not os.path.isdir(RUNS):
        return []
    vids = []
    for d in sorted(os.listdir(RUNS), reverse=True)[:12]:
        p = os.path.join(RUNS, d, "side_by_side.mp4")
        if os.path.exists(p):
            vids.append((p, d))
    return vids


with gr.Blocks(title="Video to Physics") as app:
    gr.Markdown("# Video to Physics\nFilm a move on your phone. A simulated body re-performs it with real physics.")
    with gr.Row():
        with gr.Column(scale=1):
            video = gr.Video(label="1. Your phone video", sources=["upload"])
            with gr.Accordion("2. Options (defaults are fine)", open=False):
                in_place = gr.Checkbox(label="Keep the body in place (ignore walking across the frame)", value=False)
                rotate = gr.Dropdown(["None", "90° clockwise", "180°", "90° counter-clockwise"], value="None",
                                     label="Rotate the video (only if it comes out sideways)")
                quality = gr.Radio(["Fast", "Balanced", "Best"], value="Balanced",
                                   label="Physics effort (Best balances better on hard moves, takes about 2x longer)")
                max_seconds = gr.Slider(3, 30, value=20, step=1, label="Use at most this many seconds of the clip")
            go = gr.Button("3. Copy this move", variant="primary")
            gr.Examples([[SAMPLE]], inputs=[video], label="Or try the built-in test clip")
            gr.Markdown(TIPS)
        with gr.Column(scale=2):
            out_video = gr.Video(label="Video vs physics copy", autoplay=True)
            report = gr.Markdown()
            files = gr.Files(label="Downloads: video, motion data (CSV), summary")
            gr.Markdown(HOW)
    with gr.Accordion("Past runs", open=False):
        gallery = gr.Gallery(value=past_runs, label="Earlier results", columns=3, height="auto")
    go.click(copy_move, [video, in_place, rotate, quality, max_seconds], [out_video, report, files]).then(
        past_runs, None, gallery)

if __name__ == "__main__":
    os.makedirs(RUNS, exist_ok=True)
    app.queue(default_concurrency_limit=1).launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7860)),
                                                  inbrowser=True)
