"""Narrated explainer video for the video-to-physics demo (Kokoro-82M voice).

Usage: python make_explainer.py OUT.mp4
"""
import subprocess
import sys

import cv2
import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1280, 720, 30
VIDS = "/home/user/page/videos/"
FONT = "/usr/share/fonts/opentype/inter/"
BG = (11, 23, 38)
SKY = (79, 179, 232)
ORANGE = (255, 122, 26)
WHITE = (240, 245, 250)
SOFT = (160, 178, 200)
VOICE = "af_heart"


def font(size, weight="SemiBold", display=False):
    return ImageFont.truetype(f"{FONT}{'InterDisplay' if display else 'Inter'}-{weight}.otf", size)


F_TITLE = font(60, "Bold", True)
F_H = font(44, "SemiBold", True)
F_BIG = font(84, "Bold", True)
F_B = font(30, "Medium")
F_S = font(24, "Regular")
F_SUB = font(27, "Medium")

# Each scene: (kind, narration sentences, options)
SCENES = [
    ("title", ["Here's a simple question.",
               "Can we copy a person's physical moves, without an expensive motion capture suit?"], {}),
    ("problem", ["Motion capture suits are costly and still imprecise.",
                 "And copying poses straight from a video gives motion that floats, slides, and ignores gravity."], {}),
    ("idea", ["Our approach has three steps.",
              "The computer watches an ordinary video and reads the body's pose.",
              "Then a simulated body, with real weight and human strength limits, performs the move itself."], {}),
    ("clip", ["Here are real jumping jacks.",
              "On the left, the video and the body points we detected.",
              "On the right, a seventy two kilo simulated body copying it.",
              "Nothing holds it up. It balances on its own feet, and keeps its jumps low to stay upright."],
     dict(video="jumping_jacks.mp4", start=0.0, loop=True, title="Jumping jacks: real video in, physics copy out",
          credit="Video: Coach Bobby Bluford, CC BY")),
    ("clip", ["Now a short dance.",
              "The faint green figure is the pose from the video. The solid body is what physics allows."],
     dict(video="pexels_dance.mp4", start=0.0, loop=True, title="Living-room dance",
          credit="Video: Artem Podrez on Pexels")),
    ("grid", ["We also tried tai chi, a studio dance, and a scripted routine. It never fell."], {}),
    ("takeaways", ["Three takeaways.",
                   "First, the body never fell, in any clip we tried.",
                   "Second, it runs on an ordinary computer, with no graphics card, in about two minutes per clip.",
                   "Third, what comes out is motion that obeys physics, ready to drive game characters or a robot."], {}),
    ("next", ["Next, this could drive fighters in a game, run live, or move onto a real robot."], {}),
]


# ---------- audio ----------
def synth(k, text):
    s, sr = k.create(text, voice=VOICE, speed=1.0, lang="en-us")
    return s.astype(np.float32), sr


def build_audio():
    k = Kokoro("/home/user/kokoro/kokoro-v1.0.onnx", "/home/user/kokoro/voices-v1.0.bin")
    parts, timeline, t = [], [], 0.0
    sr = 24000
    for si, (kind, lines, opt) in enumerate(SCENES):
        scene_start = t
        lead = 0.5
        parts.append(np.zeros(int(lead * sr), np.float32))
        t += lead
        subs = []
        for line in lines:
            a, sr = synth(k, line)
            subs.append((t, t + len(a) / sr, line))
            parts.append(a)
            t += len(a) / sr
            parts.append(np.zeros(int(0.28 * sr), np.float32))
            t += 0.28
        tail = 0.9 if kind != "next" else 1.8
        parts.append(np.zeros(int(tail * sr), np.float32))
        t += tail
        timeline.append(dict(kind=kind, start=scene_start, end=t, subs=subs, opt=opt))
    audio = np.concatenate(parts)
    return audio, sr, timeline


# ---------- drawing helpers ----------
def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def text(d, xy, s, f, fill=WHITE, anchor="la", alpha=1.0):
    if alpha <= 0:
        return
    c = tuple(int(BG[i] + (fill[i] - BG[i]) * alpha) for i in range(3))
    d.text(xy, s, font=f, fill=c, anchor=anchor)


def wrap(s, f, width):
    words, lines, cur = s.split(), [], ""
    for w in words:
        test = (cur + " " + w).strip()
        if f.getlength(test) <= width:
            cur = test
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def subtitle(img, sc, t):
    for a, b, line in sc["subs"]:
        if a - 0.05 <= t <= b + 0.2:
            d = ImageDraw.Draw(img, "RGBA")
            lines = wrap(line, F_SUB, 1080)
            h = 40 * len(lines) + 20
            y0 = H - 26 - h
            d.rounded_rectangle([90, y0, W - 90, H - 26], 14, fill=(0, 0, 0, 165))
            for i, ln in enumerate(lines):
                d.text((W / 2, y0 + 12 + 40 * i), ln, font=F_SUB, fill=WHITE, anchor="ma")
            return


class Clip:
    def __init__(self, path):
        cap = cv2.VideoCapture(path)
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        self.frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            self.frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))

    def at(self, t, loop=False):
        i = int(t * self.fps)
        if loop:
            i %= len(self.frames)
        return self.frames[min(max(i, 0), len(self.frames) - 1)]


CLIPS = {}


def clip(name):
    if name not in CLIPS:
        CLIPS[name] = Clip(VIDS + name)
    return CLIPS[name]


def fit(frame, maxw, maxh):
    h, w = frame.shape[:2]
    s = min(maxw / w, maxh / h)
    return cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def paste(img, arr, x, y):
    img.paste(Image.fromarray(arr), (int(x), int(y)))


# ---------- scenes ----------
def scene_title(img, d, t, dur):
    a = ease(t / 0.8)
    text(d, (W / 2, 250), "Copying human moves with physics", F_TITLE, anchor="mm", alpha=a)
    text(d, (W / 2, 320), "A real video goes in. A simulated body re-performs it.", F_B, SOFT, "mm", alpha=ease((t - 0.5) / 0.8))
    d.rectangle([W / 2 - 60, 360, W / 2 + 60, 364], fill=tuple(int(BG[i] + (ORANGE[i] - BG[i]) * a) for i in range(3)))
    text(d, (W / 2, 410), "A physical AI demo  ·  MediaPipe + MuJoCo, all on a CPU", F_S, SOFT, "mm", alpha=ease((t - 1.0) / 0.8))


def scene_problem(img, d, t, dur, sc):
    text(d, (80, 90), "The problem", F_H, alpha=ease(t / 0.6))
    s1 = sc["subs"][0][0] - sc["start"]
    s2 = sc["subs"][1][0] - sc["start"]
    cards = [("Motion capture suits", ["Costly suits and studio time", "Still imprecise"], s1),
             ("Poses copied from video", ["Body floats, feet slide", "No weight, no gravity"], s2)]
    for i, (h, pts, ts) in enumerate(cards):
        a = ease((t - ts + 0.2) / 0.6)
        x = 80 + i * 570
        y = 180 + (1 - a) * 30
        d.rounded_rectangle([x, y, x + 530, y + 300], 18, fill=tuple(int(BG[k] + ([18, 40, 62][k] - BG[k]) * a) for k in range(3)))
        text(d, (x + 36, y + 40), h, F_B, ORANGE, alpha=a)
        for j, p in enumerate(pts):
            text(d, (x + 36, y + 110 + j * 60), "×  " + p, F_B, alpha=a)


def scene_idea(img, d, t, dur, sc):
    text(d, (80, 90), "Our approach: three steps", F_H, alpha=ease(t / 0.6))
    steps = [("1", "Watch", "An ordinary video,\nphone or online"),
             ("2", "Read the body", "33 body points per\nframe (MediaPipe)"),
             ("3", "Perform it", "A 72 kg simulated body\nwith real physics")]
    starts = [sc["subs"][1][0], sc["subs"][1][0] + 1.6, sc["subs"][2][0]]
    for i, (n, h, sub) in enumerate(steps):
        a = ease((t - (starts[i] - sc["start"]) + 0.2) / 0.6)
        x = 80 + i * 385
        d.rounded_rectangle([x, 200, x + 350, 480], 18, fill=tuple(int(BG[k] + ([18, 40, 62][k] - BG[k]) * a) for k in range(3)))
        cx = x + 60
        col = tuple(int(BG[k] + (SKY[k] - BG[k]) * a) for k in range(3))
        d.ellipse([cx - 32, 238, cx + 32, 302], fill=col)
        text(d, (cx, 270), n, F_H, BG, "mm", alpha=a)
        text(d, (x + 30, 340), h, F_B, ORANGE, alpha=a)
        for j, ln in enumerate(sub.split("\n")):
            text(d, (x + 30, 390 + j * 34), ln, F_S, WHITE, alpha=a)
        if i < 2:
            text(d, (x + 368, 340), "→", F_H, SOFT, "mm", alpha=a)


def scene_clip(img, d, t, dur, sc):
    o = sc["opt"]
    c = clip(o["video"])
    f = fit(c.at(o["start"] + t, o.get("loop", False)), W - 40, 445)
    x = (W - f.shape[1]) / 2
    y = 145
    paste(img, f, x, y)
    text(d, (x, 34), o["title"], F_H, alpha=ease(t / 0.6))
    split = x + f.shape[1] - f.shape[0]  # sim panel is square
    text(d, (x + 8, y - 6), "Real video", F_S, SKY, "lb")
    text(d, (split + 8, y - 6), "Physics copy", F_S, ORANGE, "lb")
    if o.get("credit"):
        text(d, (x, 90), o["credit"], font(17, "Regular"), SOFT)


def scene_grid(img, d, t, dur, sc):
    text(d, (80, 40), "Every clip, a clean copy", F_H, alpha=ease(t / 0.6))
    names = ["pexels_dance.mp4", "jumping_jacks.mp4", "test_routine.mp4"]
    labels = ["Living-room dance", "Jumping jacks", "Scripted test routine"]
    for i, n in enumerate(names):
        c = clip(n)
        f = fit(c.at(t + i * 0.7, True), 600, 200)
        gx, gy = 40 + (i % 2) * 620, 110 + (i // 2) * 240
        if i == 2:
            gx = (W - 600) / 2
        a = ease((t - i * 0.25) / 0.5)
        if a > 0:
            paste(img, (f * a + np.array(BG) * (1 - a)).astype(np.uint8), gx + (600 - f.shape[1]) / 2, gy)
        text(d, (gx + (600 - f.shape[1]) / 2, gy + 206), labels[i] + "  ·  kept its balance", F_S, SOFT, alpha=a)


def scene_takeaways(img, d, t, dur, sc):
    text(d, (80, 70), "Key takeaways", F_H, alpha=ease(t / 0.6))
    items = [("0 falls", "in every clip we tried: it balances on its own"),
             ("Any CPU", "no graphics card, about 2 minutes per clip"),
             ("Real physics", "motion ready for game characters or robots")]
    for i, (big, small) in enumerate(items):
        ts = sc["subs"][i + 1][0] - sc["start"]
        a = ease((t - ts + 0.2) / 0.6)
        y = 160 + i * 150 + (1 - a) * 20
        col = [ORANGE, SKY, (111, 220, 154)][i]
        d.rectangle([80, y, 88, y + 110], fill=tuple(int(BG[k] + (col[k] - BG[k]) * a) for k in range(3)))
        text(d, (115, y + 4), big, F_BIG, col, alpha=a)
        text(d, (115 + F_BIG.getlength(big) + 30, y + 52), small, F_B, WHITE, alpha=a)


def scene_next(img, d, t, dur, sc):
    text(d, (W / 2, 170), "What's next", F_H, anchor="mm", alpha=ease(t / 0.6))
    items = ["Game fighters", "Copy moves live", "A real robot"]
    for i, s in enumerate(items):
        a = ease((t - 0.8 - i * 1.2) / 0.6)
        x = 120 + i * 360
        d.rounded_rectangle([x, 260, x + 320, 400], 18, fill=tuple(int(BG[k] + ([18, 40, 62][k] - BG[k]) * a) for k in range(3)))
        text(d, (x + 160, 330), s, F_B, WHITE, "mm", alpha=a)
    a = ease((t - dur + 2.2) / 0.6)
    text(d, (W / 2, 480), "Video in. Physics out.", F_TITLE, ORANGE, "mm", alpha=a)


DRAW = dict(title=lambda i, d, t, dur, sc: scene_title(i, d, t, dur), problem=scene_problem, idea=scene_idea,
            clip=scene_clip, grid=scene_grid, takeaways=scene_takeaways, next=scene_next)


def main(out):
    audio, sr, timeline = build_audio()
    total = len(audio) / sr
    sf.write("/tmp/explainer_voice.wav", audio, sr)
    print(f"narration {total:.1f} s", flush=True)
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", "/tmp/explainer_voice.wav",
                          "-c:v", "libx264", "-preset", "slow", "-crf", "23", "-pix_fmt", "yuv420p",
                          "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", out],
                         stdin=subprocess.PIPE)
    n = int(total * FPS)
    for fi in range(n):
        T = fi / FPS
        sc = next(s for s in timeline if s["start"] <= T < s["end"]) if T < timeline[-1]["end"] else timeline[-1]
        t, dur = T - sc["start"], sc["end"] - sc["start"]
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        DRAW[sc["kind"]](img, d, t, dur, sc)
        # fade in/out at scene edges
        fade = min(ease(t / 0.35), ease((dur - t) / 0.35)) if sc["kind"] != "title" or t > 0.35 else ease(t / 0.35)
        subtitle(img, sc, T)
        arr = np.asarray(img)
        if fade < 1:
            arr = (arr * fade + np.array(BG) * (1 - fade)).astype(np.uint8)
        # progress bar
        arr = arr.copy()
        arr[H - 6:H, : int(W * T / total)] = ORANGE
        p.stdin.write(arr.tobytes())
    p.stdin.close()
    p.wait()
    print("wrote", out, f"{total:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/home/user/explainer/explainer.mp4")
