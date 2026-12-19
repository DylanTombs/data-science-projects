"""Spinning 3D render of the network: it builds flat in the order accounts first appeared, tilts into 3D, and
each community whose posts are mostly one non-English language lifts off the ground with a label.
Labels come from data/languages.json (languages.py); nothing about individual accounts is drawn.

  python render.py                 # still png + mp4 in ./output
  python render.py --still 3.6     # just a png at t = 3.6 s
"""
import argparse, json, math, os, subprocess
import numpy as np
from matplotlib import colors as mc, font_manager
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, S, DUR, BG = 1080, 900, 2, 4.0, (5, 5, 8)    # S = supersampling
PAL = ["#ffb627", "#ff5a5f", "#2ec4b6", "#4cc9f0", "#b388ff", "#ff7ac6", "#9ef01a", "#ff8c42", "#6ee7b7", "#f9f871",
       "#60a5fa", "#f472b6", "#c084fc", "#fb7185"]
LIFT_COL = [(76, 201, 240), (255, 122, 198), (255, 182, 39), (158, 240, 26), (179, 136, 255), (46, 230, 200), (255, 90, 95),
            (255, 140, 66), (96, 165, 250), (249, 248, 113)]
NAMES = {"en": "English", "de": "German", "ja": "Japanese", "es": "Spanish", "fr": "French", "ko": "Korean", "pt": "Portuguese",
         "fi": "Finnish", "sv": "Swedish", "nl": "Dutch", "it": "Italian", "ru": "Russian", "uk": "Ukrainian", "pl": "Polish",
         "tr": "Turkish", "zh": "Chinese", "ar": "Arabic", "id": "Indonesian", "da": "Danish", "no": "Norwegian", "nb": "Norwegian",
         "ca": "Catalan", "cs": "Czech", "hu": "Hungarian", "th": "Thai", "hi": "Hindi", "he": "Hebrew", "el": "Greek"}
rgb = lambda hexcol: tuple(int(255 * v) for v in mc.to_rgb(hexcol))
sm = lambda a, b, t: (lambda u: u * u * (3 - 2 * u))(min(1, max(0, (t - a) / (b - a))))


class Scene:
    def __init__(self, data, min_share, min_size):
        g = np.load(os.path.join(data, "graph.npz"))
        self.memb, self.E, self.deg = g["memb"], g["edges"], g["deg"]
        self.N = len(self.memb)
        fin = g["pos"]; c0 = np.median(fin, 0); R = np.percentile(np.abs(fin - c0), 97)
        self.P = (fin - c0) / R
        self.rank = np.argsort(np.argsort(g["first_seen"], kind="stable"))
        langs = json.load(open(os.path.join(data, "languages.json")))
        self.langs, self.top = langs, {}
        for c, v in langs.items():
            if v["langs"]:
                code, share = max(v["langs"].items(), key=lambda kv: kv[1])
                self.top[int(c)] = code if share >= min_share and v["size"] >= min_size else "mixed"
        lifted = sorted((c for c, l in self.top.items() if l not in ("en", "mixed")), key=lambda c: -langs[str(c)]["size"])
        self.order = lifted
        self.lcol = {c: LIFT_COL[j % len(LIFT_COL)] for j, c in enumerate(lifted)}
        self.lift = {c: 0.85 + 0.12 * (j % 2) for j, c in enumerate(lifted)}
        self.Z = np.array([self.lift.get(int(c), 0.0) for c in self.memb])
        self.eng = sum(langs[str(c)]["size"] for c, l in self.top.items() if l == "en")
        self.n_en = sum(1 for l in self.top.values() if l == "en")
        self.tn = 0.05 + 1.5 * (self.rank / self.N) ** 0.6
        self.sz = 1.1 + np.sqrt(self.deg) * 0.5
        bold = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
        self.font, self.small = ImageFont.truetype(bold, 27 * S), ImageFont.truetype(bold, 20 * S)

    def name(self, c): return NAMES.get(self.top[c], self.top[c].upper())

    def colour(self, i, up):
        c = int(self.memb[i]); base = np.array(rgb(PAL[c % len(PAL)]), float)
        tgt = np.array(self.lcol[c], float) if c in self.lcol else np.array([95, 102, 122], float)
        return base * (1 - up) + tgt * up


def camera(t):
    pitch = math.radians(32) + math.radians(26) * sm(0.7, 2.2, t)
    yaw = math.radians(-50) + math.radians(85) * (t / DUR) + math.radians(8) * sm(0, 1.2, t)
    return pitch, yaw, sm(1.1, 2.4, t)


def project(x, y, z, pitch, yaw):
    xr = x * math.cos(yaw) - y * math.sin(yaw); yr = x * math.sin(yaw) + y * math.cos(yaw)
    yc = yr * math.cos(pitch) + z * math.sin(pitch)
    dep = 3.2 + yr * math.sin(pitch) * 0.6; f = 3.2 / np.maximum(dep, 1.2)
    sc = 285 * (1 - 0.06 * math.sin(pitch) / math.sin(math.radians(58)))
    return W / 2 + xr * sc * f, H * 0.50 - yc * sc * f + 60 * math.sin(pitch), f


def frame(sc, t):
    memb, E, P, N = sc.memb, sc.E, sc.P, sc.N
    pitch, yaw, up = camera(t)
    img = Image.new("RGB", (W * S, H * S), BG); dr = ImageDraw.Draw(img, "RGBA")
    ga = int(60 * sm(0.0, 0.8, t))
    if ga:
        for v in np.linspace(-1.6, 1.6, 13):
            for a_, b_ in (((v, -1.6), (v, 1.6)), ((-1.6, v), (1.6, v))):
                xs, ys, _ = project(np.array([a_[0], b_[0]]), np.array([a_[1], b_[1]]), np.zeros(2), pitch, yaw)
                dr.line([(xs[0] * S, ys[0] * S), (xs[1] * S, ys[1] * S)], fill=(120, 130, 160, ga), width=S)
    X, Y, F = project(P[:, 0], P[:, 1], sc.Z * up, pitch, yaw)
    age = t - sc.tn; vis = age >= 0
    for i, j in E[vis[E[:, 0]] & vis[E[:, 1]]]:
        dr.line([(X[i] * S, Y[i] * S), (X[j] * S, Y[j] * S)], fill=tuple(int(v) for v in sc.colour(i, up)) + (22 if sc.Z[i] == 0 or sc.Z[j] == 0 else 40,), width=1)
    if up > 0:   # shadows + stems of lifted communities
        Xg, Yg, _ = project(P[:, 0], P[:, 1], np.zeros(N), pitch, yaw)
        for i in np.where(vis & (sc.Z > 0))[0][::3]:
            dr.ellipse([(Xg[i] - 2) * S, (Yg[i] - 1) * S, (Xg[i] + 2) * S, (Yg[i] + 1) * S], fill=(255, 255, 255, int(28 * up)))
        for c in sc.order:
            m = (memb == c) & vis
            if not m.any(): continue
            gx, gy = np.median(P[m, 0]), np.median(P[m, 1])
            xs, ys, _ = project(np.array([gx, gx]), np.array([gy, gy]), np.array([0, sc.lift[c] * up]), pitch, yaw)
            L = math.hypot(xs[1] - xs[0], ys[1] - ys[0]); q = 0
            while q < L:
                u0, u1 = q / L, min(1, (q + 8) / L)
                dr.line([((xs[0] + (xs[1] - xs[0]) * u0) * S, (ys[0] + (ys[1] - ys[0]) * u0) * S), ((xs[0] + (xs[1] - xs[0]) * u1) * S, (ys[0] + (ys[1] - ys[0]) * u1) * S)], fill=sc.lcol[c] + (int(150 * up),), width=2 * S); q += 15
            dr.ellipse([(xs[0] - 5) * S, (ys[0] - 2.2) * S, (xs[0] + 5) * S, (ys[0] + 2.2) * S], fill=sc.lcol[c] + (int(160 * up),))
    glow = Image.new("RGB", img.size, (0, 0, 0)); dg = ImageDraw.Draw(glow)
    idx = np.where(vis)[0]; idx = idx[np.argsort(-(P[idx, 1] * math.cos(yaw) + P[idx, 0] * math.sin(yaw)))]   # far to near
    for i in idx:
        a = age[i]; s_ = min(1.3, a / 0.08 * 1.3) if a < 0.08 else max(1.0, 1.3 - (a - 0.08) / 0.15 * 0.3)
        cm = min(1, max(0, (a - 0.1) / 0.15)); c = tuple(int(v) for v in sc.colour(i, up) * cm + np.array([235, 237, 245]) * (1 - cm))
        r = sc.sz[i] * s_ * F[i] * S
        dg.ellipse([X[i] * S - r * 2.2, Y[i] * S - r * 2.2, X[i] * S + r * 2.2, Y[i] * S + r * 2.2], fill=tuple(int(v * .5) for v in c))
        dr.ellipse([X[i] * S - r, Y[i] * S - r, X[i] * S + r, Y[i] * S + r], fill=c + (235,))
    img = Image.fromarray(np.minimum(255, np.asarray(img, np.int16) + np.asarray(glow.filter(ImageFilter.GaussianBlur(5 * S)), np.int16) * 0.6).astype(np.uint8))
    dr = ImageDraw.Draw(img, "RGBA")
    boxes = []   # community labels, nudged apart so they don't overlap
    for j, c in enumerate(sc.order):
        m = memb == c; cx, cy = float(np.median(X[m])), float(np.percentile(Y[m], 5)) - 16
        share = sc.langs[str(c)]["size"] / N * 100
        txt = f"{sc.name(c)} {share:.0f}%" if share >= 1 else f"{sc.name(c)} <1%"
        boxes.append([cx, cy, dr.textlength(txt, font=sc.small) / S + 24, j, c, txt])
    for _ in range(60):
        for p in boxes:
            for q in boxes:
                if p is not q and abs(p[0] - q[0]) < (p[2] + q[2]) / 2 + 6 and abs(p[1] - q[1]) < 36:
                    p[1] += 1.5 if p[1] >= q[1] else -1.5
        for p in boxes: p[0] = min(max(p[0], p[2] / 2 + 10), W - p[2] / 2 - 10); p[1] = min(max(p[1], 110), H - 60)
    for cx, cy, bw, j, c, txt in boxes:
        la = sm(2.5 + 0.12 * j, 2.75 + 0.12 * j, t)
        if la <= 0: continue
        dr.rounded_rectangle([(cx - bw / 2) * S, (cy - 34) * S, (cx + bw / 2) * S, (cy - 4) * S], radius=10 * S, fill=(10, 12, 16, int(215 * la)), outline=sc.lcol[c] + (int(255 * la),), width=S * 2)
        dr.text(((cx - bw / 2 + 12) * S, (cy - 32) * S), txt, font=sc.small, fill=(255, 255, 255, int(255 * la)))
    la = sm(2.5, 2.8, t)
    if la > 0 and sc.eng:
        ground = sc.Z == 0; cx, cy = np.median(X[ground]), np.max(Y[ground]) + 26
        txt = f"English {sc.eng / N * 100:.0f}%" + (" (split by topic)" if sc.n_en > 1 else ""); tw = dr.textlength(txt, font=sc.small)
        dr.text((cx * S - tw / 2, cy * S), txt, font=sc.small, fill=(220, 224, 235, int(255 * la)))
    ka = 1 - sm(2.3, 2.6, t)
    if ka > 0:
        dr.text((28 * S, 812 * S), f"accounts: {int(vis.sum()):,}", font=sc.font, fill=(255, 255, 255, int(255 * ka)))
        dr.text((28 * S, 850 * S), "1 dot = 1 account · line = like / reply / repost", font=sc.small, fill=(201, 204, 214, int(255 * ka)))
    for txt, a in (("Live Bluesky data: who interacts with who", (1 - sm(2.35, 2.55, t)) * sm(0, 0.25, t)),
                   ("Communities, coloured by language", sm(2.6, 2.9, t))):
        if a > 0:
            dr.text(((W * S - dr.textlength(txt, font=sc.font)) / 2, 30 * S), txt, font=sc.font, fill=(255, 255, 255, int(255 * a)))
    return img.resize((W, H), Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="output")
    ap.add_argument("--still", type=float, metavar="T", help="only write a png at T seconds (0-4)")
    ap.add_argument("--no-video", action="store_true", help="png only")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--min-share", type=float, default=0.75, help="a community counts as one language above this share (default 0.75)")
    ap.add_argument("--min-size", type=int, default=20, help="smallest community to lift")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sc = Scene(a.data, a.min_share, a.min_size)
    print("lifted:", [(sc.name(c), sc.langs[str(c)]["size"]) for c in sc.order], "| English accounts:", sc.eng)
    t_still = a.still if a.still is not None else 3.6
    frame(sc, t_still).save(os.path.join(a.out, "network.png")); print("wrote", os.path.join(a.out, "network.png"))
    if a.still is None and not a.no_video:
        dst = os.path.join(a.out, "network.mp4")
        ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(a.fps),
                               "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", dst], stdin=subprocess.PIPE)
        for f in range(int(DUR * a.fps)): ff.stdin.write(frame(sc, f / a.fps).tobytes())
        ff.stdin.close(); ff.wait(); print("wrote", dst)


if __name__ == "__main__":
    main()
