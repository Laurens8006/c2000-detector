#!/usr/bin/env python3
"""LCD-weergave (480x320) van de C2000-detector, zonder browser of desktop.

Tekent dezelfde ene balk als /kleine en schrijft die rechtstreeks naar het
framebuffer van het scherm. Hergebruikt detector.py voor de ontvangst en detectie.

    python lcd.py --sim --demo --png frame.png        # testen op je laptop
    python lcd.py --fb /dev/fb0 --buzzer-pin 13       # echte Pi + stick
    python lcd.py --web 8080 --host 0.0.0.0           # daarnaast ook de webpagina
"""
import argparse
import json
import os
import queue
import sys
import threading
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import detector as D

W, H = 480, 320
BG, CARD, LINE = (10, 14, 19), (17, 24, 33), (31, 44, 59)
TEXT, DIM, BLUE = (232, 238, 246), (122, 139, 159), (90, 169, 255)
GREEN, ORANGE, RED = (50, 226, 112), (255, 165, 32), (255, 64, 64)
OFF, OFF_LINE = (25, 33, 45), (35, 45, 59)
NAMES = ["Ver", "Dichterbij", "Heel dichtbij"]
ZCOL = [GREEN, ORANGE, RED]
N_LED = 15

# ------------------------------------------------------------------ tekenen
_fonts = {}


def font(size, bold=False):
    key = (size, bold)
    if key in _fonts:
        return _fonts[key]
    names = ["DejaVuSans-Bold.ttf"] if bold else ["DejaVuSans.ttf"]
    f = None
    for d in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/dejavu/", "/usr/share/fonts/TTF/"):
        for n in names:
            try:
                f = ImageFont.truetype(d + n, size)
                break
            except OSError:
                pass
        if f:
            break
    if f is None:
        try:
            f = ImageFont.load_default(size)
        except TypeError:          # oudere Pillow: alleen vast lettertype
            f = ImageFont.load_default()
    _fonts[key] = f
    return f


def nl(v, d):
    return f"{v:.{d}f}".replace(".", ",")


def mix(a, b, t):
    return tuple(int(a[i] * (1 - t) + b[i] * t) for i in range(3))


def led_color(i):
    return GREEN if i < 6 else ORANGE if i < 11 else RED


def build_state(m, muted, has_buzzer, mode, blink):
    """Bericht van de detector -> wat er op het scherm moet."""
    if m is None:
        sub = "Geen verbinding met de laptop…" if mode == "remote" else "Wacht op de ontvanger…"
        return dict(n=0, z=-1, text="Geen data", col=RED, sub=sub,
                    muted=muted, has_buzzer=has_buzzer, mode=mode, blink=False)
    n = 0
    if m["alarm"] and not m["calibrating"]:
        n = max(1, int(min(1.0, m["strength"] / 30) * N_LED + 0.5))
    z = -1 if n == 0 else 0 if n <= 6 else 1 if n <= 11 else 2
    if m["calibrating"]:
        text, col = "Kalibreren…", BLUE
        sub = f"Omgeving leren {m['progress'][0]}/{m['progress'][1]}"
    elif z < 0:
        text, col, sub = "Rustig", DIM, "380–385 MHz"
    else:
        text, col = NAMES[z], ZCOL[z]
        sub = f"+{nl(m['strength'], 0)} dB · {nl(m['peak_mhz'], 3)} MHz"
    return dict(n=n, z=z, text=text, col=col, sub=sub, muted=muted, has_buzzer=has_buzzer,
                mode=mode, blink=blink and z == 2)


def render(st):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((8, 8, W - 9, H - 9), 22, fill=CARD, outline=LINE, width=2)
    d.text((32, 30), st["text"], font=font(44, True), fill=st["col"])

    led_w, gap, y0, h = 24, 4, 118, 92
    x0 = (W - (N_LED * led_w + (N_LED - 1) * gap)) // 2
    for i in range(N_LED):
        x = x0 + i * (led_w + gap)
        if i < st["n"]:
            c = led_color(i)
            if st["blink"] and i >= 11:
                c = mix(c, CARD, 0.45)
            d.rounded_rectangle((x - 3, y0 - 3, x + led_w + 3, y0 + h + 3), 9, fill=mix(c, CARD, 0.68))
            d.rounded_rectangle((x, y0, x + led_w, y0 + h), 6, fill=c, outline=mix(c, (255, 255, 255), 0.35))
        else:
            d.rounded_rectangle((x, y0, x + led_w, y0 + h), 6, fill=OFF, outline=OFF_LINE)

    d.text((32, 232), st["sub"], font=font(24), fill=TEXT if st["n"] else DIM)
    f = font(16)
    d.text((32, 276), "SIM" if st["mode"] == "sim" else "LIVE", font=f, fill=DIM)
    right = "gedempt" if st["muted"] else ("geluid aan" if st["has_buzzer"] else "geen buzzer")
    try:
        tw = d.textlength(right, font=f)
    except Exception:
        tw = len(right) * 9
    d.text((W - 32 - tw, 276), right, font=f, fill=DIM)
    return img


# ------------------------------------------------------------------ framebuffer
class FB:
    """Schrijft een PIL-beeld naar een Linux-framebuffer (16, 24 of 32 bit)."""

    def __init__(self, path=None, geom=None, rotate=None):
        if geom:
            self.w, self.h, self.bpp, self.stride = geom
            self.path = path
        else:
            self.path, self.w, self.h, self.bpp, self.stride = self._detect(path)
        if not os.path.exists(self.path):
            open(self.path, "wb").close()
        self.f = open(self.path, "r+b", buffering=0)
        portrait = (self.w, self.h) == (H, W)
        self.rot = rotate if rotate is not None else (90 if portrait else 0)
        print(f"Framebuffer {self.path}: {self.w}x{self.h}, {self.bpp} bit, stride {self.stride}, rotatie {self.rot}")

    @staticmethod
    def _detect(path):
        base = "/sys/class/graphics"
        names = sorted(n for n in os.listdir(base) if n.startswith("fb") and n[2:].isdigit()) if os.path.isdir(base) else []
        info = {}
        for n in names:
            try:
                w, h = (int(x) for x in open(f"{base}/{n}/virtual_size").read().strip().split(","))
                bpp = int(open(f"{base}/{n}/bits_per_pixel").read())
                stride = int(open(f"{base}/{n}/stride").read())
                info[n] = (w, h, bpp, stride)
            except (OSError, ValueError):
                pass
        if not info:
            sys.exit("Geen framebuffer gevonden. Is de schermdriver actief? Zie de handleiding, of test met --png.")
        if path:
            n = os.path.basename(path)
            if n not in info:
                sys.exit(f"{path} niet gevonden. Beschikbaar: {', '.join(info)}")
        else:
            match = [n for n, v in info.items() if {v[0], v[1]} == {W, H}]
            n = match[0] if match else list(info)[-1]
        return ("/dev/" + n,) + info[n]

    def show(self, img):
        if self.rot:
            img = img.rotate(self.rot, expand=True)
        a = np.asarray(img.convert("RGB"), dtype=np.uint16)
        h, w = a.shape[:2]
        r, g, b = a[..., 0], a[..., 1], a[..., 2]
        if self.bpp == 16:
            raw = (((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)).astype("<u2").view(np.uint8).reshape(h, -1)
        elif self.bpp == 32:
            raw = np.dstack([b, g, r, np.full_like(r, 255)]).astype(np.uint8).reshape(h, -1)
        elif self.bpp == 24:
            raw = np.dstack([b, g, r]).astype(np.uint8).reshape(h, -1)
        else:
            raise RuntimeError(f"{self.bpp} bit framebuffer wordt niet ondersteund")
        out = np.zeros((self.h, self.stride), np.uint8)
        out[:h, : raw.shape[1]] = raw[: self.h]
        self.f.seek(0)
        self.f.write(out.tobytes())


# ------------------------------------------------------------------ geluid en aanraking
class Beeper:
    """Piept via een buzzer op een GPIO-pin (alleen als --buzzer-pin is opgegeven)."""
    INTERVAL = [0.70, 0.35, 0.14]
    FREQ = [900, 1150, 1500]
    DUR = 0.11

    def __init__(self, pin, kind):
        self.zone, self.muted, self.dev, self.kind = -1, False, None, kind
        if pin is None:
            return
        try:
            from gpiozero import Buzzer, TonalBuzzer
            from gpiozero.tones import Tone
            self.Tone = Tone
            self.dev = TonalBuzzer(pin, mid_tone=Tone(1100), octaves=1) if kind == "passive" else Buzzer(pin)
        except Exception as e:
            print(f"Buzzer niet beschikbaar ({e}); ga door zonder geluid.")
            return
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while True:
            z = self.zone
            if z < 0 or self.muted:
                time.sleep(0.1)
                continue
            if self.kind == "passive":
                self.dev.play(self.Tone(frequency=self.FREQ[z]))
                time.sleep(self.DUR)
                self.dev.stop()
            else:
                self.dev.on()
                time.sleep(self.DUR)
                self.dev.off()
            time.sleep(max(0.02, self.INTERVAL[z] - self.DUR))


def touch_thread(on_tap):
    """Tik op het scherm = geluid dempen/aanzetten (alleen als python3-evdev is geïnstalleerd)."""
    try:
        import evdev
    except ImportError:
        return
    dev = None
    for p in evdev.list_devices():
        dd = evdev.InputDevice(p)
        if "ads7846" in dd.name.lower() or "touch" in dd.name.lower():
            dev = dd
            break
    if dev is None:
        return
    last = 0.0
    for ev in dev.read_loop():
        if ev.type == evdev.ecodes.EV_KEY and ev.code == evdev.ecodes.BTN_TOUCH and ev.value == 1:
            if time.time() - last > 0.5:
                last = time.time()
                on_tap()


# ------------------------------------------------------------------ extern (data van een andere computer)
class RemoteFeed:
    """Haalt de metingen op van een detector die op een andere computer draait (de /events-stroom).
    Bij een verbroken verbinding blijft hij elke 2 s opnieuw proberen."""

    def __init__(self, url):
        self.url = url.rstrip("/") + "/events"
        self.q = queue.Queue(maxsize=20)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        import urllib.request
        while True:
            try:
                with urllib.request.urlopen(self.url, timeout=15) as r:
                    for raw in r:
                        if raw.startswith(b"data: "):
                            try:
                                self.q.put_nowait(raw[6:].decode())
                            except queue.Full:
                                try:
                                    self.q.get_nowait()
                                except queue.Empty:
                                    pass
                                self.q.put_nowait(raw[6:].decode())
            except Exception:
                pass
            time.sleep(2)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="simulatie zonder RTL-SDR")
    ap.add_argument("--demo", action="store_true", help="in simulatie: laat om de 80 s een voertuig voorbijrijden (60 s, puls om de 4 s)")
    ap.add_argument("--gain", type=float, default=28.0)
    ap.add_argument("--ppm", type=int, default=0)
    ap.add_argument("--sticks", type=int, default=1, choices=[1, 2, 3], help="aantal RTL-SDR's (3 = hele band continu)")
    ap.add_argument("--log", default="events.csv")
    ap.add_argument("--pulselog", default="pulses.csv", help="logboek van elke puls boven de drempel (leeg = uit)")
    ap.add_argument("--fb", help="framebuffer, bijvoorbeeld /dev/fb0 (standaard: automatisch zoeken)")
    ap.add_argument("--fb-geom", help="alleen voor tests: breedte,hoogte,bits,stride")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], help="beeld draaien (standaard automatisch)")
    ap.add_argument("--png", help="schrijf elk beeld ook naar dit PNG-bestand (handig op je laptop)")
    ap.add_argument("--buzzer-pin", type=int, help="GPIO-nummer van een buzzer, bijvoorbeeld 13")
    ap.add_argument("--buzzer", choices=["active", "passive"], default="active")
    ap.add_argument("--web", type=int, metavar="POORT", help="start ook de webpagina op deze poort")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--remote", metavar="URL", help="alleen weergave: haal de metingen op van een detector op een andere computer, "
                    "bijvoorbeeld http://192.168.1.20:8080")
    args = ap.parse_args()

    fb = None
    if args.fb or args.fb_geom or not args.png:
        geom = tuple(int(x) for x in args.fb_geom.split(",")) if args.fb_geom else None
        fb = FB(args.fb, geom, args.rotate)

    app = source = feed = None
    if args.remote:
        feed = RemoteFeed(args.remote)
        mode = "remote"
        print(f"Weergave van {args.remote} (de detector draait op de andere computer)")
    else:
        det = D.Detector(dict(gain=args.gain), log_path=args.log, pulse_log=args.pulselog or None)
        app, source, mode = D.make_app(args, det)
        threading.Thread(target=app.run, daemon=True).start()
        if args.web:
            srv = D.ThreadingHTTPServer((args.host, args.web), D.Handler)
            srv.daemon_threads = True
            srv.app = app
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            print(f"Webpagina: http://{args.host}:{args.web}")
        if args.sim and args.demo:
            def demo():
                time.sleep(8)
                while True:
                    source.start_vehicle(60)
                    time.sleep(80)
            threading.Thread(target=demo, daemon=True).start()

    beeper = Beeper(args.buzzer_pin, args.buzzer)
    has_buzzer = beeper.dev is not None

    def toggle_mute():
        beeper.muted = not beeper.muted
    threading.Thread(target=touch_thread, args=(toggle_mute,), daemon=True).start()

    q = feed.q if feed else app.hub.subscribe()
    last_key, last_draw, blink = None, 0.0, False
    print("Draait. Stop met Ctrl+C.")
    try:
        while True:
            try:
                m = json.loads(q.get(timeout=3))
                while True:                      # alleen het nieuwste bericht tekenen
                    try:
                        m = json.loads(q.get_nowait())
                    except queue.Empty:
                        break
            except queue.Empty:
                m = None
            blink = not blink
            st = build_state(m, beeper.muted, has_buzzer, (m.get("mode", mode) if m else mode), blink)
            beeper.zone = st["z"]
            key = tuple(st[k] for k in ("n", "z", "text", "sub", "muted", "blink", "col"))
            if key != last_key or time.time() - last_draw > 30:
                img = render(st)
                if fb:
                    fb.show(img)
                if args.png:
                    img.save(args.png + ".tmp.png")
                    os.replace(args.png + ".tmp.png", args.png)
                last_key, last_draw = key, time.time()
    except KeyboardInterrupt:
        pass
    finally:
        if app:
            app.stop.set()


if __name__ == "__main__":
    main()
