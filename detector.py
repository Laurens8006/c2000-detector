#!/usr/bin/env python3
"""C2000/TETRA-activiteitsdetector met webinterface.

Meet alleen of er in de 380-385 MHz-band (TETRA-zenders van portofoons/voertuigen)
een smalbandig signaal opduikt dat er eerder niet was. Er wordt NIETS gedecodeerd.

Een C2000-terminal stuurt volgens de handleiding van de Blu Eye ongeveer elke 4 s een
ultrakorte puls naar de mast. Daarom meet deze versie per milliseconde, neemt de
PIEK per kanaal (geen gemiddelde) en laat al één puls meetellen.

Gebruik:
    python detector.py --sim            # simulatie, geen stick nodig
    python detector.py                  # echte RTL-SDR
    python detector.py --sticks 3       # drie sticks, continu luisteren (hele band tegelijk)
    python detector.py --bench          # meet of jouw Pi/laptop dit aankan
    python detector.py --selftest       # DSP- en detectortests
Open daarna http://localhost:8080
"""
import argparse
import csv
import json
import os
import queue
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

# ---------------------------------------------------------------- bandplan
BAND_START = 380.0e6          # Hz
CH_SPACING = 25e3             # TETRA-kanaalraster
N_CH = 200                    # 380-385 MHz
CH_FREQS = BAND_START + CH_SPACING * (np.arange(N_CH) + 0.5)
FS = 2.4e6                    # samplerate
HOPS = [381.0e6, 383.0e6, 384.5e6]   # drie afstemfrequenties dekken de hele band
FFT_N = 2048                  # 0,85 ms per segment
N_SAMPLES = 120 * FFT_N       # ~102 ms luistertijd per stap
CH_BINS = 21                  # 25 kHz / (2,4 MHz / 2048)
PULSE_SEGS = 6                # pulsvenster: 6 segmenten = ~5 ms
WINDOW = np.hanning(FFT_N).astype(np.float32)
WSUM2 = float(np.sum(WINDOW ** 2))
FRAME_T = 0.056667            # TETRA-frameduur
PULSE_PERIOD = 4.0            # s tussen pulsen van een voertuig (simulatie)
PULSE_LEN = 0.010             # s lengte van een puls (simulatie)


def make_plan():
    """Per hop: kanaalindices en binbereiken voor kanaalvermogen."""
    hop_of = np.argmin(np.abs(CH_FREQS[:, None] - np.array(HOPS)[None, :]), axis=1)
    binw = FS / FFT_N
    plan = []
    for h, fc in enumerate(HOPS):
        idx = np.where(hop_of == h)[0]
        off = CH_FREQS[idx] - fc
        lo = np.round(off / binw - CH_BINS / 2).astype(int) + FFT_N // 2
        plan.append((idx, lo, lo + CH_BINS))
    return plan


PLAN = make_plan()


def _segments(iq):
    iq = np.asarray(iq, dtype=np.complex64)
    iq = iq - iq.mean()                      # DC-piek van de RTL weghalen
    m = len(iq) // FFT_N
    x = iq[: m * FFT_N].reshape(m, FFT_N) * WINDOW
    return np.fft.fftshift(np.fft.fft(x, axis=1), axes=1)


def channel_levels(iq, h):
    """Gemiddeld vermogen per kanaal over het hele blok (relatieve dB)."""
    idx, lo, hi = PLAN[h]
    p = np.mean(np.abs(_segments(iq)) ** 2, axis=0) / WSUM2
    cs = np.concatenate(([0.0], np.cumsum(p)))
    return idx, 10 * np.log10(cs[hi] - cs[lo] + 1e-12)


def pulse_levels_ref(iq, h):
    """Referentie-implementatie (traag, makkelijk te lezen). Alleen voor tests."""
    """Tijdsopgelost: hoogste vermogen per kanaal in een venster van ~5 ms (relatieve dB).

    Breedbandige stoorpulsen (alle kanalen tegelijk) worden per tijdstip weggefilterd
    door de mediaan van de kanalen op dat moment als gemeenschappelijk niveau te zien.
    """
    idx, lo, hi = PLAN[h]
    pw = np.abs(_segments(iq)) ** 2 / WSUM2                      # (tijd, bins)
    cs = np.concatenate((np.zeros((pw.shape[0], 1), pw.dtype), np.cumsum(pw, axis=1)), axis=1)
    ch = cs[:, hi] - cs[:, lo]                                   # (tijd, kanalen)
    c2 = np.concatenate((np.zeros((1, ch.shape[1]), ch.dtype), np.cumsum(ch, axis=0)), axis=0)
    ma = (c2[PULSE_SEGS:] - c2[:-PULSE_SEGS]) / PULSE_SEGS       # gemiddelde per venster
    db = 10 * np.log10(ma + 1e-12)
    common = np.median(db, axis=1)
    db = db - (common - np.median(common))[:, None]              # alleen de schommeling weghalen
    return idx, db.max(axis=0)




try:                                   # scipy rekent de FFT in single precision (veel sneller op een Pi)
    import scipy.fft as _sfft
    _fft = lambda x: _sfft.fft(x, axis=1)
except Exception:                      # zonder scipy: numpy (bij numpy < 2 in dubbele precisie, trager)
    _fft = lambda x: np.fft.fft(x, axis=1)
CHUNK = 12                             # segmenten per brok; blijft in de cache van een Pi (~200 kB)
_WIN32 = WINDOW.astype(np.float32)
_PLAN_FAST = []


def _make_fast_plan():
    for idx, lo, hi in PLAN:
        c0, c1 = int(lo.min()), int(hi.max()) + 1                # +1: reduceat heeft een geldige eindindex nodig
        cols = (np.arange(c0, c1) + FFT_N // 2) % FFT_N           # kolommen in de ongeshifte FFT
        ri = np.empty(2 * len(lo), np.intp)
        ri[0::2], ri[1::2] = lo - c0, hi - c0
        _PLAN_FAST.append((cols, ri))


_make_fast_plan()


def pulse_levels(iq, h):
    """Tijdsopgelost: hoogste vermogen per kanaal in een venster van ~5 ms (relatieve dB).

    Hetzelfde resultaat als pulse_levels_ref, maar in brokken, in single precision en alleen voor
    de bins die bij een kanaal horen. Breedbandige stoorpulsen (alle kanalen tegelijk) worden per
    tijdstip weggefilterd door de mediaan van de kanalen op dat moment af te trekken.
    """
    idx = PLAN[h][0]
    cols, ri = _PLAN_FAST[h]
    iq = np.asarray(iq, dtype=np.complex64)
    iq = iq[: (len(iq) // FFT_N) * FFT_N]
    dc = iq.mean()
    scale = np.float32(1.0 / WSUM2)
    parts = []
    for a in range(0, len(iq) // FFT_N, CHUNK):
        x = iq[a * FFT_N:(a + CHUNK) * FFT_N].reshape(-1, FFT_N)
        x = (x - dc) * _WIN32
        f = _fft(x)
        pw = (f.real * f.real + f.imag * f.imag)[:, cols]
        parts.append(np.add.reduceat(pw, ri, axis=1)[:, 0::2] * scale)    # (tijd, kanalen)
    ch = np.concatenate(parts, axis=0).astype(np.float64)
    c2 = np.concatenate((np.zeros((1, ch.shape[1])), np.cumsum(ch, axis=0)), axis=0)
    ma = (c2[PULSE_SEGS:] - c2[:-PULSE_SEGS]) / PULSE_SEGS
    db = 10 * np.log10(ma + 1e-12)
    common = np.median(db, axis=1)
    db = db - (common - np.median(common))[:, None]
    return idx, db.max(axis=0)


# ---------------------------------------------------------------- detector
DEFAULT_CFG = dict(threshold_db=7.0, k=1, window_s=10.0, hold_s=6.0, warmup=12, alpha=0.02, gain=28.0)
CFG_LIMITS = dict(threshold_db=(2.0, 30.0), k=(1, 8), window_s=(2.0, 60.0), hold_s=(1.0, 30.0), gain=(0.0, 50.0))
DECAY_DB_PER_S = 3.0          # hoe snel de sterktemeter terugzakt na een puls


class Detector:
    """Adaptieve baseline per kanaal; alarm als er k pulsen boven de drempel binnen window_s vallen.

    Een 'puls' is één meting waarin een kanaal ver boven zijn eigen normale piekniveau uitkomt.
    Breedbandige stijging (alle kanalen tegelijk) wordt weggefilterd door de mediaan van
    alle kanalen af te trekken, zodat alleen smalbandige pieken tellen.
    """

    def __init__(self, cfg=None, log_path=None, pulse_log=None):
        self.cfg = dict(DEFAULT_CFG, **(cfg or {}))
        self.log_path = log_path
        self.pulse_log = pulse_log               # elke puls boven de drempel, voor regelmaat-analyse
        self._plog = None
        self.reset()

    def reset(self):
        self.baseline = None
        self.warm = []
        self.hits = deque()                  # (tijd, kanaal, sterkte)
        self.last_trig = None
        self.last_peak = None
        self.held = 0.0
        self.last_t = None
        self.active = None
        self.events = deque(maxlen=15)

    def update(self, levels, now, valid=None):
        """levels: dB per kanaal. valid: optioneel masker; kanalen die in deze ronde niet gemeten zijn
        (een stick die tussen banden schakelt) tellen na de kalibratie als 'normaal'."""
        c = self.cfg
        levels = np.asarray(levels, dtype=float)
        thr = c["threshold_db"]
        dt = 0.0 if self.last_t is None else max(0.0, now - self.last_t)
        self.last_t = now

        trig_sweep = False
        recent = np.zeros(N_CH, bool)
        if self.baseline is None:
            self.warm.append(levels)
            base = np.median(self.warm, axis=0)
            if len(self.warm) >= int(c["warmup"]):
                self.baseline = base
            delta = levels - base
            rel = delta - np.median(delta)
        else:
            if valid is not None and not np.all(valid):
                levels = np.where(valid, levels, self.baseline)
            delta = levels - self.baseline
            rel = delta - np.median(delta)
            hit = rel > thr
            if hit.any():
                i = int(np.argmax(np.where(hit, rel, -np.inf)))
                if self.hits and self.hits[-1][1] == i and now - self.hits[-1][0] < 0.25:
                    # dezelfde puls, verdeeld over twee meetblokken: telt als één
                    self.hits[-1] = (self.hits[-1][0], i, max(self.hits[-1][2], float(rel[i])))
                else:
                    self.hits.append((now, i, float(rel[i])))
                    self._log_pulse(now, i, float(rel[i]))
            while self.hits and now - self.hits[0][0] > c["window_s"]:
                self.hits.popleft()
            for _, i, _s in self.hits:
                recent[i] = True
            if hit.any() and len(self.hits) >= int(c["k"]):
                trig_sweep = True
                self.last_trig = now
                self.last_peak = self.hits[-1][1]
            quiet = (rel < thr / 2) & ~recent
            # alpha geldt per 0,4 s; bij snellere updates (continu) evenredig kleiner
            a = c["alpha"] if dt <= 0 else 1 - (1 - c["alpha"]) ** (min(dt, 2.0) / 0.4)
            self.baseline[quiet] += a * (levels[quiet] - self.baseline[quiet])

        calibrating = self.baseline is None
        alarm = (not calibrating) and self.last_trig is not None and (now - self.last_trig) < c["hold_s"]

        inst_i = int(np.argmax(rel))
        inst = float(max(0.0, rel[inst_i])) if not calibrating else 0.0
        self.held = max(inst, self.held - DECAY_DB_PER_S * dt)
        peak = self.last_peak if alarm and self.last_peak is not None else inst_i
        self._track_event(alarm, now, peak, self.held)

        base_out = self.baseline if self.baseline is not None else np.median(self.warm, axis=0)
        return dict(
            t=now, calibrating=calibrating,
            progress=[min(len(self.warm), int(c["warmup"])), int(c["warmup"])],
            levels=np.round(levels, 1).tolist(), baseline=np.round(base_out, 1).tolist(),
            rel=np.round(rel, 1).tolist(), common=round(float(np.median(levels - base_out)), 1),
            trig=np.where(recent)[0].tolist() if alarm else [], alarm=bool(alarm),
            strength=round(self.held, 1), pulses=len(self.hits), trig_sweep=trig_sweep,
            peak_idx=int(peak), peak_mhz=round(CH_FREQS[peak] / 1e6, 4), cfg=dict(c),
            events=self._events_out(now),
        )

    def _track_event(self, alarm, now, peak, strength):
        if alarm and self.active is None:
            self.active = dict(start=now, max=strength, idx=peak)
        elif alarm and self.active is not None:
            if strength > self.active["max"]:
                self.active.update(max=strength, idx=peak)
        elif not alarm and self.active is not None:
            ev = dict(self.active, end=now)
            self.active = None
            self.events.appendleft(ev)
            self._log(ev)

    def _log_pulse(self, now, i, db):
        if not self.pulse_log:
            return
        try:
            if self._plog is None:
                new = not os.path.exists(self.pulse_log) or os.path.getsize(self.pulse_log) == 0
                self._plog = open(self.pulse_log, "a", newline="")
                if new:
                    csv.writer(self._plog).writerow(["tijd", "epoch_s", "kanaal", "mhz", "db"])
            lt = time.localtime(now)
            csv.writer(self._plog).writerow([time.strftime("%H:%M:%S", lt) + f".{int((now % 1) * 1000):03d}",
                                             f"{now:.3f}", i, round(CH_FREQS[i] / 1e6, 4), round(db, 1)])
            self._plog.flush()
        except OSError:
            pass

    def _log(self, ev):
        if not self.log_path:
            return
        try:
            new = not os.path.exists(self.log_path)
            with open(self.log_path, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["start", "duur_s", "kanaal_mhz", "max_db"])
                w.writerow([time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ev["start"])),
                            round(ev["end"] - ev["start"], 1),
                            round(CH_FREQS[ev["idx"]] / 1e6, 4), round(ev["max"], 1)])
        except OSError:
            pass

    def _events_out(self, now):
        out = []
        if self.active:
            a = self.active
            out.append(dict(tijd=time.strftime("%H:%M:%S", time.localtime(a["start"])),
                            duur=round(now - a["start"], 1), mhz=round(CH_FREQS[a["idx"]] / 1e6, 4),
                            max=round(a["max"], 1), bezig=True))
        for e in self.events:
            out.append(dict(tijd=time.strftime("%H:%M:%S", time.localtime(e["start"])),
                            duur=round(e["end"] - e["start"], 1), mhz=round(CH_FREQS[e["idx"]] / 1e6, 4),
                            max=round(e["max"], 1), bezig=False))
        return out

    def set_cfg(self, new):
        for key, val in new.items():
            if key in CFG_LIMITS:
                lo, hi = CFG_LIMITS[key]
                v = min(max(float(val), lo), hi)
                self.cfg[key] = int(round(v)) if key == "k" else v


# ---------------------------------------------------------------- bronnen
class SimSource:
    """Gesimuleerde ontvanger: ruis, een vaste bron en een voorbijrijdend voertuig.

    Voertuig 'pulse': elke 4 s een puls van 10 ms (zoals de periodieke aanmelding).
    Voertuig 'speech': langdurig zenden in het TDMA-ritme (een gesprek).
    """

    def __init__(self, dwell=0.12, clock=time.time, seed=None):
        self.dwell = dwell
        self.clock = clock
        self.rng = np.random.default_rng(seed)
        self.static = [(CH_FREQS[77], 12.0)]       # vaste bron: wordt weggekalibreerd
        self.vehicle = None
        self.broadband_until = 0.0
        self.gain = 28.0
        self.lock = threading.Lock()              # meerdere nep-sticks lezen tegelijk

    def start_vehicle(self, duration=60.0, freq=None, kind="pulse"):
        f = freq if freq else float(self.rng.choice(CH_FREQS[10:190]))
        self.vehicle = dict(start=self.clock(), dur=float(duration), freq=f, kind=kind,
                            phase=float(self.rng.uniform(0, PULSE_PERIOD)), heard=set())

    def start_broadband(self, duration=12.0):
        self.broadband_until = self.clock() + duration

    def set_gain(self, g):
        self.gain = g

    def info(self):
        """Wat de simulatie nu doet, voor de webpagina (None als er geen voertuig is)."""
        v = self.vehicle
        if not v:
            return None
        now = self.clock()
        rem = v["start"] + v["dur"] - now
        if rem <= 0:
            return None
        out = dict(kind=v["kind"], remaining=int(round(rem)), mhz=round(v["freq"] / 1e6, 4))
        if v["kind"] == "pulse":
            base = v["start"] + v["phase"]
            out["sent"] = 0 if now < base else int((now - base) // PULSE_PERIOD) + 1
            out["heard"] = len(v["heard"])
        return out

    @staticmethod
    def _profile(p):
        return -4.0 + 34.0 * np.sin(np.pi * p) ** 2      # SNR in dB: nadert en verdwijnt weer

    def _tdma_sources(self, tb):
        out = list(self.static)
        v = self.vehicle
        if v and v["kind"] == "speech":
            p = (tb - v["start"]) / v["dur"]
            if 0 <= p < 1:
                out.append((v["freq"], float(self._profile(p))))
        return out

    def _tones(self, t, off, power, m=8):
        amp = np.sqrt(power / m)
        sig = np.zeros(len(t), complex)
        for df in (np.arange(m) - (m - 1) / 2) * 2e3:
            sig += amp * np.exp(1j * (2 * np.pi * (off + df) * t + self.rng.uniform(0, 2 * np.pi)))
        return sig

    def read(self, fc, n):
        if self.dwell:
            time.sleep(self.dwell)
        with self.lock:
            return self._read(fc, n)

    def _read(self, fc, n):
        tb = self.clock()
        t = np.arange(n) / FS
        sigma = 10 ** (8 / 20) if tb < self.broadband_until else 1.0
        iq = (self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n)) * (sigma / np.sqrt(2))
        for f0, snr_db in self._tdma_sources(tb):
            off = f0 - fc
            if abs(off) > 1.1e6:
                continue
            duty = 0.25
            power = 10 ** (snr_db / 10) * CH_BINS / FFT_N * sigma ** 2     # t.o.v. ruisvermogen
            gate = ((t + self.rng.uniform(0, FRAME_T)) % FRAME_T) < duty * FRAME_T
            iq += self._tones(t, off, power / duty) * gate
        v = self.vehicle
        if v:
            if tb > v["start"] + v["dur"] + 1:
                self.vehicle = None
            elif v["kind"] == "pulse" and abs(v["freq"] - fc) <= 1.1e6:
                base, dur = v["start"] + v["phase"], n / FS
                for k in range(max(0, int(np.floor((tb - PULSE_LEN - base) / PULSE_PERIOD))),
                               int(np.floor((tb + dur - base) / PULSE_PERIOD)) + 1):
                    ts = base + k * PULSE_PERIOD
                    p = (ts - v["start"]) / v["dur"]
                    i0, i1 = max(0, int((ts - tb) * FS)), min(n, int((ts + PULSE_LEN - tb) * FS))
                    if 0 <= p < 1 and i1 > i0:
                        if i1 - i0 >= int(0.005 * FS):          # minstens 5 ms in dit meetblok
                            v["heard"].add(k)
                        power = 10 ** (self._profile(p) / 10) * CH_BINS / FFT_N
                        iq[i0:i1] += self._tones(t[i0:i1], v["freq"] - fc, power)
        return iq.astype(np.complex64)


class RtlSource:
    def __init__(self, gain=28.0, ppm=0):
        from rtlsdr import RtlSdr
        self.sdr = RtlSdr()
        self.sdr.sample_rate = FS
        self.sdr.gain = gain
        if ppm:
            self.sdr.freq_correction = ppm

    def set_gain(self, g):
        self.sdr.gain = g

    def read(self, fc, n):
        self.sdr.center_freq = fc
        self.sdr.read_samples(32768)           # afstemtransient weggooien
        return self.sdr.read_samples(n)


# ---------------------------------------------------------------- continu luisteren (meerdere sticks)
def assign_hops(n):
    """Welke afstemfrequenties (indices in HOPS) elke stick krijgt.

    1 stick : schakelt tussen alle drie (de oude werkwijze, ~25% kans per puls)
    2 sticks: één blijft op 383,0 MHz staan, de ander wisselt tussen de twee buitenste banden
    3 sticks: elk één band, de hele 380-385 MHz altijd tegelijk
    """
    return {1: [[0, 1, 2]], 2: [[1], [0, 2]]}.get(n, [[0], [1], [2]])


def rtl_bytes_to_iq(buf):
    u = np.frombuffer(buf, dtype=np.uint8).astype(np.float32) - 127.5
    iq = np.empty(len(u) // 2, np.complex64)
    iq.real = u[0::2] / 127.5
    iq.imag = u[1::2] / 127.5
    return iq


class StickProc:
    """Verwerkt achter elkaar komende blokken van één band. Houdt de laatste ~5 ms van het vorige blok
    vast, zodat een puls die precies over de blokgrens valt niet in twee stukjes wordt gehakt."""

    def __init__(self, h, carry=True):
        self.h, self.use_carry, self.carry = h, carry, None

    def process(self, iq):
        iq = np.asarray(iq, dtype=np.complex64)
        full = iq
        if self.use_carry:
            if self.carry is not None:
                full = np.concatenate((self.carry, iq))
            self.carry = iq[-PULSE_SEGS * FFT_N:].copy()
        return pulse_levels(full, self.h)


class Merger:
    """Voegt de resultaten van alle sticks samen tot één meting per ~0,2 s (hoogste piek per kanaal)."""

    def __init__(self, n_sticks, min_interval=0.2):
        self.n, self.min = n_sticks, min_interval
        self.last = np.full(N_CH, np.nan)
        self._reset()

    def _reset(self):
        self.acc = np.full(N_CH, -np.inf)
        self.seen = set()
        self.t0 = None

    def add(self, i, idx, lv, now):
        if self.t0 is None:
            self.t0 = now
        self.acc[idx] = np.maximum(self.acc[idx], lv)
        self.seen.add(i)

    def take(self, now, force=False):
        """(niveaus, geldig-masker) als er een meting klaar is, anders None."""
        if self.t0 is None:
            return None
        ready = len(self.seen) == self.n and now - self.t0 >= self.min
        if not ready and not (force and self.seen):
            return None
        valid = np.isfinite(self.acc)
        self.last[valid] = self.acc[valid]
        if np.isnan(self.last).any():
            if not force:                      # wacht tot elk kanaal minstens één keer gemeten is
                return None
            self.last[np.isnan(self.last)] = np.nanmedian(self.last) if valid.any() else 0.0
        levels = np.where(valid, self.acc, self.last)
        self._reset()
        return levels, valid


class SimStick:
    """Nep-stick op echte tijd: levert elke 102 ms een blok van de simulatie."""

    def __init__(self, sim, hops):
        self.sim, self.hops, self.mode_used = sim, hops, "sim"
        self.rng = np.random.default_rng()

    @property
    def hopping(self):
        return len(self.hops) > 1

    def set_gain(self, g):
        pass

    def close(self):
        pass

    def run(self, emit, stop):
        dt, nxt = N_SAMPLES / FS, time.time()
        while not stop.is_set():
            h = self.hops[0] if not self.hopping else int(self.rng.choice(self.hops))
            emit(h, self.sim.read(HOPS[h], N_SAMPLES))
            nxt += dt
            delay = nxt - time.time() + (float(self.rng.uniform(0, 0.04)) if self.hopping else 0.0)
            if delay > 0:
                stop.wait(delay)
            else:
                nxt = time.time()


class RtlStick:
    """Echte RTL-SDR in een eigen leesstroom. Eén band: blijft op die frequentie staan en leest
    zonder gaten (asynchroon). Meerdere banden: schakelt willekeurig tussen die banden."""

    def __init__(self, index, hops, gain=28.0, ppm=0):
        from rtlsdr import RtlSdr
        self.index, self.hops, self.mode_used = index, hops, "?"
        self.sdr = RtlSdr(device_index=index)
        self.sdr.sample_rate = FS
        self.sdr.gain = gain
        if ppm:
            self.sdr.freq_correction = ppm
        self.gain = self._gain_applied = gain
        self.rng = np.random.default_rng()

    @property
    def hopping(self):
        return len(self.hops) > 1

    def set_gain(self, g):
        self.gain = g

    def _apply_gain(self):
        if self.gain != self._gain_applied:
            self._gain_applied = self.gain
            try:
                self.sdr.gain = self.gain
            except Exception:
                pass

    def close(self):
        try:
            self.sdr.close()
        except Exception:
            pass

    def run(self, emit, stop):
        if self.hopping:
            return self._run_hop(emit, stop)
        h = self.hops[0]
        self.sdr.center_freq = HOPS[h]
        time.sleep(0.2)
        got = [0]

        def cb(data, ctx=None):
            if stop.is_set():
                self.sdr.cancel_read_async()
                return
            buf = bytes(data)                     # kopie: librtlsdr hergebruikt de buffer
            self._apply_gain()
            got[0] += 1
            if got[0] > 1:                        # eerste blok bevat de afstemtransient
                emit(h, buf)
        try:
            self.mode_used = "async"
            self.sdr.read_bytes_async(cb, num_bytes=2 * N_SAMPLES)
            return
        except Exception as e:
            if got[0] > 2:
                raise
            print(f"stick {self.index}: async lezen lukt niet ({e}); terugvallen op gewoon lezen (kan gaatjes geven)")
        self.mode_used = "sync"
        while not stop.is_set():
            self._apply_gain()
            emit(h, self.sdr.read_samples(N_SAMPLES))

    def _run_hop(self, emit, stop):
        self.mode_used = "hop"
        while not stop.is_set():
            self._apply_gain()
            h = int(self.rng.choice(self.hops))
            self.sdr.center_freq = HOPS[h]
            self.sdr.read_samples(32768)          # afstemtransient weggooien
            emit(h, self.sdr.read_samples(N_SAMPLES))
            stop.wait(float(self.rng.uniform(0, 0.04)))


class Pipeline:
    """Per stick: een leesthread (haalt blokken binnen, niets anders) en een rekenthread."""

    def __init__(self, sticks, min_interval=0.2):
        self.sticks = sticks
        self.stop = threading.Event()
        self.out = queue.Queue(maxsize=500)
        self.inq = [queue.Queue(maxsize=4) for _ in sticks]
        self.merger = Merger(len(sticks), min_interval)
        self.st = [dict(blocks=0, dropped=0, proc_ms=0.0, last=0.0) for _ in sticks]
        self.threads = []

    def start(self):
        for i, s in enumerate(self.sticks):
            for target, args in ((self._read, (i,)), (self._work, (i,))):
                t = threading.Thread(target=target, args=args, daemon=True)
                t.start()
                self.threads.append(t)

    def shutdown(self):
        self.stop.set()
        for t in self.threads:
            t.join(timeout=3)

    def _read(self, i):
        def emit(h, buf):
            try:
                self.inq[i].put_nowait((h, buf))
            except queue.Full:
                self.st[i]["dropped"] += 1         # de rekenthread kan het niet bijhouden
        try:
            self.sticks[i].run(emit, self.stop)
        except Exception as e:
            print(f"stick {i} gestopt: {e}")

    def _work(self, i):
        procs = {}
        st = self.st[i]
        while not self.stop.is_set():
            try:
                h, buf = self.inq[i].get(timeout=0.5)
            except queue.Empty:
                continue
            t0 = time.perf_counter()
            iq = rtl_bytes_to_iq(buf) if isinstance(buf, (bytes, bytearray)) else buf
            if h not in procs:
                procs[h] = StickProc(h, carry=not self.sticks[i].hopping)
            idx, lv = procs[h].process(iq)
            ms = (time.perf_counter() - t0) * 1000
            st["proc_ms"] = ms if st["blocks"] == 0 else 0.9 * st["proc_ms"] + 0.1 * ms
            st["blocks"] += 1
            st["last"] = time.time()
            try:
                self.out.put_nowait((i, idx, lv, time.time()))
            except queue.Full:
                pass

    def step(self, timeout=0.5):
        """Wacht op de volgende samengevoegde meting: (niveaus, masker) of None."""
        deadline = time.time() + timeout
        while True:
            now = time.time()
            try:
                i, idx, lv, t = self.out.get(timeout=max(0.01, deadline - now))
                self.merger.add(i, idx, lv, t)
            except queue.Empty:
                pass
            now = time.time()
            m = self.merger
            r = m.take(now, force=m.t0 is not None and now - m.t0 > 1.5)
            if r:
                return r
            if now >= deadline:
                return None

    def summary(self):
        return dict(sticks=len(self.sticks), modes=[getattr(s, "mode_used", "?") for s in self.sticks],
                    blocks=[s["blocks"] for s in self.st], dropped=sum(s["dropped"] for s in self.st),
                    proc_ms=round(max(s["proc_ms"] for s in self.st), 1))


# ---------------------------------------------------------------- server
class Hub:
    def __init__(self):
        self.lock = threading.Lock()
        self.subs = []
        self.last = None

    def publish(self, msg):
        data = json.dumps(msg)
        with self.lock:
            self.last = data
            for q in self.subs:
                try:
                    q.put_nowait(data)
                except queue.Full:
                    pass

    def subscribe(self):
        q = queue.Queue(maxsize=20)
        with self.lock:
            self.subs.append(q)
            if self.last:
                q.put_nowait(self.last)
        return q

    def unsubscribe(self, q):
        with self.lock:
            if q in self.subs:
                self.subs.remove(q)


def sweep(source, rng, jitter=0.04, wait=time.sleep, after_read=None):
    """Eén keer de hele band afstemmen en per kanaal het pulsniveau teruggeven.

    De volgorde van de stappen en de pauzes ertussen zijn willekeurig. Anders kan het ritme van
    de metingen (ongeveer 0,4 s per ronde) gelijk oplopen met een zender die elke 4,0 s een
    puls geeft, waardoor die puls steeds net buiten de luistertijd van zijn stap valt.
    """
    levels = np.zeros(N_CH)
    for h in rng.permutation(len(HOPS)):
        idx, lv = pulse_levels(source.read(HOPS[h], N_SAMPLES), int(h))
        levels[idx] = lv
        if after_read:
            after_read()
        wait(float(rng.uniform(0, jitter)))
    return levels


class App:
    def __init__(self, source, mode, det, sticks=None):
        self.source, self.mode, self.det, self.sticks = source, mode, det, sticks
        self.hub = Hub()
        self.stop = threading.Event()
        self.rng = np.random.default_rng()

    def run_cont(self):
        pipe = Pipeline(self.sticks)
        pipe.start()
        applied_gain = None
        while not self.stop.is_set():
            g = self.det.cfg["gain"]
            if g != applied_gain:
                for s in self.sticks:
                    s.set_gain(g)
                applied_gain = g
            res = pipe.step(0.5)
            if res is None:
                continue
            msg = self.det.update(res[0], time.time(), res[1])
            msg["mode"] = self.mode
            msg["rx"] = pipe.summary()
            if self.mode == "sim":
                msg["sim"] = self.source.info()
            self.hub.publish(msg)
        pipe.shutdown()

    def run(self):
        if self.sticks:
            return self.run_cont()
        applied_gain = None
        while not self.stop.is_set():
            g = self.det.cfg["gain"]
            if g != applied_gain:
                self.source.set_gain(g)
                applied_gain = g
            msg = self.det.update(sweep(self.source, self.rng), time.time())
            msg["mode"] = self.mode
            if self.mode == "sim":
                msg["sim"] = self.source.info()
            self.hub.publish(msg)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        app = self.server.app
        pages = {"/": "index.html", "/index.html": "index.html", "/kleine": "kleine.html", "/kleine/": "kleine.html"}
        if self.path in pages:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), pages[self.path]), "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif self.path == "/api/state":
            self._send(200, app.hub.last or "{}")
        elif self.path == "/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            q = app.hub.subscribe()
            try:
                while not app.stop.is_set():
                    try:
                        data = q.get(timeout=10)
                        self.wfile.write(f"data: {data}\n\n".encode())
                    except queue.Empty:
                        self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                app.hub.unsubscribe(q)
        else:
            self._send(404, "{}")

    def do_POST(self):
        app = self.server.app
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
        except ValueError:
            return self._send(400, '{"error":"ongeldige JSON"}')
        if self.path == "/api/config":
            app.det.set_cfg(body)
            return self._send(200, json.dumps(app.det.cfg))
        if self.path == "/api/reset":
            app.det.reset()
            return self._send(200, "{}")
        if self.path in ("/api/simulate/vehicle", "/api/simulate/broadband"):
            if app.mode != "sim":
                return self._send(400, '{"error":"alleen in simulatiemodus"}')
            if self.path.endswith("vehicle"):
                kind = "speech" if body.get("kind") == "speech" else "pulse"
                app.source.start_vehicle(float(body.get("duration", 60 if kind == "pulse" else 15)), kind=kind)
            else:
                app.source.start_broadband(float(body.get("duration", 12)))
            return self._send(200, "{}")
        self._send(404, "{}")


# ---------------------------------------------------------------- zelftest
class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t


def run_sim(sim, det, clock, seconds, overhead=0.03, seed=0):
    """Laat de detector met een nepklok draaien: elke stap kost 102 ms luisteren + overhead."""
    rng = np.random.default_rng(seed)
    out, end = [], clock.t + seconds

    def adv(s):
        clock.t += s
    while clock.t < end:
        levels = sweep(sim, rng, wait=adv, after_read=lambda: adv(N_SAMPLES / FS + overhead))
        out.append(det.update(levels, clock.t))
    return out


def run_sim_cont(sim, det, clock, seconds, assign, seed=0):
    """Als run_sim, maar met continu luisterende sticks: elk blok van 102 ms komt van alle sticks tegelijk."""
    rng = np.random.default_rng(seed)
    procs = [{h: StickProc(h, carry=len(hops) == 1) for h in hops} for hops in assign]
    merger = Merger(len(assign), 0.2)
    out, end = [], clock.t + seconds
    while clock.t < end:
        for i, hops in enumerate(assign):
            h = hops[0] if len(hops) == 1 else int(rng.choice(hops))
            idx, lv = procs[i][h].process(sim.read(HOPS[h], N_SAMPLES))
            merger.add(i, idx, lv, clock.t)
        clock.t += N_SAMPLES / FS
        r = merger.take(clock.t)
        if r:
            out.append(det.update(r[0], clock.t, r[1]))
    return out


def selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        print(("OK   " if cond else "FAAL ") + name)
        ok &= bool(cond)

    rng = np.random.default_rng(1)

    def noise(n=N_SAMPLES):
        return (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)

    def tone(ch, h, n, amp):
        return amp * np.exp(2j * np.pi * (CH_FREQS[ch] - HOPS[h]) * np.arange(n) / FS)

    hop_of = lambda ch: int(np.argmin(np.abs(CH_FREQS[ch] - np.array(HOPS))))
    # 1. meting: toon in kanaal X komt in kanaal X uit, voor beide meetmethodes
    for ch in (3, 70, 120, 199):
        h = hop_of(ch)
        iq = noise() + tone(ch, h, N_SAMPLES, 0.05)
        for name, fn in (("gemiddeld", channel_levels), ("piek", pulse_levels)):
            idx, lv = fn(iq, h)
            check(f"toon in kanaal {ch} -> {name}meting piekt in kanaal {idx[int(np.argmax(lv))]}", idx[int(np.argmax(lv))] == ch)
    # 1b. de snelle rekenstap geeft hetzelfde als de simpele referentie
    for hh in range(3):
        iq = noise(N_SAMPLES + 6 * FFT_N) + tone(int(PLAN[hh][0][30]), hh, N_SAMPLES + 6 * FFT_N, 0.05)
        dmax = float(np.abs(pulse_levels(iq, hh)[1] - pulse_levels_ref(iq, hh)[1]).max())
        check(f"snelle rekenstap = referentie voor band {hh} (verschil {dmax:.4f} dB)", dmax < 0.01)
    # 2. korte puls: de piekmeting ziet hem veel sterker dan het gemiddelde
    ch = 70
    h = hop_of(ch)
    iq = noise()
    i0 = 30000
    amp = np.sqrt(10 ** 1.5 * CH_BINS / FFT_N)                     # puls van 15 dB boven de ruis
    iq[i0:i0 + 24000] += tone(ch, h, 24000, amp)                   # 10 ms
    idx, mean_lv = channel_levels(iq, h)
    idx, peak_lv = pulse_levels(iq, h)
    k = int(np.where(idx == ch)[0][0])
    floor_mean, floor_peak = np.median(mean_lv), np.median(peak_lv)
    gain = (peak_lv[k] - floor_peak) - (mean_lv[k] - floor_mean)
    check(f"puls van 10 ms: piekmeting {peak_lv[k] - floor_peak:.1f} dB, gemiddelde {mean_lv[k] - floor_mean:.1f} dB (winst {gain:.1f} dB)", gain >= 6)
    # 3. breedbandstoring van 4 ms op alle kanalen telt niet mee
    a = noise()
    b = a.copy()
    b[40000:43500] += 10 * noise(3500)
    _, pa = pulse_levels(a, 1)
    _, pb = pulse_levels(b, 1)
    check(f"breedbandpuls van +20 dB verhoogt de piek met slechts {pb.max() - pa.max():.1f} dB", pb.max() - pa.max() < 2.5)
    # 4. detectorlogica op synthetische niveaus
    det = Detector()
    now = 0.0
    base = rng.uniform(-30, -28, N_CH)

    def step(extra=None, add_all=0.0):
        nonlocal now
        now += 0.5
        lv = base + rng.normal(0, 0.4, N_CH) + add_all
        for i, d in (extra or {}).items():
            lv[i] += d
        return det.update(lv, now)

    for _ in range(40):
        r = step()
    check("ruis geeft geen alarm", not r["alarm"] and not r["calibrating"])
    r = step({50: 15})
    check("één puls van +15 dB geeft meteen alarm op kanaal 50", r["alarm"] and r["peak_idx"] == 50 and r["strength"] > 12)
    for _ in range(16):
        r = step()
    check("alarm valt weg na de vasthoudtijd en de meter zakt terug", not r["alarm"] and r["strength"] < 5)
    for _ in range(6):
        r = step(add_all=12.0)
    check("breedbandstijging (+12 dB overal) geeft geen alarm", not r["alarm"])
    det.set_cfg(dict(k=2, window_s=10))
    for _ in range(40):
        r = step()
    r = step({60: 15})
    check("k=2: één puls is nog geen alarm", not r["alarm"])
    for _ in range(7):
        step()
    r = step({60: 15})
    check("k=2: tweede puls 4 s later binnen het venster geeft alarm", r["alarm"])
    check("gebeurtenissen worden gelogd", len(det.events) >= 1)
    # 5. keten met simulatie en nepklok: puls elke 4 s
    clk = FakeClock()
    sim = SimSource(dwell=0, clock=lambda: clk.t, seed=7)
    det = Detector()
    msgs = run_sim(sim, det, clk, 12)
    check("simulatie zonder voertuig: gekalibreerd en geen alarm", not msgs[-1]["calibrating"] and not any(m["alarm"] for m in msgs))
    hits, wrong = 0, 0
    for ch in (130, 40, 170):                      # drie passages van 60 s op verschillende kanalen
        sim.start_vehicle(60, freq=CH_FREQS[ch])
        msgs = run_sim(sim, det, clk, 70, seed=ch)
        al = [m for m in msgs if m["alarm"]]
        hits += bool(al)
        wrong += sum(1 for m in al if m["peak_idx"] != ch)
        print(f"     passage kanaal {ch}: alarm in {len(al)} van {len(msgs)} metingen")
    check(f"voertuig met puls om de 4 s: alarm bij {hits} van 3 passages (minstens 2 nodig)", hits >= 2)
    check("alarmen wijzen steeds het juiste kanaal aan", wrong == 0)
    msgs = run_sim(sim, det, clk, 40)
    check("na de passage stopt het alarm weer", not msgs[-1]["alarm"])
    # 6. continu luisteren: puls precies over de blokgrens wordt niet gehalveerd
    ch = 70
    h = hop_of(ch)
    amp = np.sqrt(10 ** 1.5 * CH_BINS / FFT_N)
    a, b = noise(), noise()
    L = int(0.006 * FS)                                            # 6 ms puls, middenin de blokgrens
    a[-L // 2:] += tone(ch, h, L // 2, amp)
    b[:L // 2] += tone(ch, h, L // 2, amp)
    with_carry = StickProc(h)
    with_carry.process(a)
    _, lv_c = with_carry.process(b)
    no_carry = StickProc(h, carry=False)
    no_carry.process(a)
    _, lv_n = no_carry.process(b)
    k = int(np.where(PLAN[h][0] == ch)[0][0])
    d = (lv_c[k] - np.median(lv_c)) - (lv_n[k] - np.median(lv_n))
    check(f"puls over blokgrens: met overlap {d:.1f} dB sterker gemeten dan zonder", d >= 1.5)
    # 7. samenvoegen en niet-gemeten kanalen
    det = Detector(dict(warmup=10))
    now = 0.0
    base = rng.uniform(-30, -28, N_CH)
    valid = np.ones(N_CH, bool)
    valid[100:] = False
    for _ in range(30):
        now += 0.2
        det.update(base + rng.normal(0, 0.4, N_CH), now)
    lv = base + rng.normal(0, 0.4, N_CH)
    lv[150] += 25                                                  # niet gemeten kanaal mag niet alarmeren
    r = det.update(lv, now + 0.2, valid)
    check("kanalen die niet gemeten zijn geven nooit alarm", not r["alarm"])
    m = Merger(2, 0.2)
    m.add(0, PLAN[0][0], np.full(len(PLAN[0][0]), -20.0), 0.0)
    check("samenvoegen wacht tot alle sticks gemeld hebben", m.take(0.3) is None)
    m.add(1, PLAN[1][0], np.full(len(PLAN[1][0]), -21.0), 0.1)
    check("samenvoegen wacht tot elk kanaal één keer gemeten is", m.take(0.3) is None)
    m.add(1, PLAN[2][0], np.full(len(PLAN[2][0]), -22.0), 0.15)
    res = m.take(0.3)
    check("samenvoegen levert alle 200 kanalen", res is not None and res[1].all() and len(res[0]) == N_CH)
    # 8. keten met drie sticks (hele band altijd tegelijk) en met twee
    for n_sticks, chans in ((3, (130, 40)), (2, (100,))):
        assign = assign_hops(n_sticks)
        clk = FakeClock()
        sim = SimSource(dwell=0, clock=lambda: clk.t, seed=11)
        det = Detector(dict(warmup=25))
        msgs = run_sim_cont(sim, det, clk, 9, assign)
        check(f"{n_sticks} sticks, geen voertuig: gekalibreerd en geen alarm", not msgs[-1]["calibrating"] and not any(m["alarm"] for m in msgs))
        for ch in chans:
            sim.start_vehicle(24, freq=CH_FREQS[ch])
            msgs = run_sim_cont(sim, det, clk, 28, assign, seed=ch)
            al = [m for m in msgs if m["alarm"]]
            first = next((m["t"] for m in msgs if m["alarm"]), None)
            wrong = sum(1 for m in al if m["peak_idx"] != ch)
            print(f"     {n_sticks} sticks, passage kanaal {ch}: alarm in {len(al)} van {len(msgs)} metingen")
            check(f"{n_sticks} sticks: voertuig (24 s) op kanaal {ch} geeft alarm, op het juiste kanaal", bool(al) and wrong == 0)
        msgs = run_sim_cont(sim, det, clk, 20, assign)
        check(f"{n_sticks} sticks: na de passage stopt het alarm", not msgs[-1]["alarm"])
    print("ALLES OK" if ok else "FOUTEN GEVONDEN")
    return 0 if ok else 1


# ---------------------------------------------------------------- bench
def _temp_info():
    out = []
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            out.append(f"{int(f.read()) / 1000:.0f} °C")
    except (OSError, ValueError):
        pass
    try:
        import subprocess
        r = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2)
        if r.returncode == 0:
            v = int(r.stdout.strip().split("=")[1], 16)
            out.append("GEEN throttling/onderspanning" if v == 0 else f"LET OP: throttled/onderspanning (code {v:#x})")
    except Exception:
        pass
    return ", ".join(out) or "onbekend"


def bench(args):
    """Meet of deze computer het continu luisteren met 1, 2 of 3 sticks aankan."""
    import resource
    blk = N_SAMPLES / FS
    print(f"Blokduur: {blk * 1000:.0f} ms. Per stick moet elk blok sneller verwerkt zijn dan dit.")
    print(f"Temperatuur nu: {_temp_info()}")
    print(f"numpy {np.__version__}, FFT via {'scipy' if '_sfft' in globals() else 'numpy (installeer python3-scipy voor meer snelheid)'}\n")
    rng = np.random.default_rng(0)
    blocks = [(rng.standard_normal(N_SAMPLES) + 1j * rng.standard_normal(N_SAMPLES)).astype(np.complex64) for _ in range(3)]
    StickProc(0).process(blocks[0])                                # warmlopen (FFT-plannen)
    print("A. Rekenkracht (geen stick nodig): alle sticks tegelijk zo snel mogelijk")
    verdict = {}
    for S in (1, 2, 3):
        n = 30

        def work(k):
            p = StickProc(k % 3)
            for j in range(n):
                p.process(blocks[j % 3])
        ths = [threading.Thread(target=work, args=(k,)) for k in range(S)]
        t0, c0 = time.perf_counter(), time.process_time()
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        T, cpu = time.perf_counter() - t0, time.process_time() - c0
        rt = n * blk / T
        cores = cpu / (n * blk)
        verdict[S] = rt
        tag = "GOED" if rt >= 2 else "KRAP" if rt >= 1.2 else "TE TRAAG"
        print(f"   {S} stick(s): {T / n * 1000:5.0f} ms per blok, {rt:4.1f}x sneller dan realtime, ~{cores * 100:3.0f}% van één kern nodig  -> {tag}")
    print("   (minstens 2x sneller dan realtime is veilig; 1,2-2x is krap, daaronder verlies je metingen)\n")

    found = 0
    if args.sim:
        found = 3
    else:
        try:
            from rtlsdr import RtlSdr
            for i in range(3):
                try:
                    RtlSdr(device_index=i).close()
                    found += 1
                except Exception:
                    break
        except Exception as e:
            print(f"B. Geen RTL-SDR-bibliotheek ({e}); overgeslagen.")
    if not found and not args.sim:
        print("B. Geen RTL-SDR gevonden (of niet te openen). Stick aangesloten? Test met: rtl_test -t")
        print("   Staat SDR++ of een ander programma open? Sluit dat eerst. Meldt rtl_test een kernel-driver, dan moet die geblokkeerd worden.")
    if found:
        if args.sim:
            print("B. Test van de leesketen met NEP-sticks. Let op: het genereren van de nepsignalen kost zelf veel rekenkracht,")
            print("   dus deze regels zeggen niets over jouw hardware; ze laten alleen zien dat de leesketen werkt.")
        else:
            print(f"B. Echte meting met jouw sticks ({found} gevonden), 15 s per stand")
    for k in range(1, found + 1):
        assign = assign_hops(k)
        if args.sim:
            sim = SimSource(dwell=0)
            sticks = [SimStick(sim, hops) for hops in assign]
        else:
            sticks = [RtlStick(i, hops, args.gain, args.ppm) for i, hops in enumerate(assign)]
        pipe = Pipeline(sticks)
        pipe.start()
        c0, t0, n_up = time.process_time(), time.perf_counter(), 0
        while time.perf_counter() - t0 < 15:
            if pipe.step(0.5):
                n_up += 1
        T = time.perf_counter() - t0
        cpu = time.process_time() - c0
        sm = pipe.summary()
        pipe.shutdown()
        for s in sticks:
            s.close()
        rates = [b / T for b in sm["blocks"]]
        ideal = 1 / blk
        lost = max(0.0, 1 - min(rates) / ideal) * 100
        ok = sm["dropped"] == 0 and lost < 3
        print(f"   {k} stick(s) [{'/'.join(sm['modes'])}]: {', '.join(f'{r:.1f}' for r in rates)} blokken/s (ideaal {ideal:.1f}), "
              f"gemist {lost:.0f}%, weggegooid {sm['dropped']}, {sm['proc_ms']:.0f} ms/blok, CPU {cpu / T * 100:.0f}% van één kern, "
              f"{n_up / T:.1f} metingen/s  -> {('GOED' if ok else 'PROBLEEM') if not args.sim else '(nep)'}  [{_temp_info()}]")
    print(f"\nGeheugen (piek): {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
    print("Plak deze uitvoer in de chat, dan kan ik zeggen of drie sticks op deze computer gaan werken.")
    return 0


def make_app(args, det):
    """(app, bron, modus) volgens --sim en --sticks. Ook gebruikt door lcd.py."""
    n = max(1, min(3, getattr(args, "sticks", 1)))
    if args.sim:
        source = SimSource(dwell=0.12 if n == 1 else 0)
        sticks = [SimStick(source, hops) for hops in assign_hops(n)] if n > 1 else None
        mode = "sim"
    else:
        try:
            if n == 1:
                source, sticks = RtlSource(args.gain, args.ppm), None
            else:
                sticks = [RtlStick(i, hops, args.gain, args.ppm) for i, hops in enumerate(assign_hops(n))]
                source = sticks[0]
        except Exception as e:   # te weinig sticks, driver of pyrtlsdr ontbreekt
            sys.exit(f"RTL-SDR niet beschikbaar ({e}). Controleer --sticks, of probeer --sim")
        mode = "rtl"
    if sticks:
        det.cfg["warmup"] = 25                                     # ~5 s kalibreren bij 5 metingen/s
    return App(source, mode, det, sticks), source, mode


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="simulatie zonder RTL-SDR")
    ap.add_argument("--host", default="127.0.0.1", help="gebruik 0.0.0.0 om vanaf andere apparaten te verbinden")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--gain", type=float, default=28.0)
    ap.add_argument("--ppm", type=int, default=0)
    ap.add_argument("--log", default="events.csv")
    ap.add_argument("--pulselog", default="pulses.csv", help="logboek van elke puls boven de drempel (leeg = uit)")
    ap.add_argument("--sticks", type=int, default=1, choices=[1, 2, 3],
                    help="aantal RTL-SDR's: 1 = schakelen tussen banden, 3 = hele band continu")
    ap.add_argument("--bench", action="store_true", help="meet of deze computer dit aankan")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    if args.bench:
        sys.exit(bench(args))

    det = Detector(dict(gain=args.gain), log_path=args.log, pulse_log=args.pulselog or None)
    app, source, mode = make_app(args, det)
    threading.Thread(target=app.run, daemon=True).start()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    srv.app = app
    print(f"Modus: {mode} - open http://{'localhost' if args.host == '127.0.0.1' else args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop.set()


if __name__ == "__main__":
    main()
