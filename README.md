# C2000-detector

Zelfbouw-detector voor C2000/TETRA-activiteit in 380-385 MHz (in de stijl van de Target Blu Eye), met een RTL-SDR.
Er wordt **niets gedecodeerd**: het meet alleen of er een signaal verschijnt dat er eerder niet was.

## Snel starten

    python3 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    python3 detector.py --sim                 # simulatie, geen stick nodig  -> http://localhost:8080  (en /kleine)
    python3 detector.py --sticks 1            # echte stick (1 stick wisselt tussen drie banden)
    python3 detector.py --sticks 3            # drie sticks: hele band continu
    python3 detector.py --bench               # meet of deze computer het aankan
    python3 detector.py --selftest            # tests (duurt een paar minuten)

Voor Fedora: `sudo dnf install rtl-sdr` en controleer met `rtl_test -t`.

## Onderdelen

| Bestand | Wat |
|---|---|
| `detector.py` | ontvangst, detectie, webserver (`/`, `/kleine`, `/api/state`, `/events`) |
| `index.html`, `kleine.html` | dashboard en de ene LED-balk |
| `lcd.py` | LED-balk op een 480x320 SPI-scherm (framebuffer) met buzzer; `--remote URL` haalt de gegevens van een andere computer |
| `analyse_pulsen.py` | zoekt regelmaat (~4 s) in `pulses.csv` |
| `c2000-lcd.service`, `c2000-lcd-remote.service` | automatisch starten op de Pi |

## Pi als losse weergave

Op de laptop: `python3 detector.py --sticks 1 --host 0.0.0.0`.
Op de Pi met het scherm: `python3 lcd.py --remote http://<ip-van-laptop>:8080 --buzzer-pin 13`.

## Logboeken

- `events.csv`: elk alarm
- `pulses.csv`: elke puls boven de drempel (`--pulselog ""` zet dit uit); daarna `python3 analyse_pulsen.py`
