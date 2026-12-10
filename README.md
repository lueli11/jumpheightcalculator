# JumpLab

Misst Flugzeit, Absprunggeschwindigkeit und Sprunghöhe aus einem Handyvideo.
Live: [jumplab.jonasleuenberger.com](https://jumplab.jonasleuenberger.com)

> **In English:** JumpLab measures jump height from a slow-motion phone video. It tracks the body with
> MediaPipe, fits a parabola to the hip during flight and derives the scale from gravity itself, so no
> reference object and no fixed camera distance are needed. If a video cannot be measured reliably, it
> says why instead of showing a number.

![Ergebnis einer Analyse: Skelett, Kontaktsignal und Sprunghöhe](docs/ergebnis.png)

## Wie es funktioniert

1. **Pose:** MediaPipe findet in jedem Frame Hüfte, Knie, Knöchel und Fuss.
2. **Absprung und Landung:** Aus dem Kontaktsignal am Boden folgen die beiden Frames und damit die Flugzeit.
3. **Flugbahn:** Durch die Hüfte im Flug wird eine Parabel gelegt.
4. **Massstab:** In der Luft wirkt nur die Schwerkraft. Aus der Krümmung der Parabel in Pixeln und
   g = 9.81 m/s² folgt, wie viele Pixel ein Meter sind.
5. **Kontrolle:** Vier Höhenschätzer und mehrere Plausibilitätsgrenzen. Passt etwas nicht, gibt es
   keine Zahl, sondern den Grund.

Stack: Python, MediaPipe, OpenCV, SciPy, FastAPI, arq/Redis, Next.js.

## Deployen

    docker compose up --build -d

Danach: Weboberfläche auf Port **3050**, API auf Port **8000** (Doku unter
`/docs`). Beide sind verstellbar:

    WEB_PORT=3050 API_PORT=8000 docker compose up --build -d

Port 3000 ist bewusst nicht die Voreinstellung - auf einem Dokploy-Host läuft
dort Dokploy selbst. Wer `API_PORT` ändert, muss auch `NEXT_PUBLIC_API_BASE`
setzen, sonst sucht der Browser die API weiterhin auf 8000.
Vier Container: `web`, `api`, `worker`, `redis`. Videos und Datenbank liegen im
Volume `jumpheightcalculator-data`.

Der Browser spricht die API **direkt** auf Port 8000 an, nicht über die
Web-App. Läuft alles auf demselben Host, funktioniert das ohne Konfiguration.
Liegt die API woanders, setze `NEXT_PUBLIC_API_BASE` beim Bauen des
`web`-Containers.

Beide Ports müssen vom Handy aus erreichbar sein.

## Ohne Docker

    py -3.12 -m venv .venv
    .venv/Scripts/pip install -e ".[dev]"
    .venv/Scripts/python -m jumpheightcalculator analyze VIDEO.MOV --jump-type cmj --mass-kg 65

Weboberfläche lokal, in drei Terminals:

    .venv/Scripts/python -m uvicorn jumpheightcalculator.api:app --port 8000
    .venv/Scripts/python scripts/local_worker.py
    cd web && npm run dev

Dann http://localhost:3050 . `local_worker.py` ersetzt den arq-Worker auf
Maschinen ohne Redis.

## Aufnehmen

Slo-Mo ab 120 fps (240 ist besser), kurze Belichtung, Handy quer auf ein Stativ
so hoch wie möglich, 3-4 m Abstand, senkrecht zur Sprungebene, ganzer Körper
im Bild, enge Kleidung, kontrastreicher Boden.

## Kameraposition

Abstand und Kamerahöhe sind **egal**. Das ist keine Behauptung, sondern
gerechnet: eine Lochkamera-Simulation über eine echte Wurfparabel, durch
denselben Fit und dieselbe Selbstkalibrierung (R5) wie ein echtes Video.

    Abstand 2 - 10 m          Abweichung 0.0000 %
    Kamerahöhe 0.05 - 2.5 m   Abweichung 0.0000 %
    Neigung 0 - 30 Grad       Abweichung max. +0.04 %

Der Grund: R5 leitet den Massstab aus der Krümmung derselben Kurve ab. Ein
konstanter Massstabsfehler kürzt sich dabei heraus - `h = g·v0²/(2a²)` bleibt
unverändert, wenn v0 und a mit demselben Faktor skalieren.

Auch die Genauigkeit leidet kaum. Mit 2 px Keypoint-Rauschen bei 120 fps:

    Abstand   Person im Bild   Streuung
      2 m        1225 px        0.06 cm
      6 m         408 px        0.17 cm
     14 m         175 px        0.39 cm

Der Fit mittelt über rund hundert Flugframes, deshalb fällt Rauschen wenig ins
Gewicht.

**Was nicht egal ist: eine Massstabsänderung *während* des Sprungs.** Wer auf die
Kamera zu springt, wird im Bild grösser, und dann gilt kein einziger Massstab
mehr für die ganze Flugbahn. Genau das prüft die App an Ober- und
Unterschenkel - Knochen wachsen nicht. Ab 12 % Änderung gibt es keinen Wert,
sondern den Grund. An einem abgelehnten Video waren es 33 %.

## Slo-Mo, das schon verlangsamt exportiert ist

Die Fotos-App kann eine Zeitlupe **verlangsamt** exportieren. Im Video steht dann
die Abspielrate, nicht die Aufnahmerate: 30 fps, obwohl mit 120 gefilmt wurde.
Die Zeitachse ist damit vierfach gestreckt - und die Höhe hängt **quadratisch**
daran, also sechzehnfach daneben.

Die App merkt das und rechnet nicht: der Sprung dauert dann länger, als
physikalisch möglich ist, und der Massstab aus der Selbstkalibrierung ergäbe
eine Person von 24 m. Zwei Auswege:

1. **Neu exportieren.** In Fotos die Zeitlupen-Marker ganz aufziehen, dann liegen
   die echten 120 oder 240 fps in der Datei und alles rechnet von selbst.
2. **Aufnahmerate angeben.** Beim Hochladen ins Feld *fps der Aufnahme* - oder
   **nachträglich**: kommt die Verweigerung, steht auf demselben Bildschirm ein
   Feld dafür, und die App rechnet dieselbe Analyse neu. Das Video bleibt liegen,
   es muss nicht noch einmal hochgeladen werden. Auf der Kommandozeile:

        ... analyze VIDEO.MOV --capture-fps 120

Die Angabe staucht die Zeitstempel um `Container-Rate / Aufnahmerate`. Gerechnet
wird weiter mit den echten, ungleich verteilten Zeitstempeln (R1) - nur auf der
richtigen Skala. **Eine falsche Angabe ist quadratisch falsch**, darum steht sie
als Warnung neben dem Ergebnis. Grob falsche Werte fangen die Plausibilitäts-
grenzen ab, ein Ergebnis mit unmöglicher Körpergrösse wird abgelehnt.

## Das Gewicht

Das Gewicht ist **optional**. Es wird für genau zwei Grössen gebraucht:

    J = m · v₀                          Absprungimpuls        [Ns]
    F̄ = m · v₀ / t_abdruck + m · g      mittlere Kraft        [N]

Höhe, Absprunggeschwindigkeit und Flugzeit kommen ohne aus.

**Wattzahlen gibt es bewusst nicht.** Peak Power braucht den Kraft-Zeit-Verlauf
einer Kraftmessplatte; aus Video ist nur der Mittelwert über die Abdruckphase
seriös. Regressionsformeln wie Sayers oder Lewis sind an bestimmten
Populationen kalibriert und bleiben draussen - eine Wattzahl mit ±20 %
Unsicherheit sieht präziser aus, als sie ist.

## Was gemessen wird

`E2` ist der Referenzwert: der Scheitel der gefitteten Hüfte-Parabel. `E1` aus
der Flugzeit überschätzt bauartbedingt, weil man gestreckt abspringt und
gebeugt landet - `Delta` sagt, um wie viel. `E3` fittet dieselbe Bewegung auf dem
Ganzkörper-Schwerpunkt; `|E2-E3|` ist das Gütemass. `E4` nutzt nur die
Fallphase.

Keine Wattzahlen: Peak Power braucht den Kraft-Zeit-Verlauf einer
Kraftmessplatte. Impuls und mittlere Kraft gibt es mit Körpermasse.

**Geht die Flugbahn nicht, bleibt die Flugzeit.** Ist die Hüfte zu verrauscht
für einen sauberen Parabelfit, rechnet die App die Höhe allein aus den beiden
Kontaktframes (`h = g·t²/8`) und sagt das dazu. Dieser Wert überschätzt
bauartbedingt - auf sauberen Aufnahmen um 3 bis 6 cm, bei tiefer Landung
deutlich mehr - dafür braucht er weder Massstab noch Pose noch Perspektive.
Absprung, Landung und Flugzeit stimmen davon unberührt.

Steht dagegen das **Timing** in Frage - zu wenige Flugframes, unplausible
Flugzeit, gestreckte Zeitachse - gibt es weiterhin keine Zahl, sondern den
Grund.

## Tests

    .venv/Scripts/ruff check .                        # Lint
    .venv/Scripts/python -m pytest -q -m "not slow"   # schnell
    .venv/Scripts/python -m pytest -q                 # inkl. Videogenerierung
    cd web && npx playwright test                     # braucht laufende Dienste

Lint und die schnellen Tests laufen auch in GitHub Actions
(`.github/workflows/ci.yml`) bei jedem Push und Pull Request - dort zusätzlich
mit Web-Typcheck und -Build.

## Lizenz

Apache-2.0, siehe [LICENSE](LICENSE).
