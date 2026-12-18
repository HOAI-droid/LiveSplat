# Benchmark

`livesplat-bench` misst Bildqualität, Zeit und Speicher einer Splat-Rekonstruktion auf zurückgehaltenen Testbildern. Er vergleicht nur fertige Renderings mit den Originalbildern und ist damit unabhängig davon, wer trainiert hat: LiveSplat auf dem iPhone, msplat auf dem Mac oder gsplat/Brush auf dem RTX-PC.

## Aufruf

```bash
cd Bench
swift run -c release livesplat-bench selftest
swift run -c release livesplat-bench run --data data --renders results/raw --out results
swift run -c release livesplat-bench eval --dataset data/raum --renders results/raw/raum/gsplat-30k
```

Für Scans aus der App:

```bash
swift run -c release livesplat-bench inspect --dataset ~/Scans/2026-12-20_14-03-11_room
swift run -c release livesplat-bench overlay --dataset ~/Scans/2026-12-20_14-03-11_room --frame 12 --out overlay.png
```

`run` wertet jede Methode unter `results/raw/<datensatz>/<methode>/` für jeden Datensatz in `data/` aus und gibt eine Markdown-Tabelle aus (für PR-Beschreibungen). Mit `--out` landen Tabelle und JSON mit Datum im Ordner.

## Ablage

```
Bench/data/<datensatz>/            Referenzdatensatz, wird nie verändert (nicht im Git)
  transforms.json                  Nerfstudio-Format
  images/...
Bench/results/raw/<datensatz>/<methode>/   Renderings einer Methode (nicht im Git)
  <name des testbilds>.png         gleicher Dateiname ohne Endung wie das Testbild
  meta.json                        optional, siehe unten
Bench/results/<datum>.md|.json     Ergebnistabellen (im Git)
```

`meta.json` (alle Felder optional):

```json
{
  "method": "gsplat-30k",
  "device": "RTX 5060 Ti",
  "iterations": 30000,
  "train_seconds": 1234.5,
  "peak_memory_bytes": 6442450944,
  "num_splats": 1500000
}
```

## Messprotokoll

- **Testbilder:** `test_filenames` (sonst `val_filenames`) aus `transforms.json`, wenn vorhanden. Sonst jedes 8. Bild nach Dateipfad sortiert, beginnend mit dem ersten (Konvention von Mip-NeRF 360 und 3DGS). Diese Bilder dürfen nicht ins Training. `--holdout-every` ändert den Abstand.
- **PSNR:** aus dem mittleren quadratischen Fehler über alle Pixel und Kanäle, Werte in [0, 1], Mittel über die Testbilder.
- **SSIM:** wie im 3DGS-Originalcode: Gauß-Fenster 11 × 11 mit σ = 1,5, je Kanal, Nullrand, C1 = 0,01², C2 = 0,03². Gegen eine unabhängige Nachrechnung geprüft (Test `ssimMatchesInriaReference`).
- **Farben:** sRGB-kodierte Werte wie gespeichert, Alpha wird auf Schwarz verrechnet. Rendering und Testbild müssen gleich groß sein.
- **Zeit und Spitzenspeicher des Trainings:** meldet die Methode in `meta.json`. Auf Apple-Geräten zählt der Physical Footprint (`MemoryFootprint` in LiveSplatCore), denn gegen diesen Wert greift das Speicherlimit von iOS.
- **LPIPS** fehlt noch. Es braucht ein Netz und kommt mit dem ersten Paper-Vergleich (F6).

Bildformate: PNG, JPEG, HEIC und TIFF auf macOS und iOS, binäres PPM überall (Linux nur PPM, für die Tests).

## Scans der App

Ein Scan ist ein Nerfstudio-Datensatz (Aufbau in `Packages/LiveSplatCore/Sources/LiveSplatCore/Export/NerfstudioDatasetWriter.swift`, Entscheidung E21). Die Werte sind metrisch, Y zeigt nach oben. Damit das so bleibt, beim Training mit Nerfstudio die Normalisierung abschalten:

```bash
ns-train splatfacto --data <scan> nerfstudio-data \
  --auto-scale-poses False --center-method none --orientation-method none --load-3D-points True
```

### Prüfschritte für die M1-Abnahme

1. **Vollständigkeit:** `inspect` meldet „in Ordnung" (alle Dateien da, jede Aufnahme mit Tiefe, Belichtung fixiert, Startpunkte vorhanden). Abstand und Unschärfe der Keyframes stehen in der Ausgabe.
2. **Training am PC:** Der Datensatz trainiert in splatfacto oder Brush ohne Fehler. Dabei die Testbilder auslassen (jedes 8. Bild), Renderings unter `results/raw/<scan>/<methode>/` ablegen, dann `run`.
3. **Deckung Tiefe/Bild:** `overlay` legt die LiDAR-Tiefe über das Farbbild. Farbsäume an Kanten zeigen einen Versatz. Das reicht für grobe Fehler; für das Kriterium „unter 1 Pixel" fehlt noch eine automatische Kantenmessung.
4. **Maßband-Test:** Eine bekannte Strecke von etwa 5 m scannen, `sparse_pc.ply` in CloudCompare oder Blender öffnen und die Strecke zwischen zwei Punkten messen. Ziel: unter 1 % Abweichung.
5. **1440p gegen 4K:** Denselben Bauteil-Scan in beiden Formaten aufnehmen, gleich trainieren, mit `run` vergleichen.

## Viewer (M2)

`livesplat-bench viewer` misst den CPU-Pfad des Viewers: Laden, Projektion mit SH, Radix-Sortierung und Kachelzuordnung, jeweils bestes von drei Läufen. Ohne `--file` mit einer synthetischen Wolke (1 Mio. Splats, SH-Grad 3, in einem 4-m-Würfel); mit `--file` für eine echte `.ply` oder `.spz`. Die CPU-Zahlen sind die Referenz, gegen die der Metal-Renderer gemessen wird.

Referenz vom 18.12.2026 (Linux-Container, x86, 4 Kerne, Swift 6.2 Release), 1 Mio. Splats, SH-Grad 3:

| Schritt | ms |
| --- | ---: |
| .ply schreiben (236 MB) | 670 |
| .ply lesen | 500 |
| .spz Version 3 lesen (46 MB, gzip -6) | 1165 |
| Projektion + SH bei 1920 × 1440 | 950–1060 |
| Radix-Sort Referenz (4 × 8 Bit) | 39–78 |
| Swift `sorted` zum Vergleich | 109–195 |

Auf dem Gerät zeigt der Viewer die mittlere GPU-Zeit pro Bild (aus den Zeitstempeln des Command-Buffers). Für die M2-Abnahme: dieselbe 1-Mio.-Datei laden, einmal herumdrehen, GPU-Zeit ablesen; Ziel unter 16,7 ms (60 Hz).
