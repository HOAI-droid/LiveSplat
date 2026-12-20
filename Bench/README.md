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

### Chunks und kompakte Daten (R2, R3), .spz Version 4

```bash
swift run -c release livesplat-bench chunks
swift run -c release livesplat-bench export --file <datei.spz>   # gibt die Ladezeit aus
```

19.12.2026, Linux-Container, Instant-Splats des synthetischen Raums, Kamera im Raum:

| Kantenlänge | Chunks | sichtbar | Auswahl je Bild |
| --- | ---: | ---: | ---: |
| 1 m (Standard) | 91 | 31 % | 0,013 ms |
| 2 m | 38 | 39 % | 0,006 ms |
| 4 m | 8 | 64 % | 0,001 ms |

Aufbau der Chunks rund 5 ms. Speicher je Splat auf der GPU: SH 0 32 Byte gepackt gegen 56 Byte fp32, SH 3 122 gegen 236 Byte. .spz laden, 1 Mio. Splats SH 3: Version 4 (ZSTD) 0,93 s, Version 3 0,87 s.

## Instant-Splats (M3)

`livesplat-bench instant` misst Phase A: Tiefe verdichten (Joint-Bilateral mit linearer Anpassung) und flache Scheiben setzen (T1, T2), Keyframe für Keyframe wie während des Scans. Jedes 8. Bild wird zurückgehalten und am Ende mit dem CPU-Rasterizer gerendert (PSNR, Abdeckung).

```bash
# synthetischer Raum (5 × 2,6 × 4 m, Tisch, Plakate, Fliesen), 120 Bilder, läuft überall
swift run -c release livesplat-bench instant
# Scan aus der App (JPEG lesen braucht ImageIO, also macOS)
swift run -c release livesplat-bench instant --dataset data/<scan> --out results/instant.ply --preview results/instant.png
# Varianten
swift run -c release livesplat-bench instant --sigma 0.75 --opacity 0.9 --min-tile 2 --lift 0
```

Referenz vom 18.12.2026 (Linux-Container, x86, 4 Kerne, Release, CPU, ein Thread), synthetischer Raum, 120 Bilder, Arbeitsauflösung 480 × 360, Tiefe 256 × 192:

| Messgröße | Wert |
| --- | ---: |
| Erste Splats nach dem ersten Keyframe | 67–74 ms (1602 Splats) |
| Tiefe verdichten je Keyframe (Median) | 60–88 ms |
| Splats setzen je Keyframe (Median) | 9,8 ms |
| Splats nach 105 Keyframes | 54 913 |
| PSNR zurückgehaltene Ansichten | 24,68 dB |
| Abdeckung zurückgehaltene Ansichten | 100 % |

Gewählte Parameter (E33), PSNR auf den zurückgehaltenen Ansichten, damals noch mit einfacher Abdeckungsprüfung:

| Variante | PSNR | Splats |
| --- | ---: | ---: |
| σ 0,75 · Deckkraft 0,9 (gewählt) | 23,73 dB | 54 880 |
| σ 0,75 · 0,9 mit Detail-Anhebung 0,001 | 23,38 dB | 56 002 |
| σ 0,65 · 0,95 | 22,93 dB | 54 880 |
| σ 0,6 · 0,9 | 20,38 dB | 56 002 |
| ohne T2 (nur 16-px-Kacheln) | 20,90 dB | 4 246 |
| gewählt + Abdeckung als aufsummierte Deckkraft (E34) | **24,68 dB** | 54 913 |

Die Tiefe ist im synthetischen Raum exakt; echte LiDAR-Daten haben Rauschen und Lücken. Für die M3-Abnahme auf dem iPhone: In der Aufnahme zeigt die Kennzahl „Splats“ den Fortschritt, die Zeit je Keyframe steht in `CaptureStatus.instantMilliseconds`. Danach den Scan auf den Mac kopieren und `instant --dataset` laufen lassen, Ergebnis gegen die Desktop-Referenz (splatfacto oder Brush mit 30 000 Schritten) in `results/` ablegen.

### Kantenfilter (E59)

```bash
swift run -c release livesplat-bench instant --edges mixed                  # Filter an (Standard)
swift run -c release livesplat-bench instant --edges mixed --edge-filter 0  # Filter aus
swift run -c release livesplat-bench instant --edges mixed --edge-share 0.2 --edge-confidence 2
```

`--edges mixed` stellt einen Schrank in den synthetischen Raum (Silhouetten mit Tiefensprung) und mischt die LiDAR-Tiefe an Sprüngen über 3 × 3 Pixel, mit mittlerer Konfidenz dort. Gezählt werden Splats, deren Mitte mehr als 3 cm neben jeder Fläche liegt.

19.12.2026, Linux-Container:

| Lauf | entfernte Tiefenwerte | Splats neben einer Fläche | PSNR |
| --- | ---: | ---: | ---: |
| Schrank, exakte Tiefe | 0 | 0 | 24,05 dB |
| gemischte Kanten, Filter aus | 0 | 1902 | 24,13 dB |
| Filter Anteil 0,2, Konfidenz-Regel an | 11 011 | 308 | 24,03 dB |
| Filter Anteil 0,2, Konfidenz-Regel aus | 10 388 | 280 | 24,08 dB |
| Filter Anteil 0,1, Konfidenz-Regel an | 12 443 | 239 | 24,01 dB |
| **Filter Anteil 0,1, Konfidenz-Regel aus (Standard)** | 12 396 | 236 | 24,03 dB |
| Filter Sprung 2 % | 27 595 | 265 | 24,04 dB |

Die PSNR reagiert kaum auf Floater, weil sie nur wenige Pixel betreffen; die Zählung ist das Maß. Ohne gemischte Kanten entfernt der Filter nichts (24,68 dB wie zuvor).

Hinweis: Nach Änderungen an Standardwerten in `LiveSplatCore` kann der Release-Build des Bench alte Werte behalten (über Modulgrenzen eingebettet). Dann `touch Sources/livesplat-bench/main.swift` und neu bauen.

### Echte Scans und Posen-Korrektur (E61)

```bash
swift run -c release livesplat-bench instant --dataset ~/Downloads/<scan>                    # mit Posen-Prüfung
swift run -c release livesplat-bench instant --dataset ~/Downloads/<scan> --refine-poses 1   # mit Korrektur
swift run -c release livesplat-bench instant --drift 3 --refine-poses 1                      # synthetisch, 3 mm Drift je Keyframe
```

Bei echten Scans druckt `instant` zusätzlich die PSNR jeder zurückgehaltenen Ansicht und die Posen-Prüfung: Die LiDAR-Tiefe eines Keyframes wird mit beiden Posen in einen anderen Keyframe gerechnet und mit der dort gemessenen Tiefe verglichen (Median des Abstands). Nachbarn zeigen Sprünge, Wiederbesuche (mindestens 15 Keyframes Abstand, Kameras unter 0,5 m und 25° auseinander) zeigen Drift. Scans werden beim Laden auf die Arbeitsbreite verkleinert (vorher 3,9 GB Spitze bei 115 Keyframes, jetzt 415 MB).

19.12.2026, MacBook Air M4, erste echte Scans (iPhone 16 Pro, Raum, Kantenfilter an):

| Scan | Keyframes | Weg | PSNR | Freiraum gesenkt | Nachbarn Median / Max | Wiederbesuche Median / Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026-12-19_09-01 | 52 | 0,57 m | 21,86 dB | 51 725 | 0,3 / 1,2 cm | 2,7 / 3,2 cm |
| 2026-12-19_10-43 | 115 | 2,94 m | 14,52 dB | 499 182 | 0,8 / 4,4 cm | 6,9 / 23,7 cm |

Kantenfilter aus beim ersten Scan: 21,86 dB, gleich. Beim zweiten Scan sind die schlechtesten Ansichten genau die, deren Wiederbesuche am weitesten abweichen (Keyframe 71 gegen 39: 23,7 cm, PSNR 11,6 dB).

Synthetischer Raum, Linux-Container (Drift: je Keyframe 3 mm seitlich, 1,5 mm vor, 0,15° Gier):

| Lauf | Posenfehler | PSNR | Freiraum gesenkt / entfernt | Zeit Korrektur |
| --- | ---: | ---: | ---: | ---: |
| exakte Posen | 0 | 24,68 dB | 0 / 0 | – |
| exakt, Korrektur an | 0,01 cm | 24,68 dB | 0 / 0 | 0,4 s |
| Drift 3 mm | 19,67 cm | 19,73 dB | 18 327 / 2789 | – |
| Drift 3 mm, Korrektur an (2 Schleifen) | 11,48 cm | 23,03 dB | 477 / 63 | 0,2 s |
| 300 Keyframes, Drift 1 mm, Korrektur an (141 Schleifen) | 16,48 → 2,91 cm | 24,80 dB | | 3,0 s |

Einstellungen vergleichen: `--pose-sweep 1` bewertet 18 Kombinationen nur mit der Posen-Prüfung (schnell), `--pose-sweep 2` sechs Kombinationen zusätzlich mit der PSNR der Instant-Splats. Die Posen-Prüfung allein ist verzerrt: Sie misst an fast denselben Paaren, an denen auch die Schleifen hängen, und belohnt lockere Nachbar-Gewichte, die die Szene dazwischen verbiegen. Synthetisch, 300 Keyframes, Drift 1 mm (`--pose-sweep 2`):

| Einstellung | Wiederbesuche Median / Max | PSNR | Freiraum gesenkt |
| --- | ---: | ---: | ---: |
| ARKit, ohne Korrektur | 2,5 / 3,9 cm | 20,12 dB | 26 527 |
| **0,5 cm / 0,17°, Gate 3, robust (Standard)** | 0,4 / 0,9 cm | **24,81 dB** | 0 |
| 0,5 cm / 0,17°, Gate 10, robust | 0,4 / 0,9 cm | 22,80 dB | 0 |
| 1 cm / 0,5°, Gate 5, robust | 0,3 / 0,8 cm | 22,12 dB | 190 |
| 2 cm / 1°, Gate 3, ohne | 0,2 / 0,8 cm | 21,83 dB | 1219 |

Echter Scan 2026-12-19_10-43 mit `--pose-sweep 1`: Standard 2,4 / 8,2 cm (23 von 60 Wiederbesuchen über 3 cm), 1 cm / 0,5° mit Gate 5 und robust 1,1 / 2,3 cm (0 über 3 cm); PSNR mit Standard 16,67 dB (ohne Korrektur 14,52 dB). `--pose-sweep 2` an beiden echten Scans (20.12.2026, MacBook Air M4):

| Einstellung | 10-43: Wiederbesuche | 10-43: PSNR | 09-01: Wiederbesuche | 09-01: PSNR |
| --- | ---: | ---: | ---: | ---: |
| ARKit, ohne Korrektur | 6,9 / 23,7 cm | 14,52 dB | 2,7 / 3,2 cm | 21,86 dB |
| 0,5 cm / 0,17°, Gate 3, robust | 2,4 / 8,1 cm | 16,68 dB | 0,4 / 1,5 cm | 22,51 dB |
| **0,5 cm / 0,17°, Gate 10, robust (neuer Standard)** | 1,7 / 4,5 cm | 17,26 dB | 0,4 / 1,5 cm | 22,42 dB |
| 1 cm / 0,5°, Gate 5, robust | 1,1 / 2,3 cm | 17,55 dB | 0,4 / 1,6 cm | 22,19 dB |
| 1 cm / 0,5°, Gate 10, robust | 1,0 / 2,7 cm | 17,53 dB | 0,3 / 1,6 cm | 22,12 dB |
| 2 cm / 1°, Gate 3, ohne | 0,8 / 4,8 cm | 17,50 dB | 0,3 / 1,5 cm | 21,04 dB |

Gate 3 verwirft beim langen Scan 18 von 65 Schleifen, die meisten davon echte. Gate 10 hilft dem langen Scan (+0,58 dB) und kostet den kurzen kaum (−0,09 dB); lockerere Nachbar-Gewichte helfen dem langen etwas mehr, kosten aber den kurzen und den synthetischen Raum. Gewählt an zwei Scans, der dritte (2026-12-20_23-29) dient als Prüfung.

Prüfung am dritten Scan 2026-12-20_23-29 (98 Keyframes, 4,95 m in 92 s, Abstand der Keyframes Median 5,3 cm, kaum Wiederbesuche: 8 Schleifen): ohne Korrektur 21,32 dB, Gate 3 21,65 dB, **Gate 10 (Standard) 21,60 dB**, 1 cm / 0,5° 21,30 dB, 2 cm / 1° 20,88 dB. Der Standard schadet ohne Wiederbesuche nicht; lockere Nachbar-Gewichte verlieren wieder.

Vierter Scan 2026-12-20_23-42 (144 Keyframes, 6,44 m in 175 s, Unschärfe Median 1,52 px, viele Überlappungen). ARKit ist hier schon stimmig: Wiederbesuche ohne Korrektur 0,8 / 1,5 cm, trotzdem nur 15,27 dB.

| Einstellung | Schleifen (verworfen) | Wiederbesuche Median / Max | PSNR |
| --- | ---: | ---: | ---: |
| ohne Korrektur | – | 0,8 / 1,5 cm | 15,27 dB |
| 0,5 cm / 0,17°, Gate 3, robust | 57 (72) | 0,4 / 0,8 cm | 16,35 dB |
| **0,5 cm / 0,17°, Gate 10, robust (Standard)** | 98 (31) | 0,4 / 1,1 cm | 16,12 dB |
| 1 cm / 0,5°, Gate 5, robust | 82 (47) | 0,4 / 1,4 cm | 15,66 dB |
| 1 cm / 0,5°, Gate 10, robust | 105 (24) | 0,4 / 1,5 cm | 15,48 dB |
| 2 cm / 1°, Gate 3, ohne | 96 (33) | 0,4 / 2,1 cm | 14,39 dB |

Über alle vier echten Scans liegen Gate 3 und Gate 10 im Mittel gleichauf (19,30 gegen 19,35 dB). Gate 3 gewinnt drei Scans knapp (0,05 bis 0,23 dB), Gate 10 den Scan mit Drift deutlich (0,58 dB). Der Standard bleibt Gate 10. Lockere Nachbar-Gewichte verlieren auch hier. Die niedrige PSNR trotz stimmiger Posen kommt nicht von den Posen. Die Unschärfe ist es kaum: 1,52 px bei 1920 px sind bei den 480 px der Messung unter 0,4 px. Möglich sind das Abendlicht und spiegelnde Flächen wie der Fernseher; gemessen ist das noch nicht.

Bei einem Kreis mit nur einem Schleifenschluss bleibt ein Teil der Drift unsichtbar (sie dreht sich mit der Kamera und hebt sich über den Kreis teilweise auf); die Szene wird trotzdem in sich stimmig, das zeigen PSNR und Freiraum. Dichter Gleichungslöser vorher 16,3 s für 300 Keyframes, mit Hüllen-Cholesky 3,0 s.

### Feinschliff und Brush auf dem Mac

```bash
swift run -c release livesplat-bench refine --dataset ~/Downloads/<scan> --seconds 300 --preview ~/Desktop/vergleich.png
swift run -c release livesplat-bench poses --dataset ~/Downloads/<scan>
```

`refine` ist der Feinschliff der App (E60, E61) auf dem Mac: Posen-Korrektur, Splats in der Arbeitsbreite neu setzen, Training auf der GPU nach dem Selbsttest (sonst CPU bei 480 px). Ergebnis in `<scan>/trained_splats.ply`, mit `--preview` ein Keyframe neben dem Ergebnis (`--view <n>` wählt ihn). Gleichzeitig der erste Lauf der Metal-Trainingskernels auf echter Hardware: die Zeile „Rechner“ zeigt, ob der Selbsttest bestanden ist.

`poses` schreibt nur die korrigierten Posen in `<scan>/transforms.json` (ARKits Werte bleiben als `arkit_transform_matrix`; jeder Lauf startet wieder von ihnen). Danach kann ein Desktop-Trainer wie Brush den Scan-Ordner direkt als Nerfstudio-Datensatz lesen.

Erster Lauf auf dem MacBook Air M4 (Scan 2026-12-20_23-42, 300 s): Selbsttest bestanden, Training auf der GPU. Die Posen-Korrektur fand 98 Schleifen und verschob die Kameras um bis zu 19,0 cm; weil die erste Pose fest bleibt, kann dabei auch der ganze Weg leicht mitdrehen. Neu gesetzt bei 960 px in 51 s. Danach 1985 Schritte, etwa 6,6 je Sekunde. Splats 665 749 → 662 818, Spitzenspeicher 1522 MB. Ohne Autorelease-Pool um jeden Command-Buffer wuchs der Speicher je Schritt, bis macOS den Lauf beendete.

Ergebnis im Viewer: Die Dopplungen sind weg, Fernseher, Kommode und Bodenkante liegen im Vergleichsbild deckungsgleich. Das Modell ist aber weich, auch in einer Trainingsansicht; dazu kommen weißer Nebel und Schlieren am Boden. Grund ist zu wenig Training: 2000 Schritte mit 16 Ausschnitten von 128 px entsprechen etwa 760 ganzen Bildern, Desktop-Trainer rechnen etwa 30 000. Außerdem verdichtet der GPU-Trainer noch nicht (`densifyEvery` gibt es nur auf der CPU). Nächste Messung: 1200 s.

1200 s: 8548 Schritte, Splats 665 749 → 608 567, Spitzenspeicher 1522 MB. Das Vergleichsbild sieht fast gleich aus wie nach 300 s: weiterhin weich, Nebel vor der Wand, Kranz als Brei. Die Ausdehnung der Splats wuchs von 9,9 × 3,9 × 7,5 m auf 10,7 × 5,8 × 8,6 m. Viermal so viel Training bringt also sichtbar fast nichts, obwohl jede Trainingsansicht rechnerisch etwa 22-mal durchlaufen wurde. Das spricht gegen „zu wenig Zeit“ und für ein Problem im GPU-Training selbst. `refine` misst deshalb jetzt die PSNR jeder achten Trainingsansicht vor und nach dem Training (480 px, CPU). Das Vergleichsbild zeigt drei Felder: Foto, vor Training, nach Training.

## Trainer (M4)

`livesplat-bench train` startet von den Instant-Splats (gleiche Aufteilung wie `instant`, jedes 8. Bild zurückgehalten) und trainiert mit der CPU-Referenz. Alle `--eval-every` Schritte werden PSNR und SSIM auf den zurückgehaltenen Ansichten gemessen; die Zeit dafür zählt nicht zur Trainingszeit.

```bash
# Kachel-Batches (T5, Standard: 16 × 64² px je Schritt), Vergleich mit einem Vollbild je Schritt
swift run -c release livesplat-bench train --steps 1500 --eval-every 250 --compare full
# Varianten
swift run -c release livesplat-bench train --patches 0            # nur Vollbilder
swift run -c release livesplat-bench train --flatness 10 --out results/trained.ply
swift run -c release livesplat-bench train --dataset data/<scan> --seconds 120
```

Referenz vom 18.12.2026 (Linux-Container, x86, 4 Kerne, Release, CPU, 4 Threads), synthetischer Raum, 105 Trainings- und 15 Testansichten, 480 × 360, Start 54 913 Instant-Splats:

| Schritt | Kachel-Batches: Zeit | PSNR | SSIM | Vollbilder: Zeit | PSNR | SSIM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 s | 24,68 dB | 0,8170 | 0 s | 24,68 dB | 0,8170 |
| 250 | 30 s | 30,43 dB | 0,8629 | 101 s | 31,98 dB | 0,8715 |
| 500 | 61 s | 31,87 dB | 0,8710 | 207 s | 33,14 dB | 0,8775 |
| 750 | 93 s | 32,51 dB | 0,8749 | 320 s | 33,83 dB | 0,8806 |
| 1000 | 124 s | 33,03 dB | 0,8774 | 431 s | 34,23 dB | 0,8822 |
| 1500 | 192 s | 33,57 dB | 0,8799 | 659 s | 34,66 dB | 0,8838 |

Bei gleicher Zeit liegen die Kachel-Batches vorn (E38). Flachheits-Gewicht 0, 1, 10, 100: PSNR gleich, Gewicht 100 macht die Scheiben dünner (E39).

Für die M4-Abnahme auf dem Mac: msplat mit 7000 Schritten auf demselben Datensatz laufen lassen (PSNR, Zeit), dann den Metal-Trainer (`MetalSplatTrainer`) mit derselben Aufteilung. Die macOS-Tests `MetalTrainerTests` müssen vorher grün sein.

## Beschleuniger (M5)

Alle Messungen synthetischer Raum, CPU, 4 Threads, Start aus den Instant-Splats (24,68 dB), PSNR auf den 15 zurückgehaltenen Ansichten.

```bash
# Farb-Löser (T3) gegen Adam nur auf der Grundfarbe, Geometrie fest
swift run -c release livesplat-bench colors --passes 5 --omega 1.5
# Training mit Farb-Löser vorab, Fehlerwahl (T4), Auflösungsstufen (T8)
swift run -c release livesplat-bench train --color-passes 2
swift run -c release livesplat-bench train --error-sampling 0      # gleichverteilt (M4)
swift run -c release livesplat-bench train --coarse-steps 300 --coarse-factor 2
# Posen und Belichtung (T7) auf gestörten Trainingsdaten
swift run -c release livesplat-bench train --pose-noise 0.01 --angle-noise 0.3 --exposure-noise 0.1 --optimize poses,exposure
```

Die Störung (`--pose-noise` in m, `--angle-noise` in Grad, `--exposure-noise` als relative Verstärkung je Bild) trifft nur die Trainingsansichten außer Bild 0, vor den Instant-Splats. Die Testansichten bleiben exakt. Die Ausgabe nennt den Posenfehler vor und nach dem Training.

| Trick | Variante | Ergebnis |
| --- | --- | --- |
| T3 Farb-Löser | 1 / 2 / 3 Durchgänge, ω 1,5 | 26,68 / 27,19 / 27,32 dB nach 7 / 14 / 21 s |
| T3 Vergleich | Adam nur Grundfarbe, lr 0,025, 35 s | 26,73 dB |
| T3 vor dem Training | 2 Durchgänge, dann 500 Schritte | 31,73 dB (ohne: 31,87 dB) |
| T4 Fehlerwahl | Anteil 0 / 0,5 / 1,0, 1000 Schritte | 33,03 / 33,41 / 33,59 dB (124 / 133 / 132 s) |
| T8 Stufen | 0 / 300 / 600 grobe Schritte, 1000 Schritte | 33,59 / 33,75 / 33,72 dB (132 / 142 / 152 s) |
| T7 gestörte Posen | ohne / ab Schritt 0 / ab 300 / ab 500, 1000 Schritte | 26,40 / 28,39 / 28,70 / 28,67 dB (Instant-Splats 21,26 dB) |
| T7 exakte Posen | ohne / ab Schritt 0 / ab 300 / ab 500 | 33,59 / 31,92 / 33,34 / 33,46 dB |
| T7 ab Schritt 0, exakt | nur Belichtung / nur Posen | 33,29 / 32,20 dB |
| T7 gestört, ab Schritt 0 | Lernrate Pose/Belichtung 3·10⁻⁵/10⁻³, 3·10⁻⁴/3·10⁻³, 10⁻³/10⁻² | 28,15 / 26,88 / 25,63 dB |

Gleichverteilt erreicht das Training 33,57 dB erst nach 1500 Schritten (192 s): T4 spart rund 31 % Zeit (E41). T3 hilft für Farben ohne Training (Live-Phase), nicht vor dem vollen Training (E40). T8 ist auf der CPU bei gleicher Zeit neutral (E42). T7 hilft bei gestörten Posen deutlich und kostet bei exakten wenig, wenn es erst nach 500 Schritten einsetzt (E43).

### Arbeitsbreite des Feinschliffs (E60)

```bash
swift run -c release livesplat-bench train --width 480 --eval-width 960
swift run -c release livesplat-bench train --width 960 --patch-size 128 --eval-width 960
```

`--width` legt die Breite der Instant-Splats und des Trainings fest, `--eval-width` die Breite, in der die zurückgehaltenen Ansichten bewertet werden (Szene dafür in der größeren Breite gerendert). 19.12.2026, Linux-Container, 4 Threads, Bewertung in 960 px:

| Breite | Ausschnitte | Start (Splats) | 500 Schritte | 1000 Schritte | 2000 Schritte |
| --- | --- | --- | --- | --- | --- |
| 480 px | 16 × 64² | 24,72 dB (54 901) | 32,41 dB (83 s) | 33,41 dB (165 s) | 33,95 dB (343 s) |
| 960 px | 16 × 64² | 26,77 dB (123 479) | 31,75 dB (146 s) | 32,93 dB (297 s) | 33,73 dB (609 s) |
| **960 px** | **16 × 128²** | 26,77 dB (123 479) | 33,78 dB (217 s) | **34,91 dB (439 s)** | – |
| 960 px, Grundkachel 32 px | 16 × 64² | 25,23 dB (124 353) | 31,08 dB | 32,68 dB | – |

Mit gleich großen Ausschnitten sieht ein Schritt bei 960 px nur ein Viertel der Szene, darum lernt er langsamer. Mit mitwachsenden Ausschnitten ist 960 px bei gleicher Zeit etwa 0,5 dB besser, und 480 px flacht ab.

19.12.2026, T4 vollständig und T6 (1000 Schritte, Basis 33,59 dB, 203 ms je Schritt):

```bash
swift run -c release livesplat-bench train --densify-every 100
swift run -c release livesplat-bench train --freeze-after 20
swift run -c release livesplat-bench train --luma 2
```

| Trick | Variante | Ergebnis |
| --- | --- | --- |
| T4 Verdichten | alle 100 Schritte, Fehler > 0,12 | 33,58 dB, 202 ms je Schritt, 87 neue Splats |
| T4 Einfrieren | nach 20 Messungen, unter 5 % | 33,57 dB, 212 ms je Schritt, 51 Splats eingefroren |
| T6 YCbCr-Verlust | Helligkeit ×2 / ×4 | 33,60 / 33,36 dB (RGB 33,59 dB) |

Der synthetische Raum hat keine Löcher, deshalb findet die Verdichtung kaum Stellen (E53).

## Export (M8)

```bash
cd Bench && swift run -c release livesplat-bench export                       # Instant-Splats des synthetischen Raums
cd Bench && swift run -c release livesplat-bench export --splats 1000000 --budget 500000
cd Bench && swift run -c release livesplat-bench export --file <scan>/trained_splats.ply --out results/export
```

Misst Ausrichtung (Boden auf Y = 0, Wände achsparallel), Ausdünnen und je Format Schreiben, Lesen und Größe. Jede Datei wird zurückgelesen.

18.12.2026, Linux-Container (x86, ohne GPU), Release:

| Eingabe | Format | Schreiben | Lesen | Größe | Byte/Splat |
| --- | --- | ---: | ---: | ---: | ---: |
| Instant-Splats synthetischer Raum (54 913) | .ply | < 0,01 s | < 0,01 s | 3,7 MB | 68,0 |
| | .spz | 0,04 s | 0,01 s | 0,5 MB | 9,5 |
| | .glb | 0,01 s | < 0,01 s | 4,0 MB | 72,0 |
| 1 Mio. zufällige Splats, ausgedünnt auf 500 000 | .ply | 0,05 s | 0,05 s | 34,0 MB | 68,0 |
| | .spz | 0,43 s | 0,14 s | 10,0 MB | 20,0 |
| | .glb | 0,09 s | 0,04 s | 36,0 MB | 72,0 |

Ausrichtung für 1 Mio. Splats: Schätzen 456 ms, Anwenden 27 ms, Ausdünnen 238 ms. Zufällige Splats sind der ungünstige Fall für die Kompression; echte Scans liegen näher an den Instant-Splats. **Offen:** Messung auf dem iPhone, Öffnen in SuperSplat und auf der Quest 3.

## Messen (M8)

```bash
cd Bench && swift run -c release livesplat-bench pick                     # 200 Punkte auf dem synthetischen Raum
cd Bench && swift run -c release livesplat-bench pick --padding 950000 --picks 50   # Zeit bei 1 Mio. Splats
```

Tippt zufällige Pixel der Testansichten an und vergleicht den Abstand des Treffers mit der wahren Fläche des Raums.

18.12.2026, Linux-Container, Release:

| Splats | Antippen | ohne Treffer | Fehler Median | Fehler 95 % | Zeit Median | Zeit max |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 54 913 | 200 | 0 | < 0,1 mm | 0,1 mm | 0,4 ms | 1,9 ms |
| 1 004 913 | 50 | 0 | < 0,1 mm | 0,1 mm | 13,4 ms | 13,9 ms |

Der synthetische Raum hat exakte Tiefe, die Zahlen zeigen nur, dass der Treffer selbst nichts verfälscht. Die Genauigkeit echter Scans hängt an LiDAR und Posen und wird mit dem Kontrollmaß an einer Referenzstrecke gemessen (Abnahme M8: unter 1 %).

## Live-Training (M6)

```bash
cd Bench && swift run -c release livesplat-bench live --shares 0.2,0.4,1
```

Simuliert einen Scan: Keyframes des synthetischen Raums kommen in Echtzeit (4 pro Sekunde), das Training läuft in Scheiben dazwischen und nimmt höchstens den angegebenen Anteil der Zeit (`LiveTrainingBudget`). Gemessen wird die PSNR der Testansichten direkt am Scanende.

18.12.2026, Linux-Container (4 Kerne, CPU-Trainer mit 2 Threads, 4 Ausschnitte zu 64 px je Schritt):

| Lauf | Scandauer | Keyframes | übersprungen | Schritte | Splats | PSNR | SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ohne Training | 26,1 s | 105 | 0 | 0 | 54 913 | 24,68 dB | 0,8170 |
| live, Anteil 20 % | 26,1 s | 105 | 0 | 173 | 51 122 | 27,32 dB | 0,8424 |
| live, Anteil 40 % | 26,1 s | 105 | 0 | 318 | 49 959 | 28,99 dB | 0,8531 |
| live, Anteil 100 % | 26,2 s | 105 | 0 | 681 | 48 718 | 30,71 dB | 0,8636 |

Mit Training entfernt die Freiraum-Prüfung mehr Splats, weil trainierte Splats genauer liegen. **Offen:** dieselbe Messung auf dem iPhone während eines echten Scans, dazu Bildrate der Vorschau und Thermik-Status; danach über den Standard und die GPU-Fassung entscheiden.

Farb-Löser für neue Splats (`--colors 0,1,2`, 19.12.2026):

| Lauf | ms je Keyframe | übersprungen | PSNR |
| --- | ---: | ---: | ---: |
| ohne | 88 | 0 | 24,68 dB |
| Training 40 % | 88 | 0 | 28,20 dB |
| Löser 1 Durchgang | 369 | 33 | 25,35 dB |
| Löser 1 Durchgang + Training | 387 | 41 | 26,10 dB |
| Löser 2 Durchgänge | 617 | 61 | 25,76 dB |

Auf der CPU kostet der Löser mehr Keyframes, als er an Farbe gewinnt; Standard aus (E51).
