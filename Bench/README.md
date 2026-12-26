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

## Start-Splats (M3)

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

Die Tiefe ist im synthetischen Raum exakt; echte LiDAR-Daten haben Rauschen und Lücken. Seit E65 sind diese Splats nur noch der Start des Trainings, während des Scans werden keine mehr gesetzt.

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

## Ausrichten und Trainieren (E63, E64, E65)

`refine` macht auf dem Mac genau das, was die App nach dem Scan macht: Kameraposen aus den Bildern bestimmen, Splats auf die LiDAR-Flächen setzen, auf der GPU trainieren. Ergebnis in `<scan>/trained_splats.ply`, Zahlen in `refinement.json`.

```bash
# wie in der App, 5 Minuten, mit Vergleichsbild (oben Foto, unten Splats)
swift run -c release livesplat-bench refine --dataset ~/Downloads/<scan> --seconds 300 --preview ~/Desktop/vergleich.png
# messen: jedes 8. Bild bleibt draußen und wird am Ende bewertet
swift run -c release livesplat-bench refine --dataset ~/Downloads/<scan> --seconds 300 --holdout 8 --eval-width 960
# Einstellungen vergleichen, feste Schrittzahl
swift run -c release livesplat-bench refine --dataset ~/Downloads/<scan> --steps 1000 --holdout 8 --set scale=0.01,opacity=0.05
# nur die Posen, z. B. vor dem Training mit Brush
swift run -c release livesplat-bench align --dataset ~/Downloads/<scan>
```

`align` schreibt die Posen in `transforms.json`; ARKits Werte bleiben als `arkit_transform_matrix`, jeder Lauf startet wieder von ihnen.

**Messdaten und Rechner.** Zwei Räume aus ARKitScenes (iPad Pro mit LiDAR, 185 Keyframes, Aufnahme wie in der App). Linux-Container mit 4 Kernen, die Metal-Kernels dafür als C++ übersetzt. Bildqualität und Speicher sind damit aussagekräftig, die Zeiten nicht. „Nie gesehen“ heißt: jedes 8. Bild fehlt im Training.

### Kameraposen

Das war der Hauptfehler der alten Fassung. ARKits Posen liegen in echten Räumen mehrere Pixel daneben, beim Wiederkommen an dieselbe Stelle bis 17 px. Daraus kann kein Training ein scharfes Bild machen; es kamen Dopplungen und Brei heraus. Abstand gleicher Bildpunkte bei 960 px Breite, Median:

| Raum | ARKit | nach `align` | Zeit (4 Kerne) |
| --- | ---: | ---: | ---: |
| 45260920 | 2,56 px | 0,44 px | 23–28 s |
| 41069021 | 2,38 px | 0,53 px | 23–28 s |

Unabhängig nachgemessen mit SIFT-Merkmalen (OpenCV, nicht Teil des Projekts): Nachbarbilder 2,14–3,23 px → 0,70–0,74 px, Wiederbesuche 7,7–16,8 px → 2,3 px.

Wirkung auf das Ergebnis, sonst gleiches Training (480 px, 1200 Schritte, Raum 45260920, nie gesehene Bilder):

| Posen | PSNR / SSIM | schlechtestes Bild |
| --- | ---: | ---: |
| ARKit | 22,04 dB / 0,779 | 17,21 dB |
| ausgerichtet | 23,80 dB / 0,861 | 17,90 dB |

### Trainingseinstellungen

Die Schrittweiten aus der 3DGS-Arbeit sind für 30 000 Schritte gemacht. Ein iPhone schafft in fünf Minuten geschätzt ein- bis dreitausend, das Modell blieb damit deutlich unterangepasst. Gemessen mit 320 px, 900 Schritten, ausgerichteten Posen, an 26 nie gesehenen Bildern in 480 px (Raum 45260920):

| Einstellung | PSNR / SSIM | schlechtestes Bild |
| --- | ---: | ---: |
| 3DGS-Werte (Position 0,00016, Größe 0,005, Deckkraft 0,04, Farbe 0,005 / 0,00025) | 22,83 dB / 0,818 | – |
| Position 0,001, Größe 0,015, Deckkraft 0,1, Farbe 0,015 / 0,001 | 25,13 dB / 0,873 | – |
| Position 0,002, Größe 0,02, Deckkraft 0,15, Farbe 0,025 / 0,002 | 25,94 dB / 0,886 | 18,68 dB |
| **Position 0,004, Größe 0,03, Deckkraft 0,2, Farbe 0,04 / 0,004 (Standard)** | 26,47 dB / 0,889 | 19,08 dB |
| Position 0,004, Größe 0,05, Deckkraft 0,3, Farbe 0,08 / 0,008 | 26,63 dB / 0,888 | 19,55 dB |

Gegenprobe im zweiten Raum (41069021, gleiche Einstellungen): 3DGS-Werte 23,12 dB / 0,863, dritte Zeile 26,25 / 0,907, Standard 27,35 / 0,910. Darüber steigt die SSIM nicht mehr, darum ist dort Schluss.

Mehr Schritte helfen weiter, ohne dass die nie gesehenen Bilder schlechter werden: 3000 statt 900 Schritte im ersten Raum ergeben 28,32 dB / 0,921 (schlechtestes 20,16 dB), mit den Werten der dritten Zeile 28,00 / 0,920.

**Ganzer Ablauf wie in der App** (Raum 45260920, ARKits Posen, `align`, 960 px, 1000 Schritte, Standardwerte, bewertet bei 960 px): 26,38 dB / 0,891 auf nie gesehenen Bildern, schlechtestes 19,12 dB; 340 044 → 477 868 Splats; Spitzenspeicher 2,2 GB einschließlich Bewertung. Die Ausrichtung brauchte 13 s, Kameras bis 6,6 cm verschoben. Trainingsbilder 26,97 dB, das Modell ist also nicht überangepasst.

Ohne messbaren Gewinn (Unterschied unter 0,15 dB, Basis zweite Zeile mit 25,13 dB): doppelt so viele neue Splats (25,12), ohne Abbau von Deckkraft und Größe (25,09), ohne Nachführen der Kameras (25,13; nach `align` ist dort nichts mehr zu holen). Gewicht der LiDAR-Tiefe 0,2 oder 1 statt 0,5: 22,82 und 22,79 gegen 22,83 dB. Die Verbreiterung feiner Splats am Ende (`--detail-limit`) kostet nichts: 25,94 / 0,886 mit, 25,86 / 0,887 ohne; sie verhindert Nadeln beim Herangehen.

### Nachschärfen (E66)

```bash
swift run -c release livesplat-bench refine --dataset ~/Downloads/<scan> --continue 1 --seconds 300 --preview ~/Desktop/vergleich.png
```

Trainiert ein fertiges Modell weiter. Gemessen im Raum 45260920 (320 px, je Lauf 900 Schritte, 26 nie gesehene Bilder in 480 px):

| Lauf | Schritte zusammen | PSNR / SSIM | schlechtestes Bild |
| --- | ---: | ---: | ---: |
| erster Lauf | 900 | 26,44 dB / 0,889 | 19,08 dB |
| nachgeschärft, Einstieg bei 0,3 des Lernplans | 1800 | 27,47 dB / 0,908 | 19,68 dB |
| **nachgeschärft, Einstieg bei 0,5 (Standard)** | 1800 | 27,59 dB / 0,911 | 19,71 dB |
| nachgeschärft, Einstieg bei 0,7 | 1800 | 27,56 dB / 0,909 | 19,59 dB |
| zum Vergleich: von vorn mit doppelter Zeit | 1800 | 27,76 dB / 0,913 | 19,96 dB |
| zweimal nachgeschärft (0,5) | 2700 | 28,16 dB / 0,917 | 19,95 dB |

Ob das Modell ersetzt wird, entscheidet der Vergleich an zwölf Trainingsfotos. Er zeigt mehr Gewinn, als nie gesehene Bilder bestätigen (2,3 statt 1,2 dB), die Richtung stimmte in allen Läufen.

**Berichtigung.** Bis zum 21.12.2026 stand hier, ARKits Posen seien nach der Korrektur über die LiDAR-Tiefe „deckungsgleich“ und der Rest liege an zu wenig Training. Beides war falsch. Der Abgleich der Tiefe misst nur Flächenabstände, eine Verschiebung entlang einer Wand sieht er nicht. Auch 8548 statt 1985 Schritte brachten darum nichts. Die alten Messreihen (Posen-Graph E61, Kachel-Batches E38, Farb-Löser E40, Live-Training E48) stehen im Branch `backup/2026-12-22-vor-umbau`.

### Verwackelte Fotos und schwebende Splats (E69)

```bash
swift run -c release livesplat-bench score --dataset ~/Downloads/<scan> --file <splats> --eval-width 960
swift run -c release livesplat-bench score --dataset ~/Downloads/<scan> --file <splats> --preview ~/Desktop/vergleich.png --views 3,40,80
```

`refine` und `score` geben drei zusätzliche Werte aus:

- **ruhige Hälfte:** nur die Testbilder mit der geringsten Verwacklung (`livesplat_blur_px`). Ein verwackeltes Foto ist kein fairer Maßstab: Ein scharfes Modell schneidet daran schlechter ab.
- **feine Kanten:** Anteil der feinsten Details eines Fotos, die im Modell an derselben Stelle ankommen. 100 % heißt so scharf wie das Foto. Rauschen und verschobene Details zählen nicht.
- **Schleier:** mittlere Deckkraft der Splats, die mehr als 5 cm + 5 % vor der LiDAR-Fläche hängen.

Ein Schärfemaß allein aus dem Foto taugt nicht zum Gewichten: Es hielt einen ruhigen Holzboden für unscharf und längs verwackelte Stuckleisten für scharf. Benutzt wird deshalb die Schätzung aus Belichtungszeit und Kamerabewegung, die die App ohnehin speichert. Für die ARKitScenes-Räume ist sie aus der Kamerabahn nachgerechnet, mit angenommenen 1/120 s Belichtung.

Alle Läufe 320 px, 900 Schritte, je 26 bzw. 29 nie gesehene Bilder in 480 px; zwei Startwerte zeigen das Rauschen:

| Variante | 45260920 alle | ruhige Hälfte | Schleier | 41069021 alle | ruhige Hälfte | Schleier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bisher | 26,35 dB | 26,52 dB | 0,80 % | 27,19 dB | 27,29 dB | 1,53 % |
| bisher, anderer Startwert | 26,53 | 26,57 | 0,85 | 27,21 | 27,25 | 1,38 |
| verwackelte seltener (1,5 px) | 26,31 | 27,06 | 0,77 | 27,11 | 27,71 | 1,52 |
| verwackelte seltener (0,75 px) | 26,12 | 27,05 | 0,78 | 26,86 | 27,65 | 1,48 |
| verwackelte seltener (3 px) | 26,37 | 26,78 | 0,81 | 27,24 | 27,33 | 1,41 |
| verwackelte schwächer (1,5 px) | 26,27 | 26,91 | 0,65 | 27,13 | 27,47 | 1,09 |
| **seltener (1,5 px) und schwächer (3 px)** | 26,31 | **27,14** | 0,75 | 27,21 | **27,73** | 1,33 |
| Schwebende entfernt bei 60 % | 26,30 | 26,38 | 0,45 | 27,01 | 27,04 | 0,56 |
| **Schwebende entfernt bei 30 und 60 %** | 26,35 | 26,47 | **0,43** | 27,22 | 27,44 | **0,45** |
| … nur wenn über 50 % der Fotos widersprechen | 26,44 | 26,58 | 0,62 | 27,18 | 27,25 | 0,84 |
| **LiDAR-Gewicht am Ende 0,15 statt 0,05** | 26,42 | 26,57 | 0,66 | 27,29 | 27,44 | 1,10 |

Bei der Auflösung der App (45260920, 960 px, 1000 Schritte, bewertet bei 960 px; neu = seltener 1,5 px, Entfernen bei 30 und 60 %, LiDAR-Gewicht 0,15, noch ohne „schwächer“):

| | alle | ruhige Hälfte | feine Kanten (ruhig) | Schleier |
| --- | ---: | ---: | ---: | ---: |
| bisher | 26,36 dB / 0,890 | 26,51 dB / 0,878 | 17 % | 1,09 % |
| neu | 26,00 dB / 0,888 | 26,98 dB / 0,886 | 20 % | 0,48 % |

Die Verbreiterung zu feiner Splats am Ende (`DetailLimit`) kostet keine Schärfe: ohne sie 26,55 statt 26,51 dB, feine Kanten gleich.

**Feiner setzen** (E71; 960 px, 1000 Schritte, bewertet bei 960 px, mit E69):

| Variante | Raum | ruhige Hälfte | feine Kanten | Splats am Ende |
| --- | --- | ---: | ---: | ---: |
| Start 480 px | 45260920 | 26,98 dB | 20 % | 420 298 |
| **Start 960 px** | 45260920 | 27,27 | **24 %** | 909 633 |
| Start 480 px, stärker verdichtet (`growth=0.3,threshold=0.0001`) | 45260920 | 27,30 | 22 % | 596 456 |
| Start 960 px, stärker verdichtet | 45260920 | 27,27 | 24 % | 1 090 974 |
| Start 480 px | 41069021 | 27,23 | 10 % | 368 021 |
| **Start 960 px** | 41069021 | 27,25 | **13 %** | 660 289 |

Schwebende Splats erst **nach** dem Training zu löschen kostet 0,2 bis 0,4 dB, weil die Splats dahinter auf sie abgestimmt sind. Splats zu löschen, die weniger als 3 Kameras sehen, kostet rund 2 dB: Sie sind kein Müll, sondern der Rand des Scans.

### Objekte schärfer (E77)

Zwei Nahaufnahmen aus ARKitScenes, Modus Bauteil: a = Gerät mit Fernbedienungen (34 Fotos, 60 cm), b = Kommode mit Bilderrahmen (32 Fotos, 75 cm). 1920 px, 600 Schritte, jedes 5. Bild nie benutzt, `--align 0`. dB und feine Kanten auf der ruhigen Hälfte der nie gesehenen Bilder:

| Variante | a: dB | a: feine Kanten | a: Splats | b: dB | b: feine Kanten | b: Splats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bisher (960 px, 4 mm) | 33,19 | 24 % | 34 746 | 31,77 | 62 % | 65 456 |
| Start 1920 px | 33,19 | 25 % | 34 936 | 31,66 | 62 % | 65 413 |
| Start 1920 px, 1 mm | 33,16 | 25 % | 65 526 | 31,66 | 65 % | 128 879 |
| dazu `splitScale=0.001` | 33,26 | 29 % | 67 630 | 31,58 | 64 % | 130 249 |
| Start wie bisher, `growth=0.3,threshold=0.0001,splitScale=0.001` | 33,30 | 29 % | 57 236 | 31,62 | 64 % | 108 767 |
| **alles** | 33,34 | **30 %** | 95 297 | 31,51 | **66 %** | 191 752 |

- Fertiger Stand ohne Sonderwerte (Szenen mit Y oben, Ausschnitt an): a 33,32 dB, 32 %, 92 415 Splats, 466 MB; b 31,61 dB, 64 %, 195 544 Splats, 597 MB. Wiederholte Läufe schwanken also um etwa 2 Prozentpunkte. Räume bleiben gleich (45260920, 60 Schritte: 20,56 dB vorher und nachher).
- Die größere Breite allein bringt nichts; gebremst haben die Mindestgröße der Kacheln (4 mm) und die Grenze fürs Teilen (10 mm).
- In b sinkt PSNR leicht, während die Kanten schärfer werden. 600 Schritte sind weniger, als das iPhone in 5 Minuten schaffen soll; dort ist das noch zu messen.

**Bildausschnitt**, Szene a mit einem vorgegebenen kleinen Objekt (`--object`, 22 × 28 × 25 cm), 500 Schritte, bewertet nur am Objekt (`--box`), beide Läufe gleichzeitig:

| Fotos | Fläche | Zeit | nie gesehen | ruhige Hälfte | feine Kanten |
| --- | ---: | ---: | ---: | ---: | ---: |
| ganz (`--crop 0`) | 100 % | 475 s | 32,40 dB | 33,95 dB | 30 % |
| **beschnitten** | 62 % | 390 s | 32,75 dB | 34,07 dB | 30 % |

Mit dem Objekt, das die App selbst findet, bleiben in a 100 % und in b 98 % der Fläche, weil es dort das Foto füllt.

### Farben der Scan-Punkte (E78)

```bash
swift run -c release livesplat-bench coverage --dataset <scan> --file <splats> [--holdout 8] [--cell <mm>] [--detail <mm>]
```

Punkte aus den Trainingsfotos, bewertet auf den ruhigen, nie gesehenen. Feine Kanten je Farbe:

| Szene | Punkte | orange | gelb | grün |
| --- | ---: | ---: | ---: | ---: |
| Raum 45260920 | 136 073 | 18 % | 22 % | 28 % |
| Raum 41069021 | 120 886 | 14 % | 8 % | 11 % |
| Objekt a | 38 660 | 20 % | 23 % | 25 % |
| Objekt b | 62 379 | 50 % | 59 % | 60 % |

- Orange ist in drei von vier Szenen klar schlechter. Gelb liegt nah an Grün, weil die Testfotos etwa aus demselben Abstand kommen wie die Trainingsfotos.
- War das Testfoto mehr als doppelt so nah wie die Trainingsfotos, fallen die feinen Kanten in den Räumen auf 15 und 7 % (sonst 23 bis 32 und 8 bis 14 %). In den Objekt-Szenen zeigt sich das nicht so klar.
- Kosten unter Linux, Punkte packen eingeschlossen: im Raum 4,5 bis 6 ms je Foto, höchstens 28 ms.

### Automatisch aufhören (E81)

`refine --auto 1` rechnet Runden wie die App (`--round-steps`, `--auto-gain`, `--rounds`), `--report <datei>` schreibt den Messbericht (E80). Gewinn je Runde, Bilder zum Vergleich nie im Training (Raum 320 px, 1500 + je 1200 Schritte; Objekt 480 px, 1000 + je 800):

| Runde | Objekt: Fotos | Objekt: nie gesehen | Raum: Fotos | Raum: nie gesehen |
| --- | ---: | ---: | ---: | ---: |
| 1 | | 31,18 dB, 41 % | | 27,34 dB, 28 % |
| 2 | +5,98 | 35,33 dB, 48 % | +1,70 | 28,20 dB, 34 % |
| 3 | +0,56 | 35,35 dB, 49 % | +0,74 | 28,52 dB, 35 % |
| 4 | +0,53 | 35,27 dB, 49 % | +0,54 | 28,69 dB, 36 % |

Die Schwelle von 0,6 dB beendet das Objekt nach Runde 3 und den Raum nach Runde 4. Die Runden der App dauern 4 min; ob sie dort gleich viele Schritte schaffen, zeigt der Messbericht.

### Nutzlose Runden früh beenden (E88)

`refine --auto 1 [--check 0.65] [--check-gain 0]`, `--check 0` schaltet es ab. Vier Runden ohne Abbruch, 23.12.2026, 320 px (Objekte 400 + je 320 Schritte, Räume 800 + je 640), Gewinn gegenüber der Runde davor an einer Stichprobe der Fotos:

| Runde | | Objekt a | Objekt b | Raum 1 | Raum 2 |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 | unterwegs / am Ende | +1,49 / +2,01 | +2,05 / +1,27 | +1,49 / +1,73 | +1,93 / +2,13 |
| 3 | unterwegs / am Ende | +0,92 / +1,02 | **−0,33 / +0,57** | +0,71 / +0,72 | +1,45 / +1,19 |
| 4 | unterwegs / am Ende | **−1,09 / +0,31** | +1,20 / +0,50 | +0,95 / +0,69 | +0,53 / +1,10 |

- Fett: Hier bricht die Regel ab (unterwegs unter 0 dB). Beide Runden hätten am Ende weniger als 0,6 dB gebracht, danach wäre ohnehin Schluss gewesen. Gespart werden je 70 % einer Runde, also 16 % (Objekt a) und 22 % (Objekt b) aller Schritte.
- Der Zwischenwert streut stark, weil kurz davor schwebende Splats entfernt werden. Mit 0,6 dB als Grenze wäre in Raum 2 die vierte Runde weggefallen (+1,10 dB).

### Zwischenstände für den frühen 3D-Blick (E89)

`refine --live <ordner> [--live-every 5]` schreibt, was die App während des Trainings zeigen würde, als `live-<schritt>.ply`; `score` bewertet jede Datei. 23.12.2026, 320 px, jedes 8. Bild nie im Training, Werte dort (PSNR, feine Kanten):

| Durchgänge durch die Fotos | Objekt a (30 Fotos, 400 Schritte) | Raum 1 (185 Fotos, 800 Schritte) |
| --- | ---: | ---: |
| Start-Splats | 20,0 dB, 2 % | 17,9 dB, 5 % |
| 1,0 | | 21,5 dB, 13 % (22 % der Schritte) |
| 1,4 | | 22,9 dB, 26 % (33 %) |
| 2,0 | | 24,1 dB, 38 % (46 %) |
| 3,4 | 28,0 dB, 16 % (26 % der Schritte) | |
| 6,6 | 30,1 dB, 44 % (50 %) | |
| fertig | 31,4 dB, 46 % | 26,2 dB, 47 % |

- Die Ansicht wird mit jedem Stand besser, kein Rückschritt innerhalb der ersten Runde.
- Der Raum sieht nach einem Durchgang noch zerrupft aus, nach zwei sind Stühle, Dielen und Tisch klar. Daher kommt der erste Blick erst dann (höchstens 2 min).
- Zwischenstände haben die Verbreiterung feiner Splats (`DetailLimit`) noch nicht. Aus der Nähe können Nadeln zu sehen sein, die im fertigen Modell fehlen.
- Verpacken von 300 000 Splats: 0,15 s auf einem Kern dieses Rechners, jetzt auf alle Kerne verteilt. Wie oft auf dem iPhone ein neuer Stand kommt, ist nicht gemessen.

### Fotodetails (E92)

`score --photos 1` bewertet dasselbe Modell mit und ohne die Reste der Fotos, auf nie gesehenen, ruhigen Bildern (PSNR / SSIM, feine Kanten). 25.12.2026:

| Training | nur Splats | mit Fotodetails |
| --- | ---: | ---: |
| Objekt a, 100 von 400 Schritten, 320 px | 30,21 / 0,953, 35 % | **36,47 / 0,978, 59 %** |
| dasselbe, bewertet bei 960 px | 29,37 / 0,937, 5 % | **35,05 / 0,965, 38 %** |
| Raum 1, 200 von 800 Schritten | 22,84 / 0,818, 25 % | **26,39 / 0,905, 51 %** |
| Raum 1, 400 Schritte | 24,70 / 0,870, 38 % | **27,13 / 0,918, 57 %** |
| Raum 1, 800 Schritte | 26,42 / 0,903, 47 % | **28,23 / 0,930, 62 %** |
| Raum 1, 800 Schritte, bewertet bei 960 px (3 Bilder) | 21,92 / 0,760, 3 % | **26,90 / 0,901, 36 %** |

- Ein Viertel des Trainings mit Fotodetails liegt gleichauf mit dem ganzen ohne. Räume sind mit nur 6 Bildern bewertet.
- Die Testbilder liegen zwischen den Trainingsfotos. Abseits der Aufnahmeorte ist der Gewinn kleiner und nicht gemessen.
- Unruhe beim Bewegen: mittlere Änderung von Bild zu Bild 1,17 (nur Splats) und 1,54 von 255 (Fotodetails). Hart umgeschaltete Fotos sprangen auf bis zu 1,87, übergeblendet sind es höchstens 1,58.
- Shader und CPU-Referenz stimmen überein. GPU-Zeit auf dem iPhone nicht gemessen.

### Weiterrechnen im Hintergrund (E94)

320 px, bewertet bei 480 px auf nie gesehenen, ruhigen Bildern. 25.12.2026:

| | Objekt a | Raum 1 |
| --- | ---: | ---: |
| nach dem kurzen Lauf (100 / 200 Schritte) | 29,92 dB | 23,27 dB, 17 % |
| danach **einmal** weiter (300 / 600) | **35,53 dB, 34 %** | **27,24 dB, 35 %** |
| danach zweimal (je 150) | 35,44 dB, 34 % | |
| danach dreimal (je 100 / 200) | 35,03 dB, 35 % | 27,00 dB, 35 % |
| gleich viele Schritte am Stück (400 / 800) | 33,67 dB | 27,11 dB, 34 % |

Früher oder später im Lernplan wieder einzusteigen (`continueFrom` 0,25 oder 0,05 statt 0,5) bringt nichts (35,32 und 35,16 dB).

### Speicher beim Weitertrainieren (E97)

Raum 45260920, 975 149 Splats, 185 Fotos bei 960 px, Metal-Kernels als C++. 26.12.2026:

| | Spitzenspeicher |
| --- | ---: |
| vorher | 1665 MB |
| jetzt, alle Fotos (ohne die halb großen, die nur am Anfang des Lernplans gebraucht werden) | 1500 MB |
| jetzt, gut die Hälfte der Fotos (`--photo-memory 260`) | **1285 MB** |

Das stückweise Schreiben der Datei spart dazu rund 500 Byte je Splat (gerechnet).

Weniger Fotos schaden bis etwa 30 % nicht (je 250 Schritte nach 200, 320 px, bewertet bei 480 px):

| | nie gesehene Bilder | ruhige Hälfte |
| --- | ---: | ---: |
| alle 185 Fotos | 25,02 dB / 0,881 | 25,66 dB / 0,875, 27 % |
| 92 Fotos | 25,10 dB / 0,882 | 25,90 dB / 0,880, 29 % |
| 54 Fotos (Untergrenze der App) | 25,07 dB / 0,877 | 25,78 dB / 0,874, 29 % |
| 37 Fotos | 24,86 dB / 0,873 | 25,37 dB / 0,866, 27 % |

Bei viel längerem Training kann der Abstand größer werden; das ist nicht gemessen.

**Nachgemessen (E99).** Derselbe Raum, alle Fotos bei 960 px, 6 Schritte. Splats vor den Fotos laden und Arbeitspuffer vor dem Teilen zurückgeben: Spitze **1392 MB** statt 1534 MB. Der Plan rechnet dafür mit rund 1430 MB. Gemessen je Schritt: höchstens 0,8 Mio. Paare aus Splat und Kachel (je 20 Byte), nicht die vorher angesetzten 200 MB.

### Einrastende Messpunkte (E95)

- **Gerechneter Quader** auf einem Tisch, 600 Versuche mit 5 pt Zittern aus 0,5 bis 1,5 m. Abstand zur wahren Stelle, Mitte (90 %):

| Rauschen, Weichzeichnung | Kanten | Ecken | Flächen |
| --- | ---: | ---: | ---: |
| ohne | 0,1 (0,6) mm | 0,3 (2,0) mm | 0 mm |
| 2 mm, 1 px | 0,7 (2,4) mm | 1,6 (4,0) mm | 0,2 mm |
| 4 mm, 1,5 px | 1,3 (4,3) mm | 3,2 (7,7) mm | 0,3 mm |

- **Echter Raum** (41069021, 960 px, im Mittel 1,54 m weg, 124 Kanten aus dem Laserscan), 50 / 68 / 90 %: mit Lupe (2 pt Zittern) 1,5 / 2,8 / 8,5 mm statt 2,5 / 4,0 / 7,4 mm ohne Einrasten; nur getippt (5 pt) 2,4 / 6,8 / 20,2 statt 6,3 / 10,1 / 18,4 mm. Zweimal gesetzt liegen die Punkte 3,7 statt 7,3 mm auseinander (Mitte). Aus der Tiefe allein, ohne die Linien im Bild, kein Gewinn.
- **Strecken gegen den Laserscan** (`tolerance --snap 1`, 68 / 95 %): 5 bis 20 cm 9 / 26 → 7 / 19 mm und 7 / 25 → 4 / 15 mm, 0,5 bis 1 m 15 / 41 → 13 / 36 mm und 14 / 35 → 12 / 27 mm. In der Toleranz liegen 83 statt 88 % und 90 statt 95 %.
- Ein Aufruf dauert 3 bis 5 ms auf einem Kern, dazu ein kleines Bild auf der GPU.

### Vor dem Training: Abgleich und Setzen (E96)

Raum 45260920 mit 211 Fotos, 4 Kerne, Tiefe auf der CPU verdichtet (auf dem iPhone macht das die GPU). 26.12.2026:

| | vorher | jetzt |
| --- | ---: | ---: |
| Start-Splats setzen | 74,1 s | **26,1 s** |
| davon Splats einpassen, je Foto (24 Fotos) | 60 ms | 21 ms |
| Abgleich der Kameras | 17,4 s | 10,8 s |
| Abgleich mit Merkmalen vom Scannen (`align --prepared 1`) | | **7,4 s** |

- Die Start-Splats sind Bit für Bit dieselben, ebenso der Abgleich ohne Vorarbeit.
- Mit Vorarbeit: 0,43 statt 0,44 px und 0,53 statt 0,53 px Restfehler in zwei Räumen, 211 von 211 und 226 von 230 Bildern gebunden (vorher 211 und 224). Die Größe der Merkmale wird nach den ersten 8 Fotos festgelegt und liegt dann bis zu 1,4-fach neben der, die der ganze Scan ergäbe; von der halben bis zur 1,7-fachen Größe bleibt der Restfehler zwischen 0,42 und 0,45 px (Raum 1) und 0,51 und 0,54 px (Raum 2).
- Vorarbeit je Foto rund 55 ms auf einem Kern, ohne die Suche nach Personen; deren Zeit ist nur auf Apple-Geräten messbar. Wie viele Fotos beim Scannen fertig wurden, steht im Messbericht.

### Fallende Splats (E90)

Unter Linux mit dem als C++ übersetzten Shader gezeichnet (Raum mit 909 633 und Objekt mit 104 934 Splats). `SplatEntrance.state` und `entranceState` im Shader stimmen bei 20 000 zufälligen Werten auf 0,0000012 überein. Während des Falls höchstens so viele Schichten je Pixel wie am Ende (Raum nach 0,4 / 0,8 / 1,1 / 1,4 s: 0, 33, 60, 62, danach 62; am 25.12.2026 mit richtiger Fallrichtung wiederholt, die ARKitScenes-Räume haben Z statt Y oben), es sollte also nicht langsamer sein als das ruhende Modell. Auf dem iPhone nicht gemessen.

### Schneller rechnen: was nichts gebracht hat (E87)

Drei Ideen, gebaut und am 23.12.2026 gegen den bisherigen Trainer gemessen, bei **gleicher Rechenzeit** auf einem Kern je Lauf, vier Läufe gleichzeitig. Zwei Objekte (Ausschnitte aus ARKitScenes, jedes 5. Bild nie im Training), Werte an nie gesehenen Bildern: PSNR, feine Kanten.

| Variante | Objekt a, 110 s, 480 px | Objekt b, 110 s, 480 px | Objekt a, 600 s, 320 px | Objekt b, 600 s, 320 px |
| --- | ---: | ---: | ---: | ---: |
| **bisher** (ganzes Bild, SSIM mit Gauß-Fenster) | 31,81 dB, 34 % | 29,82 dB, 50 % | **33,71 dB, 56 %** | **30,07 dB, 62 %** |
| SSIM in Blöcken von 4 × 4 px | 31,69 dB, 33 % | 29,65 dB, 51 % | | |
| dazu nur ein Drittel des Bildes je Schritt, nach Fehler gewählt (Idee aus TurboGS) | 32,06 dB, 34 % | 29,51 dB, 50 % | 33,12 dB, 51 % | 29,89 dB, 62 % |
| Blöcke, Viertel- und halbe Auflösung bis 15 und 50 % des Laufs | 31,94 dB, 33 % | 29,02 dB, 45 % | | |
| alles zusammen | 32,13 dB, 33 % | 29,20 dB, 45 % | | |

- Zum Vergleich die doppelte Zeit mit dem bisherigen Trainer: Objekt b 30,63 dB, 57 % nach 220 s. Keine der Varianten kommt mit der halben Zeit in die Nähe.
- Teilbilder schaffen etwa 1,5- bis 2-mal so viele Schritte, aber jeder Schritt lernt weniger, und es entstehen mehr Splats (234 000 statt 136 000 bei Objekt a). Nur im kurzen Lauf an Objekt a lagen sie vorn.
- TurboGS kommt auf seine Zeiten zusätzlich mit einem anderen Optimierer (Levenberg-Marquardt) und einer Desktop-Karte; das ist hier nicht nachgebaut.
- Räume sind nicht gemessen. Wiederholte Läufe schwanken um etwa 0,1 bis 0,2 dB.

### Rückwärtsrechnung in Gruppen (E86)

`scene_backward_grouped` liefert dieselben Gradienten wie `scene_backward`, schreibt aber je Gruppe von bis zu 32 Bildpunkten einmal statt einzeln. Unter Linux mit nachgebildeten Gruppen von 1, 16 und 32 Bildpunkten geprüft (`groupedBackwardIsTheSame`). **Wie viel schneller das ist, zeigt erst eine echte GPU:** Der Trainer misst beide beim ersten Schritt, nimmt den schnelleren und lässt den neuen weg, wenn sich die Ergebnisse unterscheiden. Die Zeiten stehen im Messbericht („Rechenkern“) und bei `refine --report`.

### Toleranz der Maße (E82)

```bash
swift run -c release livesplat-bench tolerance --dataset <scan> --file <splats> --laser <ordner mit Tiefenbildern in mm> [--every 8] [--taps 40]
```

Zufällige Tipps in den Fotos, dieselben Pixel im Laserscan (ARKitScenes, `highres_depth`), Abstände aller Paare auf Flächen eines Fotos:

| Länge | Fehler 68 % | 95 % |
| --- | ---: | ---: |
| 5 bis 20 cm | 7 mm | 21 mm |
| 20 bis 50 cm | 12 mm | 30 mm |
| 0,5 bis 1 m | 16 mm | 40 mm |
| 1 bis 2 m | 23 mm | 52 mm |
| 2 bis 4 m | 35 mm | 86 mm |

- Das LiDAR selbst misst 1,27 und 1,07 % zu kurz, das Modell übernimmt das (0,7 bis 1,1 % zu kurz ab 50 cm). Ein langes Kontrollmaß gleicht es aus.
- Fehler wächst mit der Streuung der Splats entlang des Blicks (Strecken von 5 bis 20 cm, 68 %: bis 3 mm Streuung 5 mm Fehler, über 30 mm 25 mm).
- Mit der Formel aus E82 liegen je Szene 93, 87, 81 und 92 % in der Toleranz, mit Kontrollmaß 91, 84, 81 und 90 %. Nicht enthalten ist der Fehler durch einen danebengetippten Punkt; er wird aus dem Maßstab der Ansicht dazugerechnet.

### Weiter scannen (E84)

```bash
swift run -c release livesplat-bench place --dataset <scan> --add <zweite Aufnahme> [--every 8] [--turn <Grad>]
swift run -c release livesplat-bench extend --dataset <Kopie des Scans, wird ergänzt> --add <zweite Aufnahme>
```

Ort wiederfinden, zweite Aufnahme mit verdrehtem und verschobenem Ursprung (`--turn`):

| Aufnahme | Drehung | gefunden | Abweichung zum ersten Treffer |
| --- | ---: | ---: | ---: |
| 45260925, anderes Sonnenlicht | 0°, 77°, 200° | 15, 14, 14 von 17 Bildern | bis 7,8 cm, meist unter 3 cm |
| 45260928 | 0°, 77°, 200° | je 5 von 7 | bis 7,8 cm |
| 41069025 gegen 41069021 und 45260920, andere Räume | 0° | 0 von 18 | |

0,3 bis 0,5 s je Bild unter Linux (4 Kerne), alte Fotos lernen 1 bis 4 s.

Scan 45260920 mit den ersten 60 % der Bilder, danach ergänzt, 1500 Schritte bei 320 px:

| Fortsetzung | Bilder | Restfehler der Posen | nie gesehen | feine Kanten |
| --- | ---: | ---: | ---: | ---: |
| in einem Zug | 211 | 0,44 px | 27,28 dB | 29 % |
| **die letzten 40 % mit fremdem Ursprung** | 187 | 0,43 px | 27,96 dB | 30 % |
| Aufnahme mit anderem Sonnenlicht | 214 | 0,45 px | 26,16 dB | 26 % |

Die Testbilder der drei Zeilen sind nicht dieselben, der Unterschied zwischen den ersten beiden besagt nur, dass nichts verloren geht.

### Scan-Qualität im Viewer (E72, geändert mit E85)

Seit E85 zählt die Abweichung im Verhältnis zum Kontrast des Fotos (alt: `--structure 1000`). `--soften 2` macht die Splats doppelt so groß, also absichtlich unscharf. Farbstufen und Anteile mit 12 verglichenen Fotos:

| Modell | gut | mittel | schwach | kaum fotografiert |
| --- | ---: | ---: | ---: | ---: |
| Objekt a | 71 % | 2 % | 0 % | 26 % |
| Objekt a, unscharf | 36 % | 18 % | 20 % | 26 % |
| Objekt b | 82 % | 4 % | 0 % | 13 % |
| Objekt b, unscharf | 26 % | 26 % | 36 % | 13 % |
| Raum 45260920 | 45 % | 6 % | 1 % | 48 % |
| Raum 41069021 | 38 % | 5 % | 4 % | 53 % |

Rangkorrelation mit nie gesehenen Fotos jetzt 0,79 und 0,75 (Objekte), 0,64 und 0,64 (Räume). Die Zahlen darunter gelten für die frühere Fassung.

```bash
swift run -c release livesplat-bench quality --dataset ~/Downloads/<scan> --file <splats> --preview qualitaet.png
```

Welche Größe sagt voraus, wie gut eine Stelle auf nie gesehenen Fotos getroffen wird? Rangkorrelation mit der Abweichung auf den zurückgehaltenen Fotos (jedes achte), Modelle mit 960 px:

| Größe | 45260920 | 41069021 |
| --- | ---: | ---: |
| Zahl der Fotos | 0,04 | −0,15 |
| Winkel zwischen den Blickrichtungen | 0,20 | −0,02 |
| Abweichung auf den Trainingsfotos, mit Helligkeit | 0,52 | 0,57 |
| **Abweichung der Zeichnung, Helligkeit zu einem Fünftel** | **0,72** | **0,78** |

Die beiden oberen Zeilen sind an Stichproben auf den LiDAR-Flächen gemessen, die unteren je Splat und gegen dieselbe Art von Abweichung; sie sind deshalb nur grob vergleichbar. Mittlere Abweichung auf nie gesehenen Fotos vom besten zum schlechtesten Fünftel: 0,011 → 0,046 und 0,010 → 0,062.

### Objekt freistellen (E74)

```bash
swift run -c release livesplat-bench cutout --dataset ~/Downloads/<scan> --file <splats> --preview schnitt.png
```

`--around x,y,z,r` simuliert in einem Raum-Scan einen Rundgang um eine Stelle. Ein Stuhl, frei in den Raum 45260920 kopiert (Ausschnitt 0,70 × 1,07 × 0,63 m): Vorschlag 0,78 × 0,99 × 0,69 m, Boden bei −1,21 m (richtig: −1,205 m). Objekte an der Wand nehmen Teile der Umgebung mit, eine dünn besetzte Lampe wird nur zum Teil gefunden.

### Zeichnen mit gedrehten Rechtecken (E70)

Render-Shader von vorher und nachher als C++ übersetzt, drei Ansichten des Raums 45260920 (402 × 874 px): größte Abweichung 1,2 %, höchstens 0,004 % der Werte weichen um mehr als 2/255 ab. Schichten je Pixel: 99 → 58, 84 → 57, 116 → 64.

### Personen ausblenden (E67)

```bash
swift run -c release livesplat-bench people --dataset ~/Downloads/<scan>
```

`refine` sucht selbst nach Personen, wenn das noch nicht geschehen ist (`--people 0` schaltet es ab und entfernt vorhandene Masken). `people` macht nur diesen Schritt und listet die Bilder auf. Beides braucht macOS.

Gemessen in zwei echten ARKitScenes-Räumen, in die eine gehende Person aus Ellipsoiden eingesetzt wurde, in Fotos und LiDAR-Tiefe und hinter Möbeln verdeckt. Die Masken sind hier exakt plus 1,2 % Rand, **gemessen ist also die Wirkung der Maske, nicht die Erkennung.** 320 px, 900 Schritte, bewertet auf nie gesehenen Bildern ohne Person (480 px):

| Raum | Bilder mit Person | ohne Person | mit Person | mit Person und Maske |
| --- | ---: | ---: | ---: | ---: |
| 45260920 | 57 von 211 | 26,36 dB / 0,889 | 25,55 dB / 0,884 | **26,13 dB / 0,886** |
| 41069021 | 40 von 230 | 27,12 dB / 0,909 | 26,45 dB / 0,906 | **27,08 dB / 0,908** |

Ohne Maske bleiben farbige Reste der Person im Raum stehen. Auf das Ausrichten hat die Person kaum Einfluss: Die Kameras liegen mit und ohne Maske im Median 0,2 cm neben dem Lauf ohne Person (Raum 45260920), weil RANSAC Bewegtes aussortiert.

### COLMAP-Export (E68)

```bash
swift run -c release livesplat-bench colmap --dataset ~/Downloads/<scan> --out ~/Desktop/<name>.zip
```

Geprüft mit pycolmap 4.2.1 am Raum 45260920: 211 Kameras und 1 Mio. Punkte werden gelesen. Projiziert man die Punkte in jedes neunte Foto, weichen ihre Farben im Median 16 von 255 ab, mit absichtlich falschen Achsen 68. Trainiert wurde mit dem Export noch nicht.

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

### 3D-Netz (E75)

```bash
# Form und Textur bewerten; --cache hebt die Tiefenbilder der Splats auf (auf der CPU etwa 0,6 s je Bild)
swift run -c release livesplat-bench mesh --dataset <scan> --file <scan>/trained_splats.ply --cache <ordner> --preview netz.png
# Dateien schreiben wie die App
swift run -c release livesplat-bench mesh --dataset <scan> --file <splats> --out <ordner> --format glb,usdz,obj,stl --detail fine
# nur ein Teil der Szene
swift run -c release livesplat-bench mesh --dataset <scan> --file <splats> --box x0,y0,z0,x1,y1,z1 --preview teil.png
```

Zwei ARKitScenes-Räume, jedes 8. Bild nie benutzt, 400 000 Dreiecke, Textur 8192². „LiDAR“ ist der Abstand zur LiDAR-Tiefe nie benutzter Bilder; dB, SSIM und feine Kanten auf der ruhigen Hälfte dieser Fotos bei 480 px, nur wo das Netz Fläche hat.

| Raum | Tiefe | Raster | LiDAR Mitte / 90 % | PSNR | SSIM | feine Kanten |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | nur LiDAR | 6,8 mm | 6,6 / 28 mm | 22,13 dB | 0,837 | 52 % |
| 1 | nur Splats | 6,8 mm | 13,6 / 39 mm | 23,42 dB | 0,855 | 55 % |
| 1 | beide | 6,8 mm | 7,9 / 31 mm | 23,12 dB | 0,856 | 55 % |
| 1 | beide, Standard der App | 9,3 mm | 7,9 / 31 mm | 23,07 dB | 0,855 | 55 % |
| 1 | beide | 10 mm | 7,9 / 31 mm | 23,06 dB | 0,855 | 54 % |
| 1 | beide | 4,6 mm | 8,1 / 34 mm | 23,10 dB | 0,854 | 54 % |
| 2 | beide | 5,6 mm | 9,2 / 38 mm | 22,62 dB | 0,855 | 40 % |

- Nur Splats trifft die Fotos etwas besser, lässt Wände aber sichtbar wellig; die App nimmt deshalb beide. Ein feineres Raster als etwa das Dreifache eines Tiefenpixels bringt nichts und kostet bis zu 2 GB und 71 s fürs Vereinfachen. Die App wählt es danach (9,3 mm in Raum 1).
- Ohne Farbausgleich an den Nähten fällt SSIM von 0,856 auf 0,838.
- Verworfen: Lage aus den Splats, Kleinform aus dem LiDAR (Fenster 3, 6, 12): 22,9 dB und 11 bis 12,5 mm.
- Ganzer Export unter Linux (4 Kerne, Splat-Tiefe aus dem Zwischenspeicher): „Fein“ 30 s, 752 MB Spitze, GLB 28 MB, Bildpunkt 1,7 mm. „Maximal“ 40 s, 1286 MB, GLB 57 MB, Bildpunkt 1,3 mm. „Leicht“ 28 s, USDZ 16 MB. Ein Tisch als Ausschnitt: 13 s, Raster 7,9 mm, Bildpunkt 1,2 mm.
- Fremde Leser: JPEG in Pillow und OpenCV gleich, GLB, OBJ und STL in trimesh, USDZ in Pixars usd-core (Ausrichtung auf 64 Byte, Netz gültig). Der Tiefen-Shader des iPhones, als C++ übersetzt, weicht von der CPU-Referenz in der Mitte 0,04 % ab.
- Offen: Lauf, Zeit und Speicher auf dem iPhone.

**Große Flächen glätten (E76)**, Raster wie in der App, sonst wie oben; aus mit `--set flat=0`:

| Raum | glätten | Neigung der Dreiecke auf den Flächen | LiDAR Mitte / 90 % | PSNR | SSIM | feine Kanten |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | aus | 9,8° | 7,9 / 30,6 mm | 23,07 dB | 0,855 | 55 % |
| 1 | **an** | 6,1° | 8,0 / 30,6 mm | 23,02 dB | 0,851 | 54 % |
| 2 | aus | 10,0° | 9,1 / 35,9 mm | 22,56 dB | 0,854 | 40 % |
| 2 | **an** | 6,0° | 9,0 / 35,4 mm | 22,57 dB | 0,853 | 41 % |

- Gefunden: 36 Flächen mit 38,6 m² und 34 mit 37,3 m², etwa die Hälfte der Oberfläche. Die Restneigung kommt aus Rändern und Gegenständen auf den Flächen, die mitgezählt werden.
- Eine feste Grenze von 7 mm glättet etwas mehr, würde aber bei sauberen Scans flache Details schlucken; die Grenze folgt deshalb der Rauheit jeder Fläche (hier im Mittel 4,7 und 4,8 mm).
- Wiederholte Läufe schwanken um etwa 0,1 dB. Etwa 0,1 % der Dreiecke vor dem Vereinfachen liegen danach verkehrt herum, meist an Rändern stehen gebliebener Reste.
- Kostet unter Linux rund 6 bis 10 s mehr für einen ganzen Raum, 1 s für einen Tisch.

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
