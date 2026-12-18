# Benchmark

`livesplat-bench` misst Bildqualität, Zeit und Speicher einer Splat-Rekonstruktion auf zurückgehaltenen Testbildern. Er vergleicht nur fertige Renderings mit den Originalbildern und ist damit unabhängig davon, wer trainiert hat: LiveSplat auf dem iPhone, msplat auf dem Mac oder gsplat/Brush auf dem RTX-PC.

## Aufruf

```bash
cd Bench
swift run -c release livesplat-bench selftest
swift run -c release livesplat-bench run --data data --renders results/raw --out results
swift run -c release livesplat-bench eval --dataset data/raum --renders results/raw/raum/gsplat-30k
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
