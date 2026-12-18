# LiveSplat

iPhone-App und Forschungsprojekt: fotorealistische Gaussian Splats in nahezu Echtzeit direkt auf dem iPhone erzeugen und darstellen, metrisch korrekt, in Standardformaten. Kostenlos und nicht kommerziell im App Store.

## Aktueller Stand

- 18.12.2026: Konzeptphase abgeschlossen, noch kein Code. **Nächster Schritt: M0** aus [`docs/ROADMAP.md`](docs/ROADMAP.md).
- Phase 1 = Live-Scans von Orten und Bauteilen mit LiDAR. Fotos, alte Filme und iPhones ohne LiDAR sind Phase 2.

## Dokumente

| Datei | Inhalt |
| --- | --- |
| [`docs/KONZEPT.md`](docs/KONZEPT.md) | vollständiges Konzept: Zielwerte, Live-Schleife, Beschleuniger T1–T11, Rendering R1–R5, Modell-Set, Budget, Export, Forschungsspur |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | Meilensteine M0–M9 und F1–F8 mit Abnahmekriterien, wird abgehakt |
| [`docs/ENTSCHEIDUNGEN.md`](docs/ENTSCHEIDUNGEN.md) | Entscheidungen mit Begründung, neue oben anfügen |
| [`docs/APP-STORE.md`](docs/APP-STORE.md) | Anforderungen für die Veröffentlichung |
| [`THIRD_PARTY.md`](THIRD_PARTY.md) | alle Abhängigkeiten, Modelle, Datensätze mit Lizenz und Build-Freigabe |

## Hardware

- Zielgerät: iPhone 16 Pro (LiDAR, 8 GB). Später jedes iPhone mit 8 GB.
- Entwicklung: MacBook Air M4 (16 GB) mit Xcode.
- Desktop-Referenzen: PC mit RTX 5060 Ti (16 GB), gsplat oder Brush.

## Stack

Swift 6, SwiftUI, ARKit, Metal (MSL-Kernels für Training und Rendering), MetalFX, Core ML (Neural Engine), Accelerate. Kein Rust, kein wgpu (siehe E1).

## Regeln

- **Messen statt vermuten:** Jede Optimierung wird vorher und nachher mit `Bench/` gemessen. Kein Merge ohne Zahlen in der PR-Beschreibung.
- Referenzdatensätze in `Bench/data` werden nie verändert.
- Metal-Kernels zuerst im macOS-Ziel des Swift-Pakets testen, dann auf dem iPhone.
- Rechnen in fp32, fp16 nur für Speicherung und Bandbreite.
- Intern: Meter, Y oben, rechtshändig (ARKit-Konvention). Export-Konventionen nur in `Export/`.
- Ausgabe bleibt Standard: Inria-.ply, .spz, glTF `KHR_gaussian_splatting`. Zusatzdaten nur optional.
- **Lizenzen:** Neue Abhängigkeit oder neues Modell nur nach Eintrag in `THIRD_PARTY.md`. Im App-Store-Build nur Bausteine mit Freigabe „App Store". Die Modell-Registry muss den Build abbrechen, wenn ein Forschungsmodell hineingerät.
- **Speicher:** Das erhöhte Speicherlimit nicht voraussetzen. Spitzenbudget unter 3 GB, Splat-Budget zur Laufzeit an `os_proc_available_memory()` anpassen.
- Live-Betrieb: Vorschau und ARKit-Tracking haben Vorrang, das Training nimmt nur das Restbudget pro Bild.
- Doku und Kommunikation auf Deutsch, Code und Code-Kommentare auf Englisch.
- Nach jedem Meilenstein `docs/ROADMAP.md` abhaken und neue Entscheidungen in `docs/ENTSCHEIDUNGEN.md` eintragen.

## Geplante Struktur

```
App/                 SwiftUI-App (iOS)
Packages/
  LiveSplatCore/     Swift-Paket für iOS und macOS
    Capture/         ARKit, Keyframes, Belichtung, Datensatz
    Depth/           Tiefe verdichten (GPU-Filter, Core ML)
    SplatModel/      Datenstrukturen, kompakte Formate, Chunks
    Trainer/         Metal-Kernels, Adam, Farb-Löser, Verdichtung
    Renderer/        Sortierung, Rasterizer, MetalFX
    Export/          ply, spz, glTF KHR, Nerfstudio, Kollisionsnetz
    Models/          Modell-Registry mit Lizenzfeld
Bench/               Benchmark, Messprotokolle (Daten nicht im Git)
Research/            Paper-Entwurf, Abbildungen, Ergebnistabellen
docs/                Konzept, Roadmap, Entscheidungen, App Store
```

## Erste Aufgaben (M0)

1. Xcode-Projekt und Swift-Paket `LiveSplatCore` (iOS und macOS) anlegen. Deployment Target in M0 festlegen und in `docs/ENTSCHEIDUNGEN.md` begründen.
2. App-Store-Grundlagen aus `docs/APP-STORE.md`: Kamera-Begründung, Privacy Manifest, Lizenzseite, LiDAR-Prüfung mit Hinweis.
3. Modell-Registry mit Lizenzfeld und Build-Schalter.
4. Benchmark in `Bench/`: PSNR, SSIM, Zeit, Spitzenspeicher.

Danach M1 (Capture-App) und M2 (Viewer).

## Offene Punkte beim Projektinhaber

- Bundle-ID und Apple-Developer-Konto
- ScanNet++-Zugang beantragen (für F7)
