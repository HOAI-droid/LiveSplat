# LiveSplat

iPhone-App und Forschungsprojekt: fotorealistische Gaussian Splats in nahezu Echtzeit direkt auf dem iPhone erzeugen und darstellen, metrisch korrekt, in Standardformaten. Kostenlos und nicht kommerziell im App Store.

## Aktueller Stand

- 22.12.2026: **Umbau auf Qualität des fertigen Modells (E63–E65).** Der Stand davor liegt im Branch `backup/2026-12-22-vor-umbau`. Ablauf jetzt: scannen mit Abdeckungspunkten → Berechnung startet von selbst (Posen aus Bildmerkmalen, Splats auf LiDAR-Flächen, GPU-Training mit ganzen Bildern, 2/5/15 min) → Viewer öffnet Räume von innen. Keine Splats und kein Training mehr während des Scans. Unter Linux gemessen mit ARKitScenes-Räumen, Metal-Kernels dort als C++ übersetzt; Zahlen in `Bench/README.md`.
- Vorher fertig und weiter gültig: Aufnahme (ARKit, Keyframes, Ebenen, Nerfstudio-Export), Dateiformate (.ply, .spz v2–v4, glTF), Metal-Renderer, Export mit Ausrichtung, Messen, Schnittbox, Ansichten, Scan-Hinweise, Store-Texte. Seit 22.12.2026 auch Nachschärfen (E66), Personen ausblenden (E67), COLMAP-Export (E68), verwackelte Fotos schwächer und schwebende Splats entfernen (E69).
- 22.12.2026: **Der Umbau läuft auf dem iPhone 16 Pro** (Xcode-Bau ohne Fehler, erster Raum mit 976 226 Splats). Danach Viewer beschleunigt (E70), Start-Splats feiner (E71), Ansichten Scan-Qualität, Foto-Vergleich und Overdraw (E72), Laufen in Räumen (E73), Zuschneiden mit Vorschlag und Grundformen (E74). Erster Objekt-Scan mit dem alten Stand: 94 741 Splats.
- 22.12.2026, auf dem iPhone 16 Pro bestätigt: Viewer 10 bis 15 ms je Bild (E70, vorher 50 bis 82), Scan-Qualität, Foto-Vergleich und Laufen laufen. Danach gebaut, noch nicht auf dem Gerät: Export als texturiertes 3D-Netz (E75) mit geglätteten großen Flächen (E76) und die untere Viewer-Leiste, die in Räumen zu breit war.
- 23.12.2026: Objekte schärfer (E77: feinere Start-Splats, feineres Teilen, Training auf dem Bildausschnitt) und Scan-Punkte halb so groß in Orange, Gelb und Grün (E78). **E77 auf dem iPhone 16 Pro bestätigt:** Adventskranz in 15 min mit rund 250 000 statt 94 741 Splats, 9 bis 15 ms je Bild, sehr nah am Foto.
- 23.12.2026, unter Linux gemessen, noch nicht auf dem Gerät: Versionen (E79), Messbericht (E80), Automatik (E81), Maße mit Toleranz (E82), Modell im Raum ansehen (E83), Weiter scannen (E84), Scan-Qualität berichtigt (E85).
- 23.12.2026: Schneller rechnen: Rückwärtsrechnung in Gruppen mit Selbstprüfung (E86) und „Automatisch“ bricht nutzlose Runden früh ab (E88). TurboGS-Idee, vereinfachtes SSIM und Auflösungsplan gebaut, gemessen und verworfen (E87).
- 24.12.2026: Früher 3D-Blick während des Trainings (E89) und Splats, die beim Öffnen an ihren Platz fallen (E90). Unter Linux geprüft, noch nicht in Xcode oder auf dem Gerät.
- 25.12.2026: Kippen des iPhones bewegt das Modell räumlich (E91). Unter Linux geprüft, noch nicht in Xcode oder auf dem Gerät.
- 26.12.2026: Tempo zuerst: Fotodetails im Viewer (E92), 1½ min Standarddauer (E93), Weiterrechnen im Viewer bis zum guten Export (E94), Vorarbeit beim Scannen, Setzen fast dreimal so schnell (E96). Messpunkte verschieben und einrasten mit Lupe und Haptik (E95). Unter Linux gemessen und geprüft, noch nicht in Xcode oder auf dem Gerät.
- 26.12.2026, erster Test von E92 bis E96 auf dem iPhone 16 Pro: baut und läuft, Bilder sehr scharf. Zwei Fehler: Absturz beim Weiterrechnen im Viewer (Speicher, behoben mit E97) und Ruckeln, 47 ms je Bild mit Fotodetails (E98: weniger Fotos beim Bewegen, weiches Kippen, Einstellungsmenü). Danach auf dem Gerät: kein Absturz mehr, 27 bis 35 ms (Bewegung und Standbild gemischt), aber „Nachschärfen“ wurde bei 295 Fotos wegen Speicher abgelehnt.
- 26.12.2026: Speicherplan nach Messung, Viewer gibt seinen Speicher beim Schließen frei, ms-Anzeige zeigt die Bewegung (E99). Unter Linux gemessen und geprüft, noch nicht auf dem Gerät.
- **Offen:** Gewinn von E86 auf einer echten GPU (Zeile „Rechenkern“ im Messbericht), E78 bis E99 auf dem iPhone, Toleranz mit Lineal prüfen, Netz-Export auf dem iPhone, Obergrenze der Splats, Zeit je Schritt, Speicher und Wärme auf dem iPhone, Vergleich mit Brush, Bundle-ID und Konto, Referenzscans, Personenerkennung mit echten Personen auf iPhone oder Mac prüfen (E67), M7 Core ML (Lizenz), GitHub Pages, Name und Kontakt in `docs/datenschutz.md`, Screenshots, TestFlight.
- Phase 1 = Live-Scans von Orten und Bauteilen mit LiDAR. Fotos, alte Filme und iPhones ohne LiDAR sind Phase 2.

## Dokumente

| Datei | Inhalt |
| --- | --- |
| [`docs/KONZEPT.md`](docs/KONZEPT.md) | vollständiges Konzept: Zielwerte, Live-Schleife, Beschleuniger T1–T11, Rendering R1–R5, Modell-Set, Budget, Export, Forschungsspur |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | Meilensteine M0–M9 und F1–F8 mit Abnahmekriterien, wird abgehakt |
| [`docs/ENTSCHEIDUNGEN.md`](docs/ENTSCHEIDUNGEN.md) | Entscheidungen mit Begründung, neue oben anfügen |
| [`docs/IPHONE.md`](docs/IPHONE.md) | Anleitung: App auf dem eigenen iPhone bauen, starten, erster Testscan |
| [`docs/APP-STORE.md`](docs/APP-STORE.md) | Anforderungen für die Veröffentlichung |
| [`docs/STORE-TEXTE.md`](docs/STORE-TEXTE.md) | Texte und Fragebögen für App Store Connect, dazu `datenschutz.md` und `support.md` für GitHub Pages |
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
- Während des Scans haben Kamerabild und ARKit-Tracking Vorrang; nebenher läuft nur Vorarbeit, die ein einzelnes Foto braucht (E96), Splats und Training kommen erst danach. Maßstab ist die Qualität des fertigen Modells auf nie gesehenen Bildern.
- Doku und Kommunikation auf Deutsch, Code und Code-Kommentare auf Englisch.
- Nach jedem Meilenstein `docs/ROADMAP.md` abhaken und neue Entscheidungen in `docs/ENTSCHEIDUNGEN.md` eintragen.

## Befehle

```bash
# Paket-Tests (macOS oder Linux mit Swift 6.2)
cd Packages/LiveSplatCore && swift test
cd Bench && swift test
# Benchmark
cd Bench && swift run -c release livesplat-bench selftest
cd Bench && swift run -c release livesplat-bench run --data data --renders results/raw --out results
cd Bench && swift run -c release livesplat-bench viewer --splats 1000000
cd Bench && swift run -c release livesplat-bench instant [--dataset <scan>] [--edges mixed] [--edge-filter 0]
# Posen aus den Bildern, schreibt <scan>/transforms.json (vor Brush)
cd Bench && swift run -c release livesplat-bench align --dataset <scan>
# wie in der App: ausrichten, setzen, trainieren; --holdout 8 misst an nie gesehenen Bildern
cd Bench && swift run -c release livesplat-bench refine --dataset <scan> [--seconds 300 | --steps 1000] [--width 960] [--holdout 8 --eval-width 960] [--preview <png>] [--set name=wert,...]
#   Objekte (E77): [--place-width 1920] [--place-detail <mm>] [--crop 0] [--object x0,y0,z0,x1,y1,z1], bewertet nur dort mit --box
# fertiges Modell weiter trainieren (Nachschärfen, E66); --photo-memory <MB> begrenzt die Fotos wie auf einem vollen iPhone (E97)
cd Bench && swift run -c release livesplat-bench refine --dataset <scan> --continue 1 --seconds 300 [--photo-memory 260]
# Runden wie „Automatisch“ (E81), mit Messbericht (E80)
cd Bench && swift run -c release livesplat-bench refine --dataset <scan> --auto 1 [--check 0.65] --report bericht.txt
# Zwischenstände schreiben, wie die App sie beim Rechnen zeigt (E89)
cd Bench && swift run -c release livesplat-bench refine --dataset <scan> --live <ordner> [--live-every 5]
# Toleranz der Maße gegen einen Laserscan (E82)
cd Bench && swift run -c release livesplat-bench tolerance --dataset <scan> --file <splats> --laser <ordner>
# Weiter scannen (E84): alten Ort finden; zweite Aufnahme anhängen (verändert den Scan, nur mit Kopie)
cd Bench && swift run -c release livesplat-bench place --dataset <scan> --add <zweite Aufnahme> [--every 8] [--turn 77]
cd Bench && swift run -c release livesplat-bench extend --dataset <Kopie> --add <zweite Aufnahme>
# fertiges Modell bewerten: dB, ruhige Hälfte, feine Kanten, Schleier; oder mit --preview <png> zeichnen
cd Bench && swift run -c release livesplat-bench score --dataset <scan> --file <splats> [--eval-width 960]
cd Bench && swift run -c release livesplat-bench inspect --dataset <scan>
# Scan-Qualität wie im Viewer (E72, E85; --soften 2 zur Probe unscharf) und Vorschlag zum Freistellen (E74)
cd Bench && swift run -c release livesplat-bench quality --dataset <scan> --file <splats> [--preview <png>]
# sagen die Farben der Scan-Punkte (E78) die Qualität voraus?
cd Bench && swift run -c release livesplat-bench coverage --dataset <scan> --file <splats>
cd Bench && swift run -c release livesplat-bench cutout --dataset <scan> --file <splats> [--preview <png>]
# texturiertes 3D-Netz (E75): bewerten oder mit --out <ordner> --format glb,usdz,obj,stl schreiben
cd Bench && swift run -c release livesplat-bench mesh --dataset <scan> --file <splats> [--box x0,y0,z0,x1,y1,z1] [--preview <png>]
# Personen suchen und Masken schreiben (macOS; refine macht das selbst, aus mit --people 0)
cd Bench && swift run -c release livesplat-bench people --dataset <scan>
# mit Fotodetails wie im Viewer (E92); Einrasten der Messpunkte gegen den Laserscan (E95)
cd Bench && swift run -c release livesplat-bench score --dataset <scan> --file <splats> --photos 1 [--views 6] [--photo-width 960]
cd Bench && swift run -c release livesplat-bench tolerance --dataset <scan> --file <splats> --laser <ordner> --snap 1
# Abgleich mit Merkmalen, wie sie die App beim Scannen vorbereitet (E96; ändert transforms.json)
cd Bench && swift run -c release livesplat-bench align --dataset <scan> --prepared 1
# Scan als COLMAP-Datensatz (Ordner oder .zip)
cd Bench && swift run -c release livesplat-bench colmap --dataset <scan> --out <ziel>
cd Bench && swift run -c release livesplat-bench export [--file <splats>] [--budget 500000]
cd Bench && swift run -c release livesplat-bench pick [--padding 950000]
cd Bench && swift run -c release livesplat-bench chunks
# Xcode-Projekt nach Änderungen an project.yml neu erzeugen (E16)
xcodegen
# Registry-Prüfung von Hand (läuft sonst als Build-Phase)
Scripts/check-model-registry.sh appStore
```

## Struktur

```
project.yml          Quelle für LiveSplat.xcodeproj (XcodeGen), nicht das .xcodeproj von Hand ändern
Config/              xcconfig je Flavor (AppStore, Research), Local.xcconfig für Team-ID (nicht im Git)
Scripts/             Build-Phasen, z. B. Prüfung der Modell-Registry
App/                 SwiftUI-App (iOS)
Packages/
  LiveSplatCore/     Swift-Paket für iOS und macOS
    Capture/         ARKit, Keyframes, Belichtung, Abdeckung, Datensatz
    Masking/         Personen in den Fotos finden und ausblenden (Vision, E67)
    Alignment/       Kameraposen aus Bildmerkmalen und LiDAR (Bündelausgleich), alten Ort wiederfinden (E84)
    Depth/           Tiefe verdichten (GPU-Filter, Core ML)
    SplatModel/      Datenstrukturen, kompakte Formate, Chunks, Schnitte, Objekt-Vorschlag, Versionen (E79)
    Trainer/         SceneTrainer mit Metal-Kernels, Verdichtung, Ablauf (ScanReconstructor), Pause beim Umsehen (RunControl), Vorarbeit beim Scannen (E96), Weiterrechnen im Viewer (E94), Speicherplan (E97, E99), CPU-Referenz
    Renderer/        Sortierung, Rasterizer, MetalFX, Kamera, Ansichten (Scan-Qualität, Overdraw), Maße, Aufstellen im Raum (E83), fallende Splats (E90), Kippen (E91), Fotodetails (E92), Einrasten (E95)
    Mesh/            Splats und LiDAR zu Dreiecksnetz, Textur aus den Fotos (E75)
    Export/          ply, spz, glTF KHR, Netze (GLB, USDZ, OBJ, STL), Nerfstudio, COLMAP
    Models/          Modell-Registry mit Lizenzfeld (model-registry.json)
    Diagnostics/     Speicher- und Zeitmessung, Messbericht (E80), gemeinsam für App und Bench
    Legal/           Daten der Lizenzseite (third-party-notices.json)
Bench/               Swift-Paket mit livesplat-bench, Messprotokoll in Bench/README.md (Daten nicht im Git)
Research/            Paper-Entwurf, Abbildungen, Ergebnistabellen
docs/                Konzept, Roadmap, Entscheidungen, App Store
```

Plattformunabhängige Logik (Keyframes, Export, Mathematik) bleibt frei von ARKit und `simd`, damit sie unter Linux testbar ist; ARKit-Code steht in `#if os(iOS) && canImport(ARKit)`. Ordner wie `Depth/`, `Trainer/` entstehen mit dem ersten Code des jeweiligen Meilensteins.

## Neue Code-Abhängigkeit oder neues Modell

1. Eintrag in `THIRD_PARTY.md` mit Lizenz und Build-Spalte.
2. Bei Code mit Pflichthinweis: Lizenztext in `Legal/third-party-notices.json` (erscheint auf der Lizenzseite).
3. Bei Modellen: Eintrag in `model-registry.json` mit gleichem Namen und `bundledResource`. Die Build-Phase bricht ab, wenn etwas nicht passt (E18).

## Offene Punkte beim Projektinhaber

- Bundle-ID und Apple-Developer-Konto
- ScanNet++-Zugang beantragen (für F7)
