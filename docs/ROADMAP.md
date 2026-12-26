# Roadmap

Laufende Checkliste. Erledigte Punkte werden abgehakt, Messergebnisse kommen mit Datum in die Spalte oder unter den Punkt. Hintergrund zu jedem Schritt steht in [`KONZEPT.md`](KONZEPT.md).

Stand: 26.12.2026 – Tempo und Messen (E92–E96) auf dem iPhone ausprobiert, Absturz und Ruckeln behoben (E97, E98), Nachprüfung offen. Als Nächstes zählt nur der Block „Umbau“.

## Umbau: gute Splats vom iPhone (22.12.2026)

- [x] Ursache der zerrupften Modelle belegt: ARKits Posen liegen 2,4–2,6 px daneben
- [x] Posen aus Bildmerkmalen und LiDAR (`SceneAligner`, E63), an echten LiDAR-Räumen gemessen
- [x] Neuer GPU-Trainer (`SceneTrainer`, E64), Kernels unter Linux als C++ gegen die CPU-Referenz geprüft
- [x] App-Ablauf: scannen, automatisch berechnen, von innen ansehen (E65)
- [x] Nachschärfen: fertiges Modell weiter trainieren (E66)
- [x] Personen ausblenden (E67). **Offen:** Erkennung mit echten Personen auf iPhone oder Mac prüfen
- [x] COLMAP-Export (E68)
- [x] Verwackelte Fotos schwächer, schwebende Splats entfernen (E69)
- [x] Ansichten Scan-Qualität, Foto-Vergleich und Overdraw (E72), Laufen in Räumen (E73), Zuschneiden mit Vorschlag und Grundformen (E74). **Offen:** auf dem iPhone ausprobieren, Vorschlag an einem echten Objekt-Scan prüfen
- [x] Bauen in Xcode (22.12.2026, nur Warnungen)
- [ ] Kern-Tests auf dem Mac (`swift test`), eigenen Scan mit `refine` rechnen
- [x] Erster Lauf auf dem iPhone 16 Pro (22.12.2026): Küche, 976 226 Splats, ohne Dopplungen, Fugen und Geräte erkennbar
- [x] GPU-Zeit im Viewer nach E70 auf dem iPhone 16 Pro: 10 bis 15 ms bei 0,76 bis 0,95 Mio. Splats, vorher 50 bis 82 ms (22.12.2026)
- [x] Export als texturiertes 3D-Netz (E75): GLB, USDZ, OBJ, STL, große Flächen geglättet (E76). **Offen:** auf dem iPhone ausprobieren, Zeit und Speicher dort messen, Dateien in Blender und einem CAD-Programm öffnen
- [ ] Auf dem iPhone messen: Zeit je Schritt, Speicher, Wärme bei 5 und 15 min (steht jetzt im Messbericht, E80)
- [x] Objekte schärfer (E77): feinere Start-Splats, feineres Teilen, Training auf dem Bildausschnitt. Auf dem iPhone 16 Pro bestätigt (23.12.2026): Kranz in 15 min mit rund 250 000 statt 94 741 Splats, 9 bis 15 ms je Bild, deutlich schärfer
- [x] Scan-Punkte feiner und in drei Farben (E78). **Offen:** auf dem iPhone ausprobieren, Bildrate während des Scans mit bis zu 150 000 Punkten
- [x] Versionen behalten und vergleichen (E79), Messbericht (E80), automatisch rechnen (E81), Maße mit Toleranz (E82), Modell im Raum ansehen (E83), Weiter scannen (E84), Scan-Qualität berichtigt (E85). **Offen:** alles davon auf dem iPhone ausprobieren
- [x] Schneller rechnen: Rückwärtsrechnung in Gruppen (E86), „Automatisch“ bricht nutzlose Runden früh ab (E88); Teilbilder nach TurboGS, vereinfachtes SSIM und Auflösungsplan gemessen und verworfen (E87). **Offen:** Gewinn von E86 auf dem iPhone oder Mac ablesen („Rechenkern“ im Messbericht)
- [x] Früher 3D-Blick: Modell nach 1 bis 2 min in 3D ansehen, während das Training weiterläuft (E89), Splats fallen beim Öffnen an ihren Platz (E90). **Offen:** beides auf dem iPhone ausprobieren, vor allem Ruckeln beim Umsehen und Speicher
- [x] Kippen des iPhones bewegt das Modell räumlich (E91). **Offen:** Stärke, Richtung und Ruckeln auf dem iPhone prüfen
- [x] Fotodetails im Viewer (E92), 1½ min Standarddauer (E93), Weiterrechnen beim Umsehen (E94), Messpunkte verschieben und einrasten (E95), Vorarbeit beim Scannen und schnelleres Setzen (E96). **Offen:** Bau in Xcode und alles davon auf dem iPhone: GPU-Zeit mit Fotodetails, Ruckeln beim Weiterrechnen, Haptik und Lupe, Tracking und Wärme beim Scannen
- [x] Nach dem ersten Test auf dem iPhone: Speicherplan beim Weitertrainieren (E97), flüssiges Bewegen und Einstellungsmenü (E98). Absturz auf dem iPhone 16 Pro behoben, Plan danach gelockert (E99). **Offen:** auf dem iPhone prüfen: Nachschärfen und Weiterrechnen bei 295 Fotos, ms je Bild beim Bewegen
- [ ] Training schon während des Scans prüfen (Vorbild Dinovi, trainiert laut Entwickler mit Brush in kurzen Pausen). Erster Schritt ist die Vorarbeit je Foto (E96); echtes Training braucht die abgeglichenen Kameras, daher erst entscheiden
- [ ] Toleranz der Maße (E82) mit Lineal oder Laser am iPhone 16 Pro prüfen
- [x] Erster Objekt-Scan auf dem iPhone (22.12.2026, Stand vor E70 und E71): Kranz auf einem Tisch, 2 × 5 min, 94 741 Splats, 40 bis 83 ms je Bild
- [ ] Bauteile feiner setzen: Start bei 960 px gegen 1920 px an einem echten Objekt-Scan messen
- [ ] Obergrenze der Splats (1,2 Mio.) am eigenen Scan prüfen
- [ ] Bildqualität eigener Scans gegen Brush auf dem Mac (gleiche Posen aus `align`)
- **Abnahme:** ein Raum-Scan ist nach 5 min auf dem iPhone ohne Dopplungen und mit lesbaren Kanten begehbar.

## Phase 1: Live-Scans mit LiDAR (iPhone 16 Pro)

### M0 Grundgerüst und Messplatz
- [ ] Xcode-Projekt (iOS-App) und Swift-Paket `LiveSplatCore` für iOS und macOS anlegen
  - 18.12.2026: angelegt (`project.yml`, `LiveSplat.xcodeproj`, `Packages/LiveSplatCore`), Deployment Target iOS/macOS 26 (E15). Paket-Tests unter Linux grün (16). **Offen:** erster Build in Xcode auf dem Mac und Start auf dem iPhone.
- [ ] App-Store-fähige Grundeinstellungen: Bundle-ID, Kamera-Begründung im Info.plist, Privacy Manifest, Lizenzseite in der App (siehe [`APP-STORE.md`](APP-STORE.md))
  - 18.12.2026: Kamera-Begründung, Privacy Manifest, Lizenzseite, LiDAR-Prüfung mit Hinweis, Splat-Budget aus `os_proc_available_memory()` erledigt. **Offen:** Bundle-ID (Platzhalter `org.example.livesplat` in `Config/Base.xcconfig`).
- [x] Modell-Registry mit Lizenzfeld und Build-Schalter App Store / Forschung
  - 18.12.2026: `model-registry.json`, Build-Phase `Scripts/check-model-registry.sh`, Abgleich mit `THIRD_PARTY.md` (E17, E18).
- [x] Benchmark `Bench/`: PSNR, SSIM, Zeit, Spitzenspeicher, auf zurückgehaltenen Bildern
  - 18.12.2026: `livesplat-bench` mit Selbsttest, SSIM gegen Nachrechnung des 3DGS-Codes geprüft (Abweichung < 1e-6), 17 Tests grün. Auswertung 1920 × 1440: rund 2 s pro Testbild (Linux, Release). Protokoll in [`Bench/README.md`](../Bench/README.md) (E19).
- [ ] Drei Referenzscans (Bauteil, Raum, Fassade) aufnehmen
- [ ] Je eine Desktop-Referenz mit 30.000 Iterationen auf dem RTX-PC (gsplat oder Brush)
- **Abnahme:** Benchmark läuft auf dem Mac gegen alle drei Datensätze und gibt Zahlen aus.

### M1 Capture-App
- [ ] ARKit-Session mit `sceneDepth` und Konfidenz, Belichtung und Weißabgleich fixieren
  - 18.12.2026: `ARCaptureSession` und Scan-Oberfläche geschrieben, fixiert auch den Fokus (E22). **Offen:** Build und Test auf dem iPhone.
  - 19.12.2026: Belichtung beim Fixieren auf höchstens 1/120 s, Ausgleich über ISO (E58). **Offen:** Prüfung auf dem iPhone bei wenig Licht.
- [ ] Keyframe-Auswahl (5 cm / 5°, schärfstes von 8 Bildern, Unschärfe aus Drehrate)
  - 18.12.2026: `KeyframeSelector` mit Unschärfeschätzung und Kantenmaß, in Simulation getestet. 0,17 ms pro Bild (E23). **Offen:** Grenzwerte auf dem Gerät prüfen.
- [ ] Export als Nerfstudio-Datensatz (transforms.json, Bilder, Tiefe, Konfidenz, Startpunkte)
  - 18.12.2026: `NerfstudioDatasetWriter` und Startpunkte (E21, E25); PNG und PLY gegen unabhängige Decoder geprüft. `livesplat-bench inspect` und `overlay` zur Kontrolle. **Offen:** Training am PC mit einem echten Scan.
- [ ] Vergleich 1440p gegen 4K-Format
  - Videoformat in der App wählbar. **Offen:** Messung mit `livesplat-bench`.
- **Abnahme:** Datensatz trainiert am PC fehlerfrei; Tiefe und Bild unter 1 Pixel Versatz; Maßband-Test unter 1 % auf 5 m.

### M2 Viewer
- [ ] .ply und .spz laden
  - 18.12.2026: `GaussianCloud`, Inria-.ply lesen und schreiben (Rundlauf SH 0–3), .spz Version 2 und 3 mit eigenem gzip-Decoder, gegen unabhängig erzeugte Testdateien geprüft (E26–E28). 1 Mio. Splats SH 3 unter Linux: .ply 0,50 s, .spz 1,16 s. 19.12.2026: .spz Version 4 mit eigenem ZSTD-Decoder (E54), 1 Mio. Splats SH 3 in 0,93 s. **Offen:** Ladezeit auf dem iPhone.
- [ ] Rasterizer mit globaler Radix-Sortierung als Basis, Frame-Time-Anzeige
  - 18.12.2026: CPU-Referenz (EWA-Projektion, SH, Radix-Sort mit GPU-Blockstruktur, Kacheln 16 × 16, Rasterizer) mit von Hand gerechneten Werten getestet. Metal-Renderer (Vorverarbeitung, 4 Radix-Durchläufe, instanzierte Quads) und Viewer in der App mit Orbit-Steuerung und GPU-Zeit geschrieben (E29, E30). **Offen:** erster Lauf auf Mac und iPhone, Vergleich GPU gegen CPU-Referenz, Messung der Abnahme.
- [ ] Hybride Sortierung mit Tile-Speicher (R1), kompakte Daten (R2), Chunks (R3), MetalFX (R4)
  - 19.12.2026: R2 (32 Byte je Splat bei SH 0), R3 (Würfel 1 m, 31 % sichtbar), R5 (zeichnen nur bei Änderung) umgesetzt, R4 als Schalter (E55); macOS-Test GPU gegen CPU mit und ohne Culling. **Offen:** R1, Bildrate auf dem iPhone.
- **Abnahme:** 1 Mio. Splats mit mindestens 60 Hz nativ und 120 Hz mit Hochskalierung, kein sichtbares Umspringen beim Drehen.

### M3 Instant-Splats
- [ ] Tiefe verdichten mit GPU-Bilateralfilter
  - 18.12.2026: Joint-Bilateral mit Konfidenz, Kantenauswahl und linearer Anpassung als CPU-Referenz (`Depth/DepthUpsampler.swift`), getestet: konstante Tiefe exakt, Tiefenkanten ohne Zwischenwerte, geneigte Ebene 0,07 % Fehler (E35). Metal-Kernel geschrieben, macOS-Test gegen CPU vorhanden. 19.12.2026: Live-Pfad nutzt die GPU nach bestandenem Selbsttest, sonst CPU mit Hinweis (E50). **Offen:** Kernel auf Mac und iPhone laufen lassen.
  - 19.12.2026: Kantenfilter gegen fliegende LiDAR-Pixel vor dem Verdichten, Floater an simulierten Kanten 1902 → 236 (E59). **Offen:** Prüfung an echten Scans.
- [x] Flache Scheiben-Initialisierung (T1), detailabhängige Dichte (T2)
  - 18.12.2026: `Trainer/InstantSplatter.swift`, Quadtree 16 bis 2 px, Parameter gemessen (E33). Synthetischer Raum: 24,68 dB auf zurückgehaltenen Ansichten, T2 +2,8 dB.
- [ ] Live-Anzeige im Kamerabild, Freiraum-Prüfung gegen Floater
  - 18.12.2026: Freiraum-Prüfung und „nur Neues“ getestet (E34). Live-Pipeline (`LiveInstantSplats`) an die Aufnahme angebunden, Overlay mit ARKit-Kamera in der App, Splats beim Scan-Ende als `instant_splats.ply` gespeichert, der Viewer öffnet sie. **Offen:** Test auf dem iPhone (App-Code nie kompiliert).
- Messung 18.12.2026 (Linux, CPU, ein Thread, synthetischer Raum): erste Splats 67–74 ms nach dem ersten Keyframe. Siehe `Bench/README.md`.
- **Abnahme:** erste Splats unter 0,5 s nach dem ersten Keyframe; Qualität gegenüber der Referenz dokumentiert.

### M4 Trainer-Kern auf dem iPhone
- [ ] msplat-Kernels nach iOS portieren (offiziell nur macOS)
  - 18.12.2026: eigene MSL-Kernels nach dem Aufbau von msplat (E36), `Trainer/Shaders/SplatTraining.metal` mit `MetalSplatTrainer`, macOS-Tests gegen die CPU-Referenz (Bild, Gradienten, fünf Adam-Schritte). **Offen:** erster Lauf auf Mac und iPhone, Puffer wiederverwenden, Flachheit auf der GPU.
- [ ] Vorwärts- und Rückwärtsdurchlauf, Adam, Kachel-Batches (T5), Replay-Cache, flache Gaussians mit Flachheits-Regularisierung
  - 18.12.2026: CPU-Referenz (`DifferentiableRasterizer`, `PhotometricLoss`, `SplatTrainer`), Gradienten gegen numerische Ableitungen geprüft. Kachel-Batches gemessen (E38), Flachheit gemessen (E39). **Offen:** Replay-Cache (erst auf der GPU sinnvoll).
- [ ] Zuerst auf gespeicherten Datensätzen
  - 18.12.2026: `livesplat-bench train`, synthetischer Raum: 24,68 → 33,57 dB in 1500 Schritten (CPU, 192 s). **Offen:** Scans aus der App, Vergleich mit msplat 7000 Schritte auf dem Mac.
- **Abnahme:** mindestens Qualität von msplat mit 7.000 Iterationen in höchstens der halben Zeit.

### M5 Beschleuniger
- [x] Farb-Löser (T3)
  - 18.12.2026: `Trainer/ColorSolver.swift`, konvergiert in 3 Durchgängen (27,32 dB gegen 27,35 dB nach 5) und schlägt Adam auf der Grundfarbe bei gleicher Zeit um 0,6 dB (E40). Kein Gewinn vor dem vollen Training, Einsatz live in M6.
- [ ] Fehlersteuerung, Einfrieren, Verdichtung an Fehlerpixeln (T4)
  - 18.12.2026: Kachelwahl nach Fehler gemessen und Standard (E41): gleiche Qualität in rund 31 % weniger Zeit. 19.12.2026: Einfrieren und Verdichtung an Fehlerpixeln eingebaut und gemessen, auf dem synthetischen Raum neutral, Standard aus (E53). **Offen:** Messung mit echten Scans, GPU-Fassung.
- [ ] Training im Kameraformat YCbCr (T6), Posen und Belichtung mitoptimieren (T7), Auflösungsstufen (T8)
  - 18.12.2026: T8 eingebaut und gemessen, auf der CPU bei gleicher Zeit neutral, Standard aus (E42). T7 eingebaut: bei gestörten Posen +2,3 dB, bei exakten −0,13 dB, Standard aus bis zur Messung mit echten Scans (E43). 19.12.2026: T6 als YCbCr-Verlust (E56), Belichtung aus T7 im Metal-Trainer (E57). **Offen:** Keyframes in 4:2:0 speichern, Posen im Metal-Trainer, Messung auf der GPU. 19.12.2026: Posen-Korrektur mit Schleifenschlüssen auf der LiDAR-Tiefe vor dem Feinschliff (E61), synthetisch 19,7 → 23,0 dB bei Drift; Messung am echten Scan offen.
- **Abnahme:** jeder Trick einzeln im A/B-Vergleich gemessen; gesamt höchstens 1 dB unter der Desktop-Referenz in höchstens 90 s.

### M6 Training während des Scans
- **Entfallen seit E65.** Die Punkte darunter bleiben als Verlauf stehen.
- [ ] Live-Schleife mit Budget pro Bild (siehe KONZEPT, Abschnitt Live-Schleife)
  - 18.12.2026: Training während des Scans in `LiveInstantSplats` (gleiche Warteschlange wie die Instant-Splats, Abgleich bei jedem Keyframe, neue Ansichten bevorzugt, höchstens 60 Ansichten im Speicher), Schalter in der App, Standard aus (E48). Simulierter Scan: 24,68 → 28,99 dB bei 40 % Anteil. 19.12.2026: Farb-Löser für neue Splats eingebaut, auf der CPU zu teuer, Standard aus (E51). **Offen:** Messung auf dem iPhone, GPU-Fassung.
- [ ] Nur Neues hinzufügen, Freiraum-Prüfung, Thermik-Regler (T11)
  - 18.12.2026: „Nur Neues“ und Freiraum-Prüfung seit M3. `LiveTrainingBudget`: Anteil 40 %, gekürzt nach Thermik-Status (fair 60 %, serious 25 %, critical aus) und bei verspäteten Kamerabildern (je × 0,7, Erholung 1 % je Bild) (E48). **Offen:** Messung im 5-Minuten-Scan.
- [ ] Feinschliff nach Scanende in der App
  - 18.12.2026: `Trainer/ScanRefiner.swift` trainiert die Instant-Splats an den Keyframes (Arbeitsbreite 480 px, 30 s, 1 min oder 3 min), GPU nur nach bestandenem Selbsttest gegen die CPU, sonst CPU; Ergebnis `trained_splats.ply` und `refinement.json` im Scan-Ordner (E45). Die App bietet ihn nach jedem Scan an, der Viewer zeigt danach das trainierte Ergebnis. **Offen:** erster Lauf auf dem iPhone, Messung von Zeit, dB und Wärme.
  - 19.12.2026: Feinschliff mit 960 px (Raum) oder 1920 px (Bauteil), Splats vorher in dieser Breite neu gesetzt, Ausschnitte mitwachsend, Bilder nur als fp16 auf der GPU (E60). Synthetischer Raum bei gleicher Zeit etwa +0,5 dB, bei gleicher Schrittzahl +1,5 dB.
- [ ] Scan-Hinweise während der Aufnahme
  - 18.12.2026: `Capture/ScanAdvisor.swift` mit Hinweisen „Langsamer bewegen“, „Mehr Licht“, „Mehr Struktur“, „Abstand“ und „Weitergehen“, entprellt (E44). **Offen:** Schwellen mit echten Scans prüfen.
- **Abnahme:** Tracking bleibt flüssig; Feinschliff nach Scanende höchstens 60 s; kein Thermik-Status „serious" in einem 5-Minuten-Scan.

### M7 Neural Engine
- [ ] Prompt Depth Anything Small nach Core ML konvertieren, INT8- und palettisierte Varianten messen
  - 19.12.2026: offen, braucht coremltools auf dem Mac und die Lizenzklärung; die Schnittstelle `DepthBackend` nimmt das Modell später auf.
- [ ] Lizenz der Small-Transparent-Variante klären, dann ggf. einbauen
- **Abnahme:** Tiefe pro Keyframe schneller als die Keyframe-Rate; messbarer Gewinn an dünnen Kanten, Profilen und Glas.

### M8 Export und Werkzeuge
- [ ] .ply (Y oben oder COLMAP), .spz, glTF mit `KHR_gaussian_splatting`, Nerfstudio-Datensatz, Quest-Preset
  - 18.12.2026: `Export/SplatExporter.swift`, `SPZ.write` (Version 3, eigener gzip-Kompressor), `GLTFSplat` (.glb nach der ratifizierten Erweiterung), Quest-Preset mit 500 000 Splats nach Anteil am Bild; Exportfenster im Viewer mit Teilen (E46). Messung in `Bench/README.md`. Datensatz als .zip aus der Scanliste teilen (`ZipWriter`, geprüft mit Python `zipfile`). 22.12.2026: dazu COLMAP-Datensatz (`ColmapDataset`, E68), geprüft mit pycolmap. **Offen:** Öffnen in SuperSplat und auf der Quest 3 prüfen.
- [ ] Boden auf Y = 0, Achsausrichtung am Grundriss, Kontrollmaß
  - 18.12.2026: Boden und Wandrichtung aus den flachen Splats geschätzt, Drehung samt SH-Koeffizienten (E46). Kontrollmaß im Viewer (E47); Wand antippen im Messmodus legt die Achse für Exporte fest. 19.12.2026: ARKit-Ebenen in `planes.json` als zweite Quelle (E52). **Offen:** Prüfung mit echten Räumen.
- [ ] Messen, Schnittbox, gespeicherte Ansichten
  - 18.12.2026: Messen von Punkt zu Punkt und Kontrollmaß im Viewer (`Renderer/SplatPicker.swift`, E47): Treffer bei halber aufsummierter Deckkraft, Maße und Maßstab je Scan in `measurements.json`, Exporte übernehmen den korrigierten Maßstab. Schnittbox mit Grundriss-Voreinstellung und gespeicherte Ansichten samt Schnitt in `views.json`. **Offen:** Messung an einer Referenzstrecke auf dem iPhone.
- **Abnahme:** Dateien öffnen fehlerfrei in SuperSplat und auf der Quest 3; Messung auf der Referenzstrecke unter 1 % Abweichung.

### M9 Veröffentlichung im App Store
- [ ] Checkliste [`APP-STORE.md`](APP-STORE.md) vollständig
- [ ] TestFlight-Betatest
- [ ] Einreichung und Freigabe
- **Abnahme:** App ist im App Store kostenlos verfügbar.

## Phase 2 und Forschungsspur

- [ ] **F1 Ohne LiDAR:** Tiefe aus Depth Anything V2 Small (Core ML, Apache 2.0) als Startwert, Maßstab über ARKit. Abnahme: Abstand zur LiDAR-Variante gemessen, Ziel unter 1 dB.
- [ ] **F2 Fotosammlungen:** Vorhersage-Netz für Posen und Geometrie, zuerst auf dem Mac. Abnahme: 20–100 Fotos ergeben eine begehbare Szene, gemessen gegen COLMAP plus Desktop-3DGS.
- [ ] **F3 Filmszenen:** Kamerafahrt, Brennweite pro Bild, bewegte Personen maskieren. Abnahme: Kulisse einer gemeinfreien Filmszene als begehbarer Splat.
- [ ] **F4 Destillation:** kleine Vorhersage-Modelle für die Neural Engine (Vorlage Distill3R). Abnahme: F2 läuft vollständig auf dem iPhone.
- [ ] **F5 Engines:** glTF mit Normalen, Kollisionsnetz und Kacheln. Abnahme: Szene lädt in Unreal Engine, PlayCanvas und Blender, eine Spielfigur läuft auf dem Kollisionsnetz.
- [ ] **F6 Veröffentlichung:** offener Benchmark, Preprint, Quellcode des Trainers. Abnahme: alle Zahlen des Papers sind nachrechenbar.
- [ ] **F7 Gelernter Optimierer:** LiDAR-Start plus gelernter Optimierer, klein genug für die Neural Engine; Training auf ScanNet++ mit SceneSplat-7K als Ziel, Nachtraining mit eigenen Scans. Abnahme: schneller als der handoptimierte Feinschliff aus M5 bei gleicher Qualität.
- [ ] **F8 Unsicherheit pro Splat:** gemessen/geschätzt anzeigen, Maße mit Toleranz.
