# Entscheidungsprotokoll

Neue Einträge oben anfügen. Jede Entscheidung mit Datum, Begründung und dem, was sie ausschließt.

## 18.12.2026 – M1 Capture-App

| Nr. | Entscheidung | Begründung | Folge |
| --- | --- | --- | --- |
| E21 | Datensatz im Nerfstudio-Format: Bilder in Sensororientierung (Querformat), `transform_matrix` = ARKit-`camera.transform` unverändert, `PINHOLE` ohne Verzeichnung, Intrinsik pro Bild, Tiefe als 16-bit-PNG in Millimetern, Konfidenz als Zusatzfeld `confidence_file_path`, Startpunkte in `sparse_pc.ply` | ARKit-Kamerakoordinaten sind die OpenGL-Konvention, die Nerfstudio erwartet: keine Achsumrechnung, keine Fehlerquelle. Intrinsik pro Bild, weil sie sich mit dem Fokus leicht ändert. Splatfacto und Brush lesen das Format direkt. | Am PC die Normalisierung abschalten (siehe `Bench/README.md`), sonst gehen Maßstab und Lage verloren. Verzeichnung der Linse wird nicht korrigiert, M1 misst, ob das reicht. |
| E22 | Fokus wird zusammen mit Belichtung und Weißabgleich nach einer Sekunde fixiert (Ergänzung zum Konzept) | Mit dem Fokus ändert sich die Brennweite (Focus Breathing). Eine feste Intrinsik ist für Training und Maßhaltigkeit wichtiger als Nachfokussieren. | Beim Bauteil-Modus aus der späteren Arbeitsdistanz starten. Falls Nahaufnahmen unscharf werden, kommt eine Fokus-Option. |
| E23 | Keyframe-Fenster hält nur das bisher beste Bild; Unschärfe aus der Posen-Differenz zweier Bilder (Drehung und Verschiebung) mal Belichtungszeit, Grenze 2 px; Kantenmaß auf der CPU (Laplace-Varianz auf jedem 8. Pixel) | Höchstens ein ARKit-Frame im Selektor, so läuft der Kamerapuffer nie leer. Gemessen: 0,17 ms pro Bild für Kantenmaß und Auswahl bei 1920 × 1440 (Linux, x86), also kein GPU-Kernel nötig. Das Konzept sah die GPU vor. | Ohne Vorgänger-Pose kann ein Bild nie Keyframe werden. Die App zeigt „langsamer bewegen", wenn ein Fenster ganz unscharf war. Grenzwerte werden auf dem Gerät nachgemessen. |
| E24 | Scans liegen unter Dokumente/Scans und sind in der Dateien-App sichtbar | Einfachster Weg, Datensätze auf Mac und PC zu bringen, ohne eigenen Export-Dialog. | Teilen-Funktion und Export kommen mit M8. |
| E25 | Tiefe und Konfidenz als PNG ohne Kompression, eigener Kodierer | Keine Abhängigkeit, auf allen Plattformen testbar, jedes Werkzeug liest es. Bei 256 × 192 sind es rund 100 kB pro Karte. | Bei Speichermangel später komprimieren (Apple: ImageIO). |

## 18.12.2026 – M0 Grundgerüst

| Nr. | Entscheidung | Begründung | Folge |
| --- | --- | --- | --- |
| E15 | Deployment Target iOS 26.0 und macOS 26.0, Swift 6.2 (Xcode 26) | Jedes iPhone mit 8 GB (ab iPhone 15 Pro) bekommt iOS 26, es fällt also kein Zielgerät weg. Dafür stehen Metal 4 (neue Command-Buffer und Argument Tables, Tensoren und ML direkt in Shadern) und die MetalFX-Neuerungen (Frame-Interpolation, Hochskalierung mit Entrauschen) ohne `#available`-Zweige zur Verfügung. Das betrifft genau Trainer, Renderer und Neural-Engine-Pfad. | Wer auf iOS 18 bleibt, kann die App nicht laden. msplat (macOS 14+) wird beim Port ohnehin angepasst. |
| E16 | Xcode-Projekt mit XcodeGen aus `project.yml`, das erzeugte `LiveSplat.xcodeproj` liegt mit im Git | `project.yml` ist lesbar und konfliktarm. Das Projekt lässt sich auch ohne Mac erzeugen und prüfen. Das erzeugte Projekt im Git heißt: Xcode öffnet es sofort, ohne Zusatzwerkzeug. | Änderungen an Zielen und Einstellungen in `project.yml`, danach `xcodegen` und beide Dateien committen. Nicht in Xcode selbst ändern. |
| E17 | Zwei Build-Konfigurationen statt zwei Ziele: Debug/Release = App Store, Research = Forschung (eigene Bundle-ID `.research`, Swift-Bedingung `LIVESPLAT_RESEARCH`) | Ein Ziel, ein Quellstand. Die Flavor-Einstellung `LIVESPLAT_FLAVOR` steht in `Config/*.xcconfig`. | Archiv für den App Store nur mit dem Schema „LiveSplat" (Release). |
| E18 | Modell-Registry als JSON im Paket, geprüft beim Build | Die Build-Phase `Scripts/check-model-registry.sh` übersetzt die Prüfregeln aus dem Paket selbst und bricht ab, wenn (a) ein gebündeltes Modell für die Flavor nicht freigegeben ist, (b) eine Modelldatei im App-Paket liegt, die nicht in der Registry steht, (c) Registry und `THIRD_PARTY.md` nicht übereinstimmen oder (d) ein „App Store"-Modell keine freie Lizenz hat. Debug-Builds prüfen beim Start ein zweites Mal. | Neues Modell: erst `THIRD_PARTY.md`, dann `model-registry.json` mit `bundledResource`, dann die Datei. Ungeklärte Lizenzen („offen") sind in keinem Build erlaubt. |
| E19 | Benchmark als eigenes Swift-Paket `Bench/`, vergleicht nur Renderings mit Testbildern; SSIM exakt wie im 3DGS-Originalcode | Gleiche Messung für iPhone, Mac und RTX-PC; Zahlen direkt vergleichbar mit veröffentlichten Werten. Kein Python im Messweg. | Jede Methode liefert Renderings der Testbilder plus `meta.json`. LPIPS folgt später (F6). |
| E20 | Keine Abhängigkeiten von Drittanbietern in M0 | Kommandozeile, JSON und Tests gehen mit Foundation und Swift Testing. Jede Abhängigkeit kostet Lizenzprüfung und Pflege. | XcodeGen ist nur Entwicklungswerkzeug und steht in `THIRD_PARTY.md` unter „Werkzeuge". |

## 18.12.2026 – Konzeptphase

| Nr. | Entscheidung | Begründung | Folge |
| --- | --- | --- | --- |
| E1 | iOS zuerst, gebaut in Swift und Metal | Die größten Hebel sind Apple-spezifisch: Tile-Speicher und Imageblocks, SIMD-Group-Funktionen, MetalFX, Neural Engine, Kameraübergabe ohne Kopie. Rust/wgpu würde sie verdecken. | Android wäre später ein eigener Port der Kernels. |
| E2 | Training komplett auf dem iPhone | Ziel ist, dass jeder ohne teure Hardware arbeiten kann. Belege: Scantic (~1 min auf dem iPhone), PocketGS (unter 3 GB). | PC nur optional für Endqualität und Referenzen. |
| E3 | Phase 1 = Live-Scans von Orten und Bauteilen mit LiDAR | Größter Nutzen und schnellster Weg zu einem fertigen Produkt. | Fotos, alte Filme und iPhones ohne LiDAR folgen in Phase 2. |
| E4 | Geometrie wird gemessen, nicht gelernt | ARKit liefert metrische Posen, der LiDAR die Tiefe. Das spart die teuersten Schritte normaler Pipelines. | Startwerte aus verdichteter LiDAR-Tiefe. |
| E5 | Training während des Scans, Budget pro Kamerabild | Modell ist bei Scanende weitgehend fertig. | Vorschau hat Vorrang vor Training; Thermik-Regler kürzt zuerst das Training. |
| E6 | Phase 1 nutzt genau ein neuronales Netz: Prompt Depth Anything Small | Jedes weitere Netz kostet Zeit; VGGT, AnySplat, SHARP schätzen nur, was ARKit und LiDAR messen. | Eigene Core-ML-Konvertierung und Quantisierung nötig. |
| E7 | Flache Gaussians mit dem normalen 3DGS-Rasterizer | Bessere Geometrie und schnellere Konvergenz bei voller Kompatibilität. | Kein eigener 2DGS-Rasterizer. |
| E8 | Ausgabe nur in Standardformaten (.ply, .spz, glTF `KHR_gaussian_splatting`) | Jedes Ergebnis soll in jedem Splat-System und jeder Engine laufen. | Zusatzdaten (Normalen, Kollisionsnetz, Unsicherheit) nur optional. |
| E9 | msplat als Trainer-Basis, MetalSplatter als Referenz | Schnellste belegte Metal-Grundlagen, Lizenzen Apache 2.0 und MIT. | msplat muss nach iOS portiert werden. |
| E10 | Kostenlos und nicht kommerziell im App Store | Wunsch des Projektinhabers. | Zwei Builds: App Store nur frei lizenzierte Bausteine, Forschungs-Build mit allem. |
| E11 | Erhöhtes Speicherlimit wird beantragt, aber nicht vorausgesetzt | Apple garantiert es nur auf manchen Geräten; Berichte, dass es in App-Store-Builds nicht griff. | Budget unter 3 GB, Splat-Budget zur Laufzeit an `os_proc_available_memory()` anpassen. |
| E12 | Gelernter Optimierer ist Forschungsspur, nicht Phase 1 | Braucht Trainingsdaten, die erst entstehen (ScanNet++, eigene Scans). | F7 nach M5. |
| E13 | „Splats ersetzen 3D-Modelle" wird als Hypothese geprüft, nicht behauptet | Für reale Orte sind Splats überlegen, für Neuentwurf und CAD bleiben Meshes besser. | Hybride Szenen (Splat-Bestand plus Mesh-Entwurf). |
| E14 | Doku auf Deutsch, Code und Code-Kommentare auf Englisch | Übliche Praxis, erleichtert spätere Veröffentlichung des Codes. | Kann bei Bedarf geändert werden. |
