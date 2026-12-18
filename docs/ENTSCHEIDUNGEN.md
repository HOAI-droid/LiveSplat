# Entscheidungsprotokoll

Neue Einträge oben anfügen. Jede Entscheidung mit Datum, Begründung und dem, was sie ausschließt.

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
