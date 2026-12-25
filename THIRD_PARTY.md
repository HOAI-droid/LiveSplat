# Drittanbieter-Bausteine und Lizenzen

Jede Abhängigkeit, jedes Modell und jeder Datensatz wird hier eingetragen, bevor er ins Projekt kommt. Spalte „Build": **App Store** = darf in den öffentlichen Build, **Forschung** = nur Forschungs-Build.

Lizenzangaben gelesen am 18.12.2026 auf den Repo-Seiten bzw. als Lizenz-Tag auf Hugging Face. Vor dem Einbau die LICENSE-Datei der konkret genutzten Version prüfen.

## Code

| Baustein | Zweck | Lizenz | Build | Status |
| --- | --- | --- | --- | --- |
| [msplat](https://github.com/rayanht/msplat) | Trainer-Basis (Metal-Kernels) | Apache 2.0 | App Store | geprüft; offiziell nur macOS 14+, iOS-Port nötig |
| [MetalSplatter](https://github.com/scier/MetalSplatter) | Referenz für Viewer und Dateiformate | MIT | App Store | geprüft |
| [spz](https://github.com/nianticlabs/spz) | Formatbeschreibung für den eigenen .spz-Leser (Stand Commit 467602e, Version 4 nach README vom 19.12.2026); Code nicht eingebunden (E27, E49) | MIT | App Store | geprüft |
| [Zstandard, RFC 8878](https://www.rfc-editor.org/rfc/rfc8878) | Spezifikation für den eigenen ZSTD-Decoder (.spz Version 4); kein Code übernommen (E49) | IETF-Text, informativ | App Store | geprüft |
| [Prompt Depth Anything (Code)](https://github.com/DepthAnything/PromptDA) | Vorlage für Konvertierung | Apache 2.0 | App Store | geprüft |

## Werkzeuge

Laufen nur auf dem Entwicklungsrechner, nichts davon landet in der App.

| Werkzeug | Zweck | Lizenz | Build | Status |
| --- | --- | --- | --- | --- |
| [XcodeGen](https://github.com/yonaskolb/XcodeGen) | erzeugt `LiveSplat.xcodeproj` aus `project.yml` | MIT | nicht im Produkt | geprüft, Version 2.44.1 |
| [Brush](https://github.com/ArthurBrussee/brush) | Desktop-Referenz: trainiert Splats aus dem Nerfstudio-Datensatz eines Scans auf dem Mac (nach `livesplat-bench poses`), nicht eingebunden | Apache 2.0 | nicht im Produkt | geprüft (README, 20.12.2026) |
| [python-zstandard](https://github.com/indygreg/python-zstandard) | erzeugt die ZSTD-Testdateien (`Scripts/fixtures/make_zstd_fixtures.py`) | BSD-3-Clause | nicht im Produkt | geprüft, Version 0.26.0 |
| [pycolmap](https://github.com/colmap/colmap) | einmalige Prüfung des COLMAP-Exports (E68), nicht eingebunden | BSD-3-Clause | nicht im Produkt | Version 4.2.1 |

## Modelle

Diese Tabelle ist mit `Packages/LiveSplatCore/Sources/LiveSplatCore/Models/model-registry.json` verknüpft: Name und Build-Spalte müssen übereinstimmen, sonst bricht der Build ab (E18).

| Modell | Zweck | Lizenz | Build | Status |
| --- | --- | --- | --- | --- |
| [Prompt Depth Anything Small](https://huggingface.co/depth-anything/prompt-depth-anything-vits) | LiDAR-Tiefe verdichten (Phase 1) | Apache 2.0 | App Store | geprüft (Hugging-Face-Tag) |
| Prompt Depth Anything Small-Transparent | Tiefe an Glas und Fenstern | nicht angegeben, nachtrainiert auf dem HAMMER-Datensatz | offen | **vor Einbau klären** |
| [Depth Anything V2 Small, Core ML](https://huggingface.co/apple/coreml-depth-anything-v2-small) | Tiefe ohne LiDAR (F1) | Apache 2.0 | App Store | geprüft |
| [DepthPro2-B, Core ML](https://huggingface.co/twn39/DepthPro2-B-CoreML) | metrische Tiefe ohne LiDAR | Apple AMLR, nur nichtkommerzielle Forschung | Forschung | nicht für den App Store |
| [Learn2Splat](https://autonomousvision.github.io/learn2splat/) | Vorlage gelernter Optimierer (F7) | nicht angegeben | offen | klären |
| [SHARP](https://github.com/apple/ml-sharp) | Einzelfoto zu Splats (Phase 2) | Code: Apple Sample Code License. Modell: Apple ML Research Model License, nur nicht kommerzielle Forschung, keine Produktentwicklung (gelesen 25.12.2026) | Forschung | nicht für den App Store |

## Datensätze

| Datensatz | Zweck | Bedingungen | Build | Status |
| --- | --- | --- | --- | --- |
| [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/) | Training F7, Benchmark | Zugang auf Antrag, Nutzungsbedingungen beachten | Forschung | Antrag stellen |
| [ARKitScenes](https://github.com/apple/ARKitScenes) | Messung von Ausrichtung und Training mit echten LiDAR-Aufnahmen (E63, E64), Training F7 | eigene Apple-Lizenz (LICENSE im Repo, gelesen am 22.12.2026): nicht kommerziell erlaubt | Forschung | nur zum Messen auf dem Entwicklungsrechner, nichts davon im Repo oder in der App |
| [SceneSplat-7K](https://arxiv.org/html/2503.18052v2) | fertige 3DGS-Zielmodelle | Lizenzen je Quelldatensatz | Forschung | klären |

Modelle, die auf Datensätzen mit Forschungsbedingungen trainiert sind, bleiben im Forschungs-Build, solange die Bedingungen den App Store nicht ausdrücklich erlauben.
