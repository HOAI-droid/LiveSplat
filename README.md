# LiveSplat

Fotorealistische Gaussian Splats in nahezu Echtzeit, direkt auf dem iPhone. LiveSplat trainiert das 3D-Modell schon während des Scannens, weil die Geometrie vom LiDAR gemessen statt aus Bildern errechnet wird. Ergebnisse sind metrisch korrekt und liegen in Standardformaten vor (.ply, .spz, glTF `KHR_gaussian_splatting`).

LiveSplat ist zugleich ein Forschungsprojekt und soll kostenlos im App Store erscheinen.

## Status

Meilenstein M0 (Grundgerüst und Messplatz) in Arbeit, Stand 18.12.2026.

## Dokumentation

- [Konzept](docs/KONZEPT.md)
- [Roadmap](docs/ROADMAP.md)
- [Entscheidungen](docs/ENTSCHEIDUNGEN.md)
- [App-Store-Checkliste](docs/APP-STORE.md)
- [Drittanbieter und Lizenzen](THIRD_PARTY.md)

## Voraussetzungen

- Mac mit Apple-Chip und Xcode 26 oder neuer
- iPhone mit LiDAR (Pro-Modelle), Zielgerät iPhone 16 Pro
- Apple Developer Program für TestFlight und App Store

## Loslegen

1. `Config/Local.xcconfig.example` nach `Config/Local.xcconfig` kopieren, Team-ID und Bundle-ID eintragen.
2. `LiveSplat.xcodeproj` in Xcode öffnen, Schema „LiveSplat" (App Store) oder „LiveSplat Research" wählen.
3. Tests des Kerns: `cd Packages/LiveSplatCore && swift test`, Benchmark: siehe [`Bench/README.md`](Bench/README.md).
