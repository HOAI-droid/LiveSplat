# LiveSplat

Fotorealistische Gaussian Splats direkt auf dem iPhone. Nach dem Scan bestimmt LiveSplat die Kamerapositionen aus den Bildern, setzt Splats auf die vom LiDAR gemessenen Flächen und trainiert sie einige Minuten auf der GPU, ohne Cloud. Ergebnisse sind metrisch korrekt und liegen in Standardformaten vor (.ply, .spz, glTF `KHR_gaussian_splatting`).

LiveSplat ist zugleich ein Forschungsprojekt und soll kostenlos im App Store erscheinen.

## Status

Stand 22.12.2026: Umbau auf Qualität des fertigen Modells, siehe [Roadmap](docs/ROADMAP.md). Messwerte in [`Bench/README.md`](Bench/README.md). Der Stand davor liegt im Branch `backup/2026-12-22-vor-umbau`.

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
3. iPhone anschließen, oben als Ziel wählen, ▶ drücken. Schritt für Schritt: [`docs/IPHONE.md`](docs/IPHONE.md).
4. Tests des Kerns: `cd Packages/LiveSplatCore && swift test`, Benchmark: siehe [`Bench/README.md`](Bench/README.md).
