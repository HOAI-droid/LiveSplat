# LiveSplat

Fotorealistische Gaussian Splats in nahezu Echtzeit, direkt auf dem iPhone. LiveSplat trainiert das 3D-Modell schon während des Scannens, weil die Geometrie vom LiDAR gemessen statt aus Bildern errechnet wird. Ergebnisse sind metrisch korrekt und liegen in Standardformaten vor (.ply, .spz, glTF `KHR_gaussian_splatting`).

LiveSplat ist zugleich ein Forschungsprojekt und soll kostenlos im App Store erscheinen.

## Status

Konzeptphase abgeschlossen (18.12.2026). Als Nächstes folgt Meilenstein M0: Grundgerüst und Messplatz.

## Dokumentation

- [Konzept](docs/KONZEPT.md)
- [Roadmap](docs/ROADMAP.md)
- [Entscheidungen](docs/ENTSCHEIDUNGEN.md)
- [App-Store-Checkliste](docs/APP-STORE.md)
- [Drittanbieter und Lizenzen](THIRD_PARTY.md)

## Voraussetzungen

- Mac mit Apple-Chip und aktuellem Xcode
- iPhone mit LiDAR (Pro-Modelle), Zielgerät iPhone 16 Pro
- Apple Developer Program für TestFlight und App Store
