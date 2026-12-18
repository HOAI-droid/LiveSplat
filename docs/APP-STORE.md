# Checkliste App-Store-Veröffentlichung

LiveSplat wird kostenlos und nicht kommerziell veröffentlicht. Die Punkte gehören von Anfang an ins Projekt (M0), damit am Ende nichts umgebaut werden muss.

Stand 18.12.2026 (M0): Die Punkte im Code sind angelegt und abgehakt, Konto, Bundle-ID und Store-Angaben fehlen noch. Fundorte: `App/Resources/Info.plist`, `App/Resources/PrivacyInfo.xcprivacy`, `App/Sources/InfoView.swift` (Lizenzseite), `Packages/LiveSplatCore/Sources/LiveSplatCore/Capture/DeviceSupport.swift` (LiDAR), `.../SplatModel/SplatBudget.swift` (Speicher), `Scripts/check-model-registry.sh` (Registry).

Das Privacy Manifest nennt Gründe für UserDefaults (CA92.1), freien Speicherplatz (E174.1), Dateizeitstempel (C617.1) und Zeitmessung (35F9.1). Seit M1 genutzt: freier Speicherplatz vor dem Scan und Erstelldatum der Scans (`ScanStorage`). UserDefaults und Zeitmessung noch nicht. Vor der Einreichung mit dem tatsächlich genutzten Code abgleichen.

Seit M1 ist der Dokumente-Ordner in der Dateien-App sichtbar (`UIFileSharingEnabled`, `LSSupportsOpeningDocumentsInPlace`), damit Scans auf Mac oder PC kopiert werden können.

## Konto und Rahmen
- [ ] Mitgliedschaft im Apple Developer Program (99 € pro Jahr). Als Einzelperson erscheint der eigene Name als Verkäufer im App Store.
- [ ] In App Store Connect den Händlerstatus nach dem EU-Gesetz über digitale Dienste (DSA) angeben. Für eine kostenlose, nicht kommerzielle App vermutlich „kein Händler", vor der Einreichung prüfen.
- [ ] Bundle-ID festlegen und App-ID anlegen, Capability „Increased Memory Limit" beantragen (wird nicht vorausgesetzt).

## Gerät und Funktionen
- [x] `UIRequiredDeviceCapabilities` mit `arkit`.
- [x] LiDAR lässt sich im App Store nicht als Voraussetzung festlegen. Die App prüft zur Laufzeit `ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)` und zeigt auf Geräten ohne LiDAR einen klaren Hinweis, bis F1 (ohne LiDAR) fertig ist.
- [x] Verfügbaren Speicher zur Laufzeit mit `os_proc_available_memory()` prüfen und das Splat-Budget anpassen.

## Datenschutz
- [x] `NSCameraUsageDescription` im Info.plist (ARKit nutzt die Kamera).
- [ ] Falls Exporte in die Fotomediathek gehen: `NSPhotoLibraryAddUsageDescription`.
- [x] Privacy Manifest `PrivacyInfo.xcprivacy` mit den Gründen für genutzte „Required Reason APIs" (z. B. freier Speicherplatz, Dateizeitstempel, UserDefaults).
- [ ] App-Datenschutzangaben in App Store Connect: alles läuft lokal, ohne Analyse-Tools → „Keine Daten erfasst".
- [ ] Datenschutzerklärung als URL (z. B. GitHub Pages).

## Lizenzen
- [ ] Nur Bausteine mit Freigabe „App Store" aus [`THIRD_PARTY.md`](../THIRD_PARTY.md) im Release-Build.
- [x] Lizenzseite in der App mit allen Pflichthinweisen (MIT, Apache 2.0).
- [x] Modell-Registry: Build schlägt fehl, wenn ein Forschungsmodell im App-Store-Build landet.

## Einreichung
- [x] Exportkonformität: `ITSAppUsesNonExemptEncryption = NO`, solange keine eigene Verschlüsselung genutzt wird.
- [ ] Altersfreigabe-Fragebogen, Kategorie (z. B. Foto und Video oder Produktivität).
- [ ] Screenshots, Beschreibung, Support-URL.
- [ ] Größe des App-Pakets prüfen; größere Modelle bei Bedarf über Background Assets nachladen.
- [ ] TestFlight-Betatest vor der Einreichung.
