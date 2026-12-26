# Texte und Angaben für App Store Connect

Entwurf vom 18.12.2026. Zeichenlimits von Apple in Klammern. Die Längen sind geprüft (Skript am Ende).

## Grunddaten

| Feld | Wert |
| --- | --- |
| Name (30) | LiveSplat |
| Untertitel (30) | 3D-Räume mit LiDAR scannen |
| Primäre Kategorie | Foto und Video |
| Sekundäre Kategorie | Produktivität |
| Preis | kostenlos, keine In-App-Käufe |
| Datenschutz-URL | `https://hoai-droid.github.io/livesplat/datenschutz` (nach Freischalten von GitHub Pages) |
| Support-URL | `https://hoai-droid.github.io/livesplat/support` |
| Copyright | 2026 [Name] |

## Werbetext (170)

Scanne Räume und Bauteile mit dem LiDAR-Sensor. Das iPhone berechnet daraus in Minuten ein fotorealistisches 3D-Modell, ganz ohne Cloud.

## Beschreibung (4000)

LiveSplat macht aus deinem iPhone einen 3D-Scanner für Räume und Gegenstände. Nach der Aufnahme berechnet es das Modell als Gaussian Splats: fotorealistisch, im richtigen Maßstab und ohne Upload.

SCANNEN
• Farbige Punkte zeigen, welche Stellen schon gut erfasst sind
• Hinweise, wenn du zu schnell bist oder das Licht nicht reicht
• Später weiter scannen: fehlende Stellen einfach nachnehmen

BERECHNEN
• Startet nach dem Scan von selbst, das Modell öffnet sich nach kurzer Zeit
• Wird schärfer, während du dich darin umsiehst
• Kamerapositionen werden aus den Bildern genau bestimmt, Belichtung wird ausgeglichen
• Personen, die durchs Bild laufen, werden ausgeblendet
• Fertige Modelle nachschärfen, alte und neue Version vergleichen

MESSEN
• Strecken durch Antippen messen, mit Angabe der Toleranz
• Punkte rasten spürbar an Flächen, Kanten und Ecken ein und lassen sich mit Lupe verschieben
• Kontrollmaß eintragen, z. B. eine Türbreite, für noch genauere Werte

ANSEHEN UND ZUSCHNEIDEN
• Das Modell in echter Größe ins eigene Zimmer stellen
• Im Raum stehen, umsehen und hindurchgehen, oder das Modell von außen drehen
• Laufen mit dem Daumen oder per Tipp auf den Boden
• Objekte mit einem Tipp freistellen, oder mit Kreis, Rechteck, Quader und Zylinder zuschneiden
• Schnittbox und Grundriss-Ansicht
• Ansichten für Scan-Qualität und Vergleich mit den Fotos
• Ansichten speichern

EXPORTIEREN IN STANDARDFORMATEN
• .ply, .spz und glTF (KHR_gaussian_splatting)
• Texturiertes 3D-Netz als GLB, USDZ, OBJ oder STL
• Boden auf Höhe null und Wände an den Achsen ausgerichtet
• Voreinstellung für Meta Quest
• Datensatz als .zip für Nerfstudio, COLMAP und andere Werkzeuge am Computer

PRIVAT
• Keine Cloud, kein Konto, keine Werbung, kein Tracking
• Deine Scans bleiben auf dem iPhone, bis du sie selbst teilst

LiveSplat ist ein kostenloses, nicht kommerzielles Forschungsprojekt.

Voraussetzung: iPhone mit LiDAR-Sensor (Pro-Modelle). Empfohlen: iPhone 15 Pro oder neuer.

## Schlüsselwörter (100, durch Komma getrennt)

3D,Scanner,LiDAR,Gaussian,Splat,Raum,Messen,Aufmaß,Modell,ply,spz,glTF,Quest,Fotogrammetrie

## Neuerungen (erste Version)

Erste Version: Scan mit LiDAR, Berechnung auf dem iPhone, Messen, Schnittbox und Export als .ply, .spz, glTF und texturiertes 3D-Netz.

## App-Datenschutz (Fragebogen)

- „Erfasst du oder deine Drittanbieter Daten von dieser App?“ → **Nein, wir erfassen keine Daten.**
- Begründung: keine Netzwerkverbindungen, keine SDKs, Daten verlassen das Gerät nur über das Teilen-Menü auf Wunsch des Nutzers. Das gilt laut Apple nicht als Erfassung.
- Tracking: nein.

## Altersfreigabe (Fragebogen)

Alle Fragen zu Gewalt, Sexualität, Glücksspiel, Drogen, Horror usw. mit „Keine“ beantworten. Kein uneingeschränkter Webzugriff, keine nutzergenerierten Inhalte, die mit anderen geteilt werden, kein Chat. Ergebnis: **4+**.

## Hinweise für die Prüfung (App Review Notes)

Englisch, weil die Prüfer meist englisch arbeiten:

> LiveSplat creates 3D Gaussian splat models from LiDAR scans entirely on device. It requires an iPhone with a LiDAR sensor (Pro models). On devices without LiDAR the app shows an explanation instead of the scan button. No account or login is needed. The interface is in German. To test: tap the record button, walk slowly around a room for 30–60 seconds, tap it again to stop, then wait while the model is computed (about five minutes; "Jetzt fertigstellen" ends it earlier). The viewer opens by itself. There you can try the ruler (measure), the scissors (crop) and "Exportieren" (export). The app makes no network connections and collects no data.

## Englische Fassung

**Subtitle:** Scan rooms in 3D with LiDAR

**Promotional text:** Scan rooms and objects with LiDAR. Your iPhone turns them into a photorealistic 3D model within minutes, no cloud.

**Description:** LiveSplat turns your iPhone into a 3D scanner for rooms and objects. After the capture it computes the model as Gaussian splats: photorealistic, true to scale and never uploaded.

SCAN • colored dots show which areas are covered well • hints when you move too fast or light is too low

COMPUTE • starts by itself after the scan, with a preview; you choose how long • camera positions are found from the images, exposure is evened out • people walking through the picture are left out • finished models can be sharpened with more time

MEASURE • tap two points to measure in metres • enter a reference length, e.g. a door width, for even better accuracy

VIEW AND CROP • stand inside the room, look around and walk through, or orbit from outside • crop box and floor plan view • saved views

EXPORT TO STANDARD FORMATS • .ply, .spz and glTF (KHR_gaussian_splatting) • textured 3D mesh as GLB, USDZ, OBJ, or STL • floor at zero, walls aligned to the axes • Meta Quest preset • dataset as .zip for Nerfstudio, COLMAP and other desktop tools

PRIVATE • no cloud, no account, no ads, no tracking • your scans stay on your iPhone until you share them

LiveSplat is a free, non-commercial research project. Requires an iPhone with LiDAR (Pro models); iPhone 15 Pro or newer recommended.

**Keywords:** 3D,scanner,LiDAR,gaussian,splat,splatting,room,measure,model,ply,spz,glTF,Quest,photogrammetry,AR

## Screenshots (6,9-Zoll-Pflichtgröße 1320 × 2868)

1. Scan mit Abdeckungspunkten und Hinweis
2. Fertiges Modell im Viewer
3. Messen mit Kontrollmaß
4. Schnittbox oder Grundriss
5. Export-Dialog mit Formaten
6. Scanliste

Erst auf dem iPhone möglich (Simulator hat kein LiDAR).

## Prüfung der Längen

```bash
python3 -c "import re,sys;t=open('docs/STORE-TEXTE.md').read();print(len('3D-Räume mit LiDAR scannen'), len(re.search(r'## Werbetext \(170\)\n\n(.*)\n',t)[1]), len(re.search(r'## Schlüsselwörter.*\n\n(.*)\n',t)[1]))"
```
