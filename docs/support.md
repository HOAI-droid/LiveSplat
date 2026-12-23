---
title: LiveSplat – Hilfe
---

# LiveSplat – Hilfe und Kontakt

LiveSplat erzeugt aus einem LiDAR-Scan mit dem iPhone fotorealistische 3D-Modelle (Gaussian Splats) und exportiert sie als .ply, .spz oder glTF oder als texturiertes 3D-Netz (GLB, USDZ, OBJ, STL).

## Voraussetzungen

- iPhone mit LiDAR-Sensor (iPhone 12 Pro oder neuer, Pro-Modelle) und iOS 26 oder neuer.
- Empfohlen: 8 GB Arbeitsspeicher (iPhone 15 Pro, 16 Pro oder neuer).

## Tipps für gute Scans

- Gleichmäßiges, helles Licht. Direktes Sonnenlicht und starke Spiegelungen vermeiden.
- Langsam gehen und das iPhone ruhig führen. Die Hinweise in der App zeigen, wenn es zu schnell oder zu dunkel ist.
- Seitwärts gehen statt auf der Stelle drehen. Jede Stelle aus mehreren Richtungen aufnehmen, Abstand 0,5 bis 3 m.
- Orange Punkte brauchen noch Bilder aus einer anderen Richtung. Gelbe sind oft genug fotografiert, aber von zu weit weg oder verwackelt: näher herangehen und ruhig halten. Grüne sind gut erfasst.
- Am Ende wieder am Anfang ankommen.
- Nach dem Scan die App geöffnet lassen, bis das Modell berechnet ist. „Hoch (15 min)“ wird schärfer. Im Hintergrund pausiert die Berechnung.

## Nachschärfen

Ist das Modell noch zu weich, rechnet „Nachschärfen“ am fertigen Modell weiter (+2, +5 oder +15 min): im Viewer über den Zauberstab oben, oder den Scan in der Liste gedrückt halten. Das geht mehrmals, der Gewinn wird jedes Mal kleiner. Das bisherige Modell wird nur ersetzt, wenn das neue die Fotos besser trifft. Maße und gespeicherte Ansichten bleiben. Verwackelte Fotos und Stellen, die nicht aufgenommen wurden, verbessert es nicht.

## Personen ausblenden

Ist „Personen ausblenden“ an (Standard), sucht die App nach dem Scan in jedem Foto nach Personen und lässt sie beim Berechnen weg. Fotos und Poster von Menschen an der Wand sollen erhalten bleiben.

- Eine Stelle, vor der immer jemand stand, bleibt leer. Sie braucht mindestens ein paar Bilder ohne die Person.
- Schatten und Spiegelbilder von Personen können sichtbar bleiben.
- **Die Fotos selbst werden nicht verändert.** Wer den Datensatz teilt, teilt auch Fotos, auf denen Personen zu sehen sind.
- Schon berechnete Modelle ändern sich erst mit „Neu berechnen (von vorn)“.

## Ansehen

Räume öffnen von innen, Bauteile von außen. Doppeltippen führt zurück zum Start.

- **Laufen (nur Räume):** Der Joystick unten links bewegt dich auf gleicher Höhe. Mit dem anderen Daumen daneben wischen heißt umsehen. Ein Tipp auf den Boden geht dorthin.
- **Umkreisen:** Der Knopf mit den Pfeilen wechselt zur Ansicht von außen, der Knopf mit der Figur zurück.
- **Zwei Finger** verschieben, auf- und zuziehen geht vor und zurück oder zoomt.

Der runde Knopf rechts über der Leiste schaltet die Darstellung um:

- **Scan-Qualität:** Grün passt gut zu den Fotos, Rot weicht ab, Violett wurde kaum fotografiert. Rot wird oft durch Nachschärfen besser, Violett nur durch einen neuen Scan, der dort länger hinsieht.
- **Foto-Vergleich:** links das Foto, rechts das Modell vom selben Ort. Ziehen verschiebt die Grenze.
- **Overdraw:** wie viele Schichten je Pixel gezeichnet werden. Rot kostet am meisten Zeit.

## Zuschneiden

Über die Schere. Was wegfällt, wird zuerst rot, „Entfernen“ blendet es aus. Jeder Schritt lässt sich zurücknehmen, das Modell selbst bleibt vollständig. Exportiert wird nur, was sichtbar ist.

- **Vorschlag (nur Bauteile):** Die App sucht das Objekt und trennt es von der Unterlage. Mit den Reglern nachziehen.
- **Kreis, Rechteck:** aufs Bild ziehen, danach drehen und aus einer anderen Richtung noch einmal ziehen.
- **Quader, Zylinder:** Größe, Höhe und Lage mit den Reglern einstellen. Der Zylinder passt zu runden Dingen auf einem Tisch.
- **Umkehren** entfernt das Innere statt des Äußeren.

## Messen

Im Viewer das Lineal wählen und zwei Punkte antippen. Für genaue Werte einmal ein bekanntes Maß messen (zum Beispiel eine Türbreite) und als Kontrollmaß eintragen.

## Exportieren

- **.spz:** klein, gut zum Teilen und für Web-Viewer.
- **.ply:** Standardformat für Desktop-Werkzeuge.
- **glTF (.glb):** mit der Erweiterung `KHR_gaussian_splatting`.
- **Quest-Preset:** begrenzt das Modell auf 500.000 Splats.
- **Datensatz (.zip):** zum Weitertrainieren am Computer. Den Scan in der Liste gedrückt halten, „Datensatz teilen“, dann das Format wählen: „Nerfstudio“ (alles, auch Tiefe) oder „COLMAP“ (Bilder, Kameras, Startpunkte). Erst nach dem Berechnen teilen, dann sind die korrigierten Kamerapositionen enthalten.

### Kann ich das Modell in Blender, CAD oder für den 3D-Druck verwenden?

Ja. Im Export oben „3D-Netz“ wählen. GLB passt für Blender, SketchUp, Rhino und Spiele-Engines, USDZ für iPhone, iPad und Mac, OBJ (als .zip mit Textur) für fast jedes 3D-Programm und STL für CAD und 3D-Druck, dort ohne Farbe und in Millimetern. Ein vorheriger Zuschnitt gilt auch hier. Das Netz ist ein maßstäbliches Abbild, kein bearbeitbares CAD-Modell. Glas, Spiegel und sehr dünne Teile zeigt es schlechter als die Splats. Es geht nur mit eigenen Scans, weil die Textur aus den Fotos kommt. „Große Flächen glätten“ nimmt Wänden, Böden und Tischen die Dellen aus der Messung; für flache Reliefs ausschalten.

## Häufige Fragen

**Werden meine Scans hochgeladen?** Nein. Alles bleibt auf dem iPhone. Siehe [Datenschutzerklärung](datenschutz.md).

**Wo finde ich meine Scans?** In der Dateien-App unter „Auf meinem iPhone › LiveSplat › Scans“.

**Die App meldet, dass kein LiDAR vorhanden ist.** Geräte ohne LiDAR werden in einer späteren Version unterstützt.

## Kontakt

Fehler und Wünsche bitte als Issue im Projekt melden oder per E-Mail an [Kontaktadresse eintragen].
