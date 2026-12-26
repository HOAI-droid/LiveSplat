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
- Nach dem Scan rechnet die App 1½ Minuten und öffnet dann das Modell. Bleibt es offen, wird es von selbst schärfer, bis es auch für den Export gut ist. Beim Drehen und Laufen wartet die Berechnung kurz, danach geht sie weiter.
- Die App muss dafür geöffnet bleiben, im Hintergrund pausiert die Berechnung.

## Weiter scannen

Fehlt etwas oder ist eine Stelle weich, lässt sich der Scan später ergänzen: im Viewer über den Zauberstab „Weiter scannen“, oder den Scan in der Liste gedrückt halten.

1. Zeig langsam eine Stelle, die schon im Scan ist. Die App zeigt ein Foto davon.
2. Sobald sie den Ort erkennt, geht die Aufnahme von selbst weiter. Die farbigen Punkte zeigen, was schon gut erfasst ist.
3. Nur die schwachen Stellen aufnehmen, dann beenden. Das Modell wird mit allen Fotos neu berechnet.

Am besten bei ähnlichem Licht. Ein Gegenstand, der inzwischen anders steht, wird unscharf. Maße, Schnitte und Ansichten bleiben erhalten.

## Versionen

Jede Berechnung behält das vorige Modell. Der Uhr-Knopf im Viewer wechselt zwischen beiden aus demselben Blickwinkel. Gefällt das ältere besser, „Diese verwenden“ tippen. Ältere Versionen löscht das Menü des Scans.

## Wie lange rechnen?

„Schnell (1½ min)“ ist voreingestellt. Das Modell sieht dann schon scharf aus, weil die App feine Strukturen aus den Fotos dazunimmt (**Fotodetails**, abschaltbar in den Einstellungen). Beim Bewegen nimmt sie diese zurück, damit das Bild flüssig bleibt. Für den Export zählen nur die Splats selbst: Solange unter dem Modell „Wird im Hintergrund schärfer“ steht, lohnt sich das Warten.

„Automatisch“ rechnet in Runden, bis eine weitere kaum noch etwas bringt. Merkt die App schon mitten in einer Runde, dass sie nichts bringt, bricht sie die Runde ab und behält das Modell davor. Nach jeder Runde ist das Modell gespeichert, du kannst jederzeit aufhören. Der **Messbericht** (Menü des Scans) zeigt danach Zeit, Speicher und Wärme und lässt sich teilen.

## Nachschärfen

Ist das Modell noch zu weich, rechnet „Nachschärfen“ am fertigen Modell weiter (+1½, +5 oder +15 min): im Viewer über den Zauberstab oben, oder den Scan in der Liste gedrückt halten. Das geht mehrmals, der Gewinn wird jedes Mal kleiner. Das bisherige Modell wird nur ersetzt, wenn das neue die Fotos besser trifft. Maße und gespeicherte Ansichten bleiben. Verwackelte Fotos und Stellen, die nicht aufgenommen wurden, verbessert es nicht.

## Personen ausblenden

Ist „Personen ausblenden“ an (Standard), sucht die App in jedem Foto nach Personen und lässt sie beim Berechnen weg. Fotos und Poster von Menschen an der Wand sollen erhalten bleiben.

- Eine Stelle, vor der immer jemand stand, bleibt leer. Sie braucht mindestens ein paar Bilder ohne die Person.
- Schatten und Spiegelbilder von Personen können sichtbar bleiben.
- **Die Fotos selbst werden nicht verändert.** Wer den Datensatz teilt, teilt auch Fotos, auf denen Personen zu sehen sind.
- Schon berechnete Modelle ändern sich erst mit „Neu berechnen (von vorn)“.

## Ansehen

Räume öffnen von innen, Bauteile von außen. Doppeltippen führt zurück zum Start.

- **Laufen (nur Räume):** Der Joystick unten links bewegt dich auf gleicher Höhe. Mit dem anderen Daumen daneben wischen heißt umsehen. Ein Tipp auf den Boden geht dorthin.
- **Kippen:** Neigst du das iPhone leicht, siehst du ein Stück um die Dinge herum. Beim Messen und Zuschneiden ruht das. Stärke und Bewegung (direkt, weich, sehr weich) stehen in den Einstellungen.
- **Zahl unten links:** Anzahl der Splats und Rechenzeit je Bild beim Bewegen. Bis 16 ms läuft es flüssig, darüber wird sie gelb.
- **Umkreisen:** Der Knopf mit den Pfeilen wechselt zur Ansicht von außen, der Knopf mit der Figur zurück.
- **Zwei Finger** verschieben, auf- und zuziehen geht vor und zurück oder zoomt.

Der runde Knopf rechts über der Leiste schaltet die Darstellung um:

- **Scan-Qualität:** Grün passt gut zu den Fotos, Rot ist weich oder falsch, Violett wurde kaum fotografiert. Rot wird durch Nachschärfen oder nähere, ruhigere Fotos besser, Violett nur durch „Weiter scannen“. Bei Objekten ist Violett meist die Umgebung.
- **Foto-Vergleich:** links das Foto, rechts das Modell vom selben Ort. Ziehen verschiebt die Grenze.
- **Overdraw:** wie viele Schichten je Pixel gezeichnet werden. Rot kostet am meisten Zeit.

**In echter Größe im Zimmer:** Der Würfel-Knopf rechts öffnet die Kamera. Auf Boden oder Tisch tippen, dort steht das Modell. Ein Finger verschiebt, zwei drehen. Echte Gegenstände davor verdecken es nicht.

## Zuschneiden

Über die Schere. Was wegfällt, wird zuerst rot, „Entfernen“ blendet es aus. Jeder Schritt lässt sich zurücknehmen, das Modell selbst bleibt vollständig. Exportiert wird nur, was sichtbar ist.

- **Vorschlag (nur Bauteile):** Die App sucht das Objekt und trennt es von der Unterlage. Mit den Reglern nachziehen.
- **Kreis, Rechteck:** aufs Bild ziehen, danach drehen und aus einer anderen Richtung noch einmal ziehen.
- **Quader, Zylinder:** Größe, Höhe und Lage mit den Reglern einstellen. Der Zylinder passt zu runden Dingen auf einem Tisch.
- **Umkehren** entfernt das Innere statt des Äußeren.

## Messen

Im Viewer das Lineal wählen und zwei Punkte antippen. Punkte sitzen immer auf einer Fläche und rasten spürbar ein: leicht auf einer Fläche, deutlicher an einer Kante, am stärksten in einer Ecke.

- **Genau setzen:** Finger liegen lassen. Eine Lupe zeigt die Stelle, langsam ziehen, dann loslassen.
- **Verschieben:** einen gesetzten Punkt anfassen und ziehen. „Rückgängig“ nimmt es zurück.
- Rastet der Punkt an der falschen Linie ein, etwas näher heranzoomen.

Hinter jedem Maß steht die Toleranz, zum Beispiel „82 cm ± 2“: In etwa neun von zehn Fällen liegt das wahre Maß darin. Näher heranzoomen macht sie kleiner. Für genauere Werte einmal ein bekanntes, möglichst langes Maß messen (Türhöhe, Wandlänge) und als Kontrollmaß eintragen. Kleine Dinge taugen dafür nicht.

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
