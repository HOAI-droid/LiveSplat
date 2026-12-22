# LiveSplat – Konzept für Gaussian Splats direkt auf dem iPhone

Stand: 18.12.2026 · Autor: Sebastian Ostholt · Ursprung: Claude-Doc, seitdem ist diese Datei die führende Fassung.

> **Priorität:** Phase 1 sind Live-Scans von Orten und Bauteilen mit dem iPhone (LiDAR). Fotos und alte Filme folgen in Phase 2.
> **Veröffentlichung:** kostenlos und nicht kommerziell im App Store. Der App-Store-Build enthält nur frei lizenzierte Bausteine (siehe `THIRD_PARTY.md` und `docs/APP-STORE.md`).

> **Umbau am 22.12.2026 (E63–E65):** Training und Splats während des Scans sind entfallen, weil sie die Endqualität nicht verbesserten. Jetzt: scannen mit Abdeckungsanzeige, danach Posen aus den Bildern bestimmen, Splats setzen, einige Minuten trainieren. Die Abschnitte „Grundprinzip“ (Phase A und B), „Live-Schleife“ und die Beschleuniger T3 bis T6 und T11 beschreiben den alten Plan und bleiben als Hintergrund für die Forschungsspur stehen.

## Kurzfassung und Zielwerte

LiveSplat trainiert den Gaussian Splat schon während des Scannens, weil die Geometrie vom LiDAR gemessen und nicht aus Bildern errechnet wird. Nach Scanende bleibt nur ein Feinschliff von 30 bis 90 Sekunden, dann ist das Modell fertig und maßstabsgetreu exportierbar.

Jedes iPhone mit 8 GB Arbeitsspeicher (ab iPhone 15 Pro, alle Modelle ab iPhone 16) soll selbst aufnehmen, trainieren und darstellen. Der LiDAR der Pro-Modelle beschleunigt und liefert den Maßstab direkt, ist aber keine Voraussetzung. Ein PC wird nicht benötigt, kann aber denselben Datensatz für eine Endqualität weiterrechnen.

| Größe | Zielwert | Gemessen über |
| --- | --- | --- |
| Erste sichtbare Splats | unter 0,5 s nach dem ersten Keyframe | Zeitstempel im Benchmark |
| Fertiges Modell nach Scanende | 30–90 s (Raum oder Bauteil) | Stoppuhr im Benchmark |
| Bildqualität | höchstens 1 dB PSNR unter einer Desktop-Referenz mit 30.000 Iterationen auf denselben Daten | zurückgehaltene Testbilder |
| Darstellung | 120 Hz bis ca. 1 Mio. Splats, 60 Hz bis ca. 2 Mio. | Frame-Time-Anzeige |
| Maßstab | Meter, Boden auf Y = 0, unter 1 % Abweichung auf einer 5-m-Referenzstrecke | Maßband-Test |
| Spitzenspeicher | unter 3 GB | Xcode Instruments |

Jeder Beschleuniger wird einzeln gemessen und nur behalten, wenn er schneller oder besser macht. Selbst wenn die neuen Tricks nicht greifen, landet die App auf dem Niveau bestehender iPhone-Trainer von etwa einer Minute, weil das Fundament bereits belegt ist.

## Vision und Forschungsziel

LiveSplat ist App und Forschungsprojekt zugleich. Es soll zeigen, dass Gaussian Splats auf Alltagshardware fast in Echtzeit fotorealistisch entstehen und für viele Aufgaben klassische 3D-Modelle ersetzen.

Das langfristige Ziel: 3D erfassen wird so einfach wie fotografieren. Jeder nimmt mit einem normalen iPhone Räume, Objekte, alte Fotos oder Filmszenen auf und erhält ein Modell, das in jedem Splat-Werkzeug und jeder Spiele-Engine läuft.

```mermaid
flowchart TD
    Q1[iPhone mit LiDAR<br/>Posen + LiDAR-Tiefe] --> S
    Q2[iPhone ohne LiDAR<br/>Posen + Tiefe-Netz] --> S
    Q3[Fotos<br/>auch historisch] --> S
    Q4[Filmszenen<br/>Kamerafahrt, Kulisse] --> S
    S[Dichter Geometrie-Startwert<br/>gemessen per LiDAR oder vorhergesagt per Netz] --> T
    T[Live-Trainer auf dem iPhone<br/>trainiert während der Aufnahme, fertig 30–90 s nach Scanende] --> O
    O[Standard-Splat in Metern<br/>.ply · .spz · glTF KHR_gaussian_splatting] --> N1[Viewer und Quest 3]
    O --> N2[Spiele-Engines]
    O --> N3[CAD und Aufmaß]
```

Phase 1 umfasst nur die Quelle "iPhone mit LiDAR", die anderen drei folgen in Phase 2.

Nur der Geometrie-Startwert hängt von der Quelle ab. Trainer und Ausgabeformat sind für alle Quellen gleich, deshalb läuft jedes Ergebnis in jedem Splat-System.

### Hypothesen

1. **H1 Geschwindigkeit:** Mit gemessener oder vorhergesagter Geometrie als Startwert erreicht das Training auf einem iPhone mit 8 GB in unter 90 s eine Qualität innerhalb von 1 dB einer Desktop-Referenz.
2. **H2 Zugänglichkeit:** Ohne LiDAR, nur mit Tiefe aus einem Netz auf der Neural Engine, bleibt der Abstand zur LiDAR-Variante klein. Ziel: unter 1 dB.
3. **H3 Präzision:** Flächengebundene Splats (flache Scheiben wie bei 2DGS) erreichen in Innenräumen eine Maßgenauigkeit auf dem Niveau der LiDAR-Messung und taugen damit fürs Aufmaß.
4. **H4 Vergangenheit:** Aus historischen Fotos und Filmszenen entstehen begehbare Szenen, wenn Vorhersage-Netze die fehlenden Posen und Tiefen ersetzen.
5. **H5 Kompatibilität:** Alle Neuerungen stecken in Aufnahme und Training. Das Ergebnis bleibt ein Standard-3DGS-Datensatz ohne proprietäre Erweiterung.

### Wo Splats Meshes ersetzen und wo nicht

Splats bilden ab, was eine Kamera gesehen hat. Für die Erfassung realer Orte sind sie Meshes schon heute überlegen, für Neuentwürfe bleiben Meshes das Werkzeug. LiveSplat setzt deshalb auf Hybride statt auf ein Entweder-oder.

| Aufgabe | Stand der Splats | Beitrag von LiveSplat |
| --- | --- | --- |
| Fotorealistische Wiedergabe realer Orte | Besser als texturierte Meshes, auch Spiegelungen und Glanz | Tempo und Zugang für alle |
| Aufmaß und Bestandsdokumentation | Brauchbar, Genauigkeit hängt an der Aufnahme | Metrische Flächen-Splats mit Kontrollmaß (H3) |
| Spiele und Echtzeit-Engines | Darstellung ja, Kollision und Licht über Zusatzdaten | Normalen und Kollisionsnetz werden mitgeliefert |
| Neuentwurf, CAD, Planung | Meshes bleiben überlegen | Splat-Bestand plus Mesh-Entwurf in einer Szene |
| Historische Szenen | Einzelbild-Verfahren erlauben nur kleine Blickwechsel | Mehrbild- und Film-Rekonstruktion (H4) |

### Wissenschaftliche Beiträge

1. Training während der Aufnahme auf einem Smartphone, mit fertigem Modell kurz nach Scanende.
2. Gemessene oder vorhergesagte Geometrie als dichter Startwert, kombiniert mit einem Farb-Löser in geschlossener Form.
3. Fehlergesteuerte Verteilung der Rechenzeit für mobile GPUs.
4. Renderer mit Pixel-Feinsortierung im Tile-Speicher von Apple-GPUs.
5. Offener Benchmark mit Datensätzen und Messprotokoll für die Splat-Erstellung auf Mobilgeräten.

## Warum das machbar ist: Belege aus 2026

Training auf dem iPhone in rund einer Minute ist 2026 bereits gezeigt worden. LiveSplat kombiniert diese Bausteine und ergänzt den LiDAR, den die bekannten Arbeiten nicht oder nicht dokumentiert nutzen.

| Projekt | Was es zeigt | Was LiveSplat übernimmt |
| --- | --- | --- |
| [Scantic](https://radiancefields.com/i-tried-to-make-gaussian-splatting-1-000%C3%97-faster) | Training komplett auf dem iPhone in 63 s (Qualitätsmodus, 25,8 dB PSNR) statt 3,5 h am Rechner (26,9 dB). ARKit-Posen plus eigenes Bundle Adjustment in 0,8 s statt 478 s COLMAP. | ARKit-Posen statt COLMAP, Arbeit schon während der Aufnahme, msplat als Trainer-Basis. Rechnen in fp16 hat dort nichts gebracht. |
| [PocketGS](https://arxiv.org/html/2601.17354v3) | 500 Iterationen in etwa 4 min auf einem iPhone 15, Speicherbudget unter 3 GB. Geometrie aus Bildern per Bundle Adjustment und Multi-View-Stereo. | Keyframe-Regel (mindestens 5 cm Bewegung, schärfstes Bild im Fenster), flächige Scheiben-Initialisierung, Replay-Cache für den Rückwärtsdurchlauf. |
| [msplat](https://github.com/rayanht/msplat) | Kompletter 3DGS-Trainer in Metal, mit Swift-Paket, ohne PyTorch. | Ausgangspunkt für die Trainer-Kernels. Apache 2.0. Offiziell nur macOS 14+, für iOS ist ein Port nötig. |
| [MetalSplatter](https://github.com/scier/MetalSplatter) | Splat-Renderer in Swift und Metal für iOS, liest .ply, .spz und .splat. | Referenz für Viewer und Dateiformate. MIT. |
| [Prompt Depth Anything](https://promptda.github.io) | Nimmt die iPhone-LiDAR-Tiefe als Hinweis und erzeugt daraus metrische Tiefe bis 4K. Kleines Modell mit 25,1 Mio. Parametern. | Tiefe auf Bildauflösung verdichten, auf der Neural Engine. |
| [EDGS](https://arxiv.org/html/2504.13204v1) | Dichte Initialisierung ersetzt die schrittweise Verdichtung und konvergiert schneller. | Grundidee der dichten Startwerte. |
| [3DGS-LM](https://arxiv.org/html/2409.12892v2) | Ein Optimierer zweiter Ordnung beschleunigt 3DGS gegenüber Adam. | Grundlage für den Farb-Löser (Abschnitt Training, T3). |

Der entscheidende Vorsprung ist der LiDAR. PocketGS muss Geometrie erst aus Bildern berechnen, LiveSplat misst sie bei jedem Frame mit.

## Grundprinzip: Geometrie messen, während des Scans trainieren

Drei Entscheidungen machen LiveSplat schnell: Geometrie wird gemessen, das Training läuft parallel zum Scan, und Rechenzeit fließt nur dorthin, wo das Bild noch falsch ist.

1. **Geometrie messen statt lernen.** Normale Pipelines verbringen die meiste Zeit mit Kameraposen und dem schrittweisen Aufbau der Geometrie. ARKit liefert die Posen in Metern, der LiDAR die Tiefe. Jeder Splat startet als flache Scheibe direkt auf der Oberfläche, mit richtiger Lage, Größe und Farbe.
2. **Trainieren während des Scannens.** Der Trainer startet beim ersten Keyframe und optimiert laufend die zuletzt gesehenen Bereiche. Bei Scanende ist der größte Teil der Arbeit erledigt.
3. **Rechenzeit nach Fehler verteilen.** Jeder Schritt erzeugt eine Fehlerkarte. Was schon stimmt, wird eingefroren, und neue Splats entstehen gezielt dort, wo das Bild noch abweicht.

Daraus ergeben sich drei Phasen:

- **Phase A, sofort:** Instant-Splats aus LiDAR-Tiefe und Kamerafarbe, im Kamerabild sichtbar.
- **Phase B, während des Scans:** Streaming-Training auf den neuesten Keyframes, mit Anzeige von Lücken und unscharfen Bereichen.
- **Phase C, nach dem Scan:** Feinschliff über alle Keyframes mit Posen- und Belichtungskorrektur, Detailverdichtung und Ausdünnen, dann Export.

## Live-Schleife pro Kamerabild

Auf einer GPU laufen ARKit, Live-Vorschau und Training gleichzeitig. Jedes Kamerabild bekommt deshalb ein festes Rechenbudget, und das Training nimmt nur, was übrig bleibt.

1. **Bild übernehmen.** Farbbild, Pose, LiDAR-Tiefe und Konfidenz gehen ohne Kopie an die GPU (gemeinsamer Speicher, `CVMetalTextureCache`).
2. **Keyframe ja oder nein.** Die CPU prüft Bewegung (ab 5 cm oder 5°) und Schärfe über die Drehrate. Etwa 3 bis 6 Keyframes pro Sekunde.
3. **Nur Neues hinzufügen.** Bei einem Keyframe wird das bisherige Modell aus dieser Pose gerendert und mit der LiDAR-Tiefe verglichen. Neue Splats entstehen nur dort, wo das Modell noch nichts hat. Der Aufwand wächst mit der neuen Fläche, nicht mit der Scandauer.
4. **Floater live entfernen (Freiraum-Prüfung).** Liegt ein gerenderter Splat deutlich vor der gemessenen LiDAR-Oberfläche, kann dort nichts sein. Seine Deckkraft wird sofort gesenkt.
5. **Vorschau zuerst rendern.** Mit zwei Dritteln der Auflösung, MetalFX skaliert hoch. Die Vorschau kommt vor dem Training dran, damit die Anzeige nie ruckelt.
6. **Training mit dem Rest.** Kacheln überwiegend aus den letzten Keyframes, ein Teil zufällig aus älteren, damit frühere Bereiche nicht schlechter werden. Neue Splats bekommen ihre Farbe sofort über den Farb-Löser (T3).

| Schritt | Wo | Budget pro Bild (Zielwert, in M6 zu messen) |
| --- | --- | --- |
| Bild übernehmen, Keyframe-Entscheidung | CPU | unter 1 ms |
| Tiefe verdichten, neue Splats setzen | GPU oder Neural Engine, nur bei Keyframes | 2–3 ms, auf mehrere Bilder verteilt |
| Vorschau rendern | GPU | 3–4 ms |
| Training | GPU | Rest, etwa 5–6 ms, gesteuert vom Thermik-Regler |

Bei 60 Hz stehen 16,7 ms pro Bild zur Verfügung. ARKit braucht selbst Rechenzeit, deshalb bleibt Luft. Wird das iPhone warm, kürzt der Regler zuerst das Training, nie Vorschau oder Tracking.

Technische Grundlagen der Schleife:

- **Kein Sperren:** Trainer und Renderer laufen nacheinander in derselben GPU-Warteschlange, Rendern vor Training.
- **Vorab reservierter Speicher:** Platz für etwa 2 Mio. Splats wird einmal angelegt. Neue Splats werden angehängt, gelöschte Plätze wiederverwendet.
- **Räumliche Chunks:** Renderer und Trainer arbeiten nur auf sichtbaren beziehungsweise nahen Chunks. Die Zeit pro Bild bleibt auch in großen Räumen konstant.
- **Nach Scanende** pausiert die Vorschau, die volle GPU geht 30 bis 90 s in den Feinschliff. Danach öffnet der Viewer mit 120 Hz.

## Die Beschleuniger beim Training

Elf Beschleuniger greifen ineinander. „belegt“ heißt: anderswo nachgewiesen. „neu“ heißt: eigene Idee mit Messpunkt in Meilenstein M5.

### T1 Dichte Startwerte aus verdichteter Tiefe (belegt)

Die LiDAR-Tiefe (256 × 192) wird auf Trainingsauflösung verdichtet, zuerst per Joint-Bilateral-Upsampling auf der GPU mit den Farbkanten als Führung. Im Ausbau übernimmt Prompt Depth Anything auf der Neural Engine.

Pro Bildkachel entsteht ein Splat: Position aus der Tiefe, Normale aus dem Tiefengradienten, flache Scheibe quer zur Normale. Der Radius ergibt sich aus dem Pixel-Fußabdruck (Tiefe ÷ Brennweite × Kachelgröße), die Farbe aus dem Vollbild, die Deckkraft startet bei 0,9. Die langwierige Verdichtungsphase fällt damit weitgehend weg.

### T2 Detailabhängige Dichte (neu)

Die Splat-Dichte folgt der Bildstruktur und der Entfernung. Glatte Wände bekommen wenige große Scheiben, Fugen, Profile und Beschläge viele kleine. Bei niedriger LiDAR-Konfidenz (Glas, Spiegel, Kanten) wird keine Tiefe erzwungen, dort zählt nur das Bild.

### T3 Farbe ausrechnen statt lernen (neu)

Bei festgehaltener Geometrie ist die gerenderte Farbe eine gewichtete Summe der Splat-Farben, also linear lösbar. Wenige Jacobi-Durchgänge über die Keyframes setzen die Grundfarbe fast exakt, statt Hunderte Adam-Schritte zu brauchen. Adam übernimmt danach nur Feinheiten und blickabhängige Anteile.

```latex
c_i \leftarrow c_i + \frac{\sum_p w_{ip}\,(I_p - \hat{C}_p)}{\sum_p w_{ip}^2 + \lambda}, \qquad w_{ip} = \alpha_{ip}\,T_{ip}
```

Dabei ist I das Kamerabild, Ĉ das gerenderte Bild, α die Deckkraft und T die Resttransparenz am Pixel p. Die Summen fallen im Vorwärtsdurchlauf ohnehin an.

### T4 Rechenzeit nach Fehler verteilen (neu in dieser Kombination)

- Die Fehlerkarte pro Keyframe entsteht nebenbei im Vorwärtsdurchlauf.
- Trainingskacheln werden proportional zum Fehler gezogen.
- Splats mit dauerhaft kleinem Gradienten werden eingefroren und im Rückwärtsdurchlauf übersprungen.
- Neue Splats entstehen direkt an Pixeln mit hohem Fehler, über die verdichtete Tiefe in den Raum projiziert, statt über Klonen und Teilen.

### T5 Kachel-Batches statt ganzer Bilder (neu, zu messen)

Jeder Schritt nimmt 16 bis 64 Kacheln von 64 × 64 Pixeln aus verschiedenen Keyframes. Mehr Blickwinkel pro Schritt ergeben stabilere Gradienten und weniger Schritte. Die Kacheln passen auf das 16-×-16-Raster des Rasterizers.

### T6 Training direkt im Kameraformat (neu)

ARKit liefert YCbCr 4:2:0. LiveSplat speichert die Keyframes so mit 8 bit, also 1,5 Byte pro Pixel statt 4, und rechnet den Fehler direkt darin. Die Helligkeit wird stärker gewichtet, weil sie die Detailschärfe trägt.

### T7 Posen und Belichtung mitoptimieren (belegt)

Belichtung und Weißabgleich werden zu Scanbeginn fixiert. Im Training bekommt jeder Keyframe sechs Posen-Parameter und eine Farbkorrektur (Verstärkung und Versatz je Kanal). Vor dem Feinschliff läuft optional ein kurzes Bundle Adjustment wie bei Scantic.

### T8 Auflösungsstufen (belegt)

Das Training beginnt bei halber Auflösung (ca. 960 × 720). Im Feinschliff laufen nur Fehlerbereiche in voller Auflösung, die Vollbilder liegen speichergemappt im Flash.

### T9 Drei Rechenwerke parallel (neu in dieser Kombination)

Die GPU trainiert und rendert. Die Neural Engine verdichtet Tiefe und erkennt Personen (nach dem Scan, Apples Vision, E67). Die CPU wählt Keyframes und plant die Arbeit. Dank gemeinsamem Speicher werden Kamerapuffer ohne Kopie übergeben (IOSurface, CVMetalTextureCache).

### T10 Kernel-Technik (belegt)

- Vorwärts- und Rückwärtsdurchlauf in einem Command Encoder, wie bei msplat.
- Replay-Cache pro Pixel statt Neuberechnung, wie bei PocketGS.
- Gradienten pro Tile über SIMD-Group-Reduktionen sammeln, dann wenige Atomics.
- Enge Ellipsen-Grenzen statt Quadrate, weniger Splat-Tile-Paare.
- Früher Abbruch, sobald die Resttransparenz unter 1/255 fällt.
- fp16 nur zum Speichern (Bandbreite), Rechnen in fp32.

### T11 Thermik-Regler (belegt)

Der Systemwert `ProcessInfo.thermalState` steuert die Schritte pro Frame. Während des Scans bekommt das Training höchstens rund 40 % der GPU, damit ARKit stabil trackt. Nach dem Scan läuft es mit voller Leistung, am besten am Ladekabel.

## Rendering: extrem schnelle Darstellung

Der Viewer nutzt denselben Rasterizer wie das Training und ergänzt Abkürzungen, die nur Apple-GPUs bieten. Ziel sind 120 Hz bis rund 1 Mio. Splats ohne Flackern.

### R1 Hybride Sortierung mit Tile-Speicher

Eine grobe Sortierung in Tiefen-Buckets läuft als GPU-Radix-Sort auf 16-bit-Schlüsseln. Sie ist zeitlich kohärent: Die Reihenfolge des letzten Frames ist der Startpunkt, komplett neu sortiert wird nur bei starker Kamerabewegung.

Die Feinsortierung der vordersten Ebenen pro Pixel passiert im schnellen Tile-Speicher der GPU (Imageblocks und Tile-Shader, Apples Muster für reihenfolgeunabhängige Transparenz). Dadurch springen Splats beim Drehen nicht sichtbar um.

### R2 Kompakte Daten auf der GPU

Positionen in fp16 relativ zum Mittelpunkt ihres Chunks, Rotation in 32 bit, Farbanteile quantisiert. Ein Splat braucht so rund 50 Byte statt 236 Byte, die Speicherbandbreite sinkt entsprechend.

### R3 Chunks und Detailstufen

Die Szene liegt in Würfeln von etwa 2 m Kantenlänge. Außerhalb des Blickfelds wird ein ganzer Chunk verworfen, weit entfernte Chunks nutzen zusammengefasste, gröbere Splats.

### R4 Weniger Pixel rechnen, mehr anzeigen

Gerendert wird mit etwa zwei Dritteln der Auflösung, MetalFX skaliert temporal auf volle Auflösung hoch. Die nötigen Bewegungsvektoren sind bei einer statischen Szene trivial, sie folgen aus Kamerabewegung und Splat-Tiefe. Für 120 Hz kommt optional die Frame-Interpolation von Metal 4 dazu.

### R5 Stillstand nutzen

Steht die Kamera, wird nicht neu gerendert. Die freie Zeit glättet das Bild über mehrere Frames oder geht an das Training.

## Aufnahme (Capture) auf dem iPhone

Die Aufnahme entscheidet über die Endqualität mehr als jeder Trainingstrick. Deshalb führt die App aktiv durch den Scan und sortiert schlechte Bilder sofort aus.

- **Videoformat:** Standard ist das 4:3-Format mit 1920 × 1440 Pixeln. Ein Detailmodus für Bauteile nutzt das 4K-Format von ARKit (3840 × 2160, 30 Hz). Beide werden in M1 gegeneinander gemessen.
- **Tiefe:** `sceneDepth` mit Konfidenzkarte pro Keyframe. Glas, Spiegel und Kanten mit niedriger Konfidenz liefern nur Farbe, keine Tiefe.
- **Belichtung:** Nach einer Sekunde Automatik werden Belichtung und Weißabgleich über das konfigurierbare Kameragerät von ARKit fixiert.
- **Keyframes:** Neu ab 5 cm Bewegung oder 5° Drehung, aus einem Fenster von acht Frames gewinnt das schärfste. Unschärfe wird vorab aus Drehrate und Belichtungszeit geschätzt und per Kantenmaß auf der GPU bestätigt.
- **Abdeckung:** Ein Keyframe zählt nur, wenn er neue Fläche oder einen neuen Blickwinkel bringt.
- **Masken:** Personen werden nach dem Scan auf den gespeicherten Fotos erkannt und ausgeblendet (E67), damit Kollegen auf der Baustelle nicht als Geister im Modell landen.

**Führung im Bild:** Über dem Kamerabild liegt der entstehende Splat. Rot markierte Bereiche haben zu wenige Blickwinkel oder hohen Fehler, ein Hinweis „näher ran“ erscheint, wenn die Detaildichte nicht reicht.

**Scan-Modi:**

| Modus | Bewegung | Besonderheit |
| --- | --- | --- |
| Bauteil | Umrunden in zwei bis drei Höhen, nah heran | 4K-Detailmodus, hohes Splat-Budget pro Fläche |
| Raum | Geschlossene Runde an den Wänden, dann Mitte | Schleifen schließen gegen Drift |
| Fassade | Parallel abschreiten, zweite Bahn versetzt | Tiefe nur bis ca. 5 m verlässlich, darüber zählt das Bild |

Hochauflösende Einzelbilder (`captureHighResolutionFrame`) sind eine Option für Bauteile. Im Apple-Forum wird ein Versatz zwischen Tiefe und hochauflösendem Bild berichtet, deshalb prüft M1 die Deckung, bevor die Option genutzt wird.

## Jede Quelle: iPhone ohne LiDAR, Fotos und Filme (Phase 2)

> Dieser Abschnitt beschreibt Phase 2. In Phase 1 wird nur die erste Zeile der Tabelle umgesetzt.

Der LiDAR ist ein Beschleuniger, keine Voraussetzung. Der Trainer bekommt immer dasselbe: Kameraposen und einen dichten Geometrie-Startwert. Woher sie kommen, hängt von der Quelle ab.

| Quelle | Kameraposen | Geometrie-Startwert | Erwartung |
| --- | --- | --- | --- |
| iPhone Pro mit LiDAR | ARKit | LiDAR, verdichtet | Bestwert, metrisch |
| iPhone ohne LiDAR (8 GB) | ARKit, metrisch über die Bewegungssensoren | Tiefe aus einem Netz auf der Neural Engine, Maßstab über ARKit-Punkte | etwas langsamer, Maßstab gut |
| Fotosammlung, alt oder neu | Vorhersage-Netz wie [AnySplat](https://arxiv.org/html/2505.23716v2), danach Bundle Adjustment | Vorhersage-Netz | Vorschau in Sekunden, dann Feinschliff; Maßstab nur über ein bekanntes Maß |
| Einzelnes Foto | entfällt | Netz wie [SHARP](https://arxiv.org/html/2512.10685v2) von Apple: metrische Gaussians aus einem Bild | nur kleine Blickwechsel, ideal für Erinnerungsfotos |
| Filmszene | Kamerafahrt per Netz und Bundle Adjustment, Brennweite pro Bild frei | Netz; bewegte Personen maskiert oder als zeitabhängige Splats | Kulisse gut, Bewegung ist Forschungsthema |

AnySplat sagt aus unkalibrierten Bildern in einem Durchlauf Gaussians und Kameraposen vorher. SHARP erzeugt aus einem einzigen Foto eine metrische 3D-Gaussian-Darstellung in unter einer Sekunde, gemessen auf einer A100-Grafikkarte.

**Weg aufs iPhone:** Solche Netze laufen bisher auf großen GPUs. LiveSplat destilliert sie in kleine Modelle für die Neural Engine und nutzt ihre Vorhersage nur als Startwert, den der eigene Trainer in Sekunden nachschärft. Bis die kleinen Modelle stehen, rechnet ein Mac mit Apple-Chip denselben Schritt.

**Alte Filme und Fotos:** Vor dem Training laufen Entrauschen, Entflackern und Hochskalieren. Bei Zoomfahrten wird die Brennweite pro Bild mitgeschätzt. Für Veröffentlichungen und Benchmarks werden nur gemeinfreie oder eigene Aufnahmen verwendet.

## Technik-Stack und Architektur

LiveSplat wird in Swift und Metal gebaut, ohne Rust oder plattformübergreifende Grafikschicht. Die größten Geschwindigkeitshebel sind Apple-spezifisch, und wgpu oder Vulkan-Brücken verdecken genau diese.

- **Sprache und UI:** Swift 6, SwiftUI.
- **Aufnahme:** ARKit (Posen, LiDAR-Tiefe, Ebenen). Personen erkennt Apples Vision nach dem Scan.
- **GPU:** Metal Shading Language für alle Trainings- und Render-Kernels, MetalFX für Hochskalierung und Frame-Interpolation.
- **Neural Engine:** Core ML für Tiefenverdichtung und Masken.
- **CPU:** Accelerate für Bundle Adjustment und Statistik.

Apple-exklusiv und deshalb entscheidend: Tile-Speicher mit Imageblocks, SIMD-Group-Funktionen, MetalFX, die Neural Engine und die Kameraübergabe ohne Kopie. Eine spätere Android-Version wäre ein eigener Port der Kernels nach Vulkan, die Algorithmen bleiben gleich.

**Entwicklungs-Trick:** Trainer und Renderer liegen in einem Swift-Paket, das auch auf dem Mac läuft. Claude Code kann Kernels auf dem MacBook Air M4 bauen und gegen aufgezeichnete Datensätze testen, das iPhone braucht es nur für Aufnahme und Endmessung.

| Modul | Aufgabe | Ausgangsbasis |
| --- | --- | --- |
| Capture | ARKit-Session, Keyframes, Belichtung, Datensatz schreiben | eigen |
| Depth | Tiefe verdichten, erst GPU-Filter, dann Core ML | [Prompt Depth Anything](https://promptda.github.io) (klein) |
| SplatModel | Datenstrukturen, kompakte Formate, Chunks | eigen |
| Trainer | Kernels vorwärts und rückwärts, Adam, Farb-Löser, Verdichtung | [msplat](https://github.com/rayanht/msplat) als Referenz (Apache 2.0, offiziell nur macOS, iOS-Port nötig) |
| Renderer | Sortierung, Rasterizer, MetalFX | [MetalSplatter](https://github.com/scier/MetalSplatter) als Referenz (MIT) |
| Export | .ply, .spz, Nerfstudio-Datensatz, Quest-Preset | [spz](https://github.com/nianticlabs/spz) von Niantic (MIT, C++) |
| Bench | Referenzdatensätze, Metriken, Zeit- und Speichermessung | eigen |
| App | Scan-Ablauf, Viewer, Architektur-Werkzeuge | eigen |

### Modell-Set für Phase 1 (Live-Scans mit LiDAR)

Für Live-Scans braucht LiveSplat nur ein einziges neuronales Netz, für die Tiefenverdichtung. Das Tempo kommt von ARKit, LiDAR und dem Metal-Trainer, jedes zusätzliche Netz würde Zeit kosten.

| Baustein | Wahl | Begründung | Lizenz |
| --- | --- | --- | --- |
| Kameraposen | ARKit, im Feinschliff kurzes Bundle Adjustment | Posen sind gemessen, ein Netz wäre doppelte Arbeit | Systemframework |
| Tiefe verdichten | [Prompt Depth Anything Small](https://huggingface.co/depth-anything/prompt-depth-anything-vits), 25,1 Mio. Parameter, selbst nach Core ML konvertiert und quantisiert | einziges Modell, das die iPhone-LiDAR-Tiefe als Hinweis nimmt | Apache 2.0 (Code und Small-Checkpoint) |
| Tiefe an Glas und Fenstern | Prompt Depth Anything Small-Transparent | auf transparente Objekte nachtrainiert | ungeklärt, vor Einbau prüfen |
| Szenenmodell | flache Gaussians, trainiert mit dem normalen 3DGS-Rasterizer und Flachheits-Regularisierung | bessere Geometrie, schnellere Konvergenz, 100 % 3DGS-kompatibel | eigen |
| Trainer | msplat als Basis, plus T1–T11 | schnellste belegte Metal-Grundlage | Apache 2.0 |
| Personen ausblenden | Vision, `VNGeneratePersonSegmentationRequest` | im System enthalten | Systemframework |
| Unschärfe | Drehrate und Kantenmaß | ohne Netz schneller | eigen |

Bewusst nicht in Phase 1: VGGT, AnySplat und SHARP, weil sie Posen und Geometrie schätzen, die ARKit und LiDAR schon messen. DepthPro2 entfällt im App-Store-Build, weil seine Lizenz nur nichtkommerzielle Forschung erlaubt.

Zum Vergleich der Rechenzeit: Depth Anything Small (gleiche Größenordnung) lief laut [Modellkarte](https://huggingface.co/coreml-projects/coreml-depth-anything-small) auf dem iPhone 15 Pro Max in rund 34 ms auf der Neural Engine. Für Prompt Depth Anything Small wird das in M3 und M7 gemessen. Apple liefert [Depth Anything V2 Small als Core ML](https://huggingface.co/apple/coreml-depth-anything-v2-small) (Apache 2.0) auch als INT8- und palettisierte Varianten, dasselbe Verfahren wird für die eigene Konvertierung genutzt.

## Speicher- und Rechenbudget

Ein Raum mit 1 Mio. Splats und 200 Keyframes braucht rechnerisch rund 1,9 GB Arbeitsspeicher und bleibt damit unter dem Ziel von 3 GB. Mit der Berechtigung für ein erhöhtes Speicherlimit berichten Entwickler im [Apple-Forum](https://developer.apple.com/forums/thread/834805) von rund 6 GB auf dem iPhone 16 Pro Max, das ist die Reserve.

| Posten | Annahme | RAM |
| --- | --- | --- |
| Splats im Training | 1 Mio., 38 Werte (SH-Grad 2), je Wert Parameter, Gradient und zwei Adam-Zustände in fp32 | ca. 0,61 GB |
| Verdichtete Tiefe | 200 Keyframes à 960 × 720, fp16 | ca. 0,28 GB |
| Keyframes zum Trainieren | 200 à 960 × 720, YCbCr 4:2:0 mit 8 bit | ca. 0,21 GB |
| Replay-Cache | 64 Kacheln à 64 × 64 px, bis 32 Einträge pro Pixel | ca. 0,10 GB |
| ARKit, Viewer, App | Schätzwert | ca. 0,6 GB |
| **Summe** |  | **ca. 1,9 GB** |

Die Keyframes in voller Auflösung (200 à 1920 × 1440) belegen rund 0,8 GB im Flash und werden nur bei Bedarf eingeblendet.

Größere Szenen werden in Chunks trainiert, die nacheinander in den Speicher kommen. Das passt zu Einzelräumen und Bauteilen, ganze Geschosse entstehen als zusammengefügte Räume.

Das erhöhte Speicherlimit (`com.apple.developer.kernel.increased-memory-limit`) wird beantragt, aber **nicht vorausgesetzt**. Laut Apple steht es nur auf manchen Geräten zur Verfügung, und im [Apple-Forum](https://developer.apple.com/forums/thread/770868) wird berichtet, dass es in App-Store-Builds nicht griff. Die App fragt deshalb zur Laufzeit `os_proc_available_memory()` ab und passt Splat-Budget und Keyframe-Zahl an den tatsächlich verfügbaren Speicher an. Das Budget von 1,9 GB ist so gewählt, dass es auch ohne erhöhtes Limit passt.

## Maßstab, Export und Architektur-Werkzeuge

Jeder Export ist in Metern, steht mit dem Boden auf Y = 0 und liegt achsparallel zum Grundriss. Das macht ihn ohne Nacharbeit in CAD, SuperSplat und auf der Quest 3 nutzbar.

**Ausrichtung**

- ARKit arbeitet in Metern, die Schwerkraft zeigt nach −Y.
- Die erkannte Bodenebene wird auf Y = 0 verschoben.
- Die dominante Wandrichtung aus den senkrechten ARKit-Ebenen legt X und Z parallel zum Grundriss. Eine Wand antippen überschreibt die Automatik.
- Kontrollmaß: zwei Punkte antippen, Sollmaß eingeben, die App zeigt die Abweichung und korrigiert auf Wunsch den Maßstab.

**Exportformate**

| Format | Zweck | Hinweis |
| --- | --- | --- |
| .ply | 3DGS-Standard für Desktop-Werkzeuge | Achsen wählbar: Y oben oder COLMAP-Konvention mit Y unten |
| .spz | Kompakte Datei zum Teilen und für die Quest | komprimiert, über die spz-Bibliothek |
| Nerfstudio-Datensatz | Feinschliff auf dem RTX-PC | transforms.json, Bilder, Tiefe, Startpunkte, metrisch |
| Quest-3-Preset | Flüssige Darstellung in der Brille | Splat-Budget einstellbar, Standard 500.000, Ausdünnen nach Beitrag zum Bild |

**Werkzeuge im Viewer**

- Messen von Punkt zu Punkt, der Strahl trifft die Splat-Oberfläche.
- Schnittbox für Grundriss- und Schnittansichten.
- Gespeicherte Ansichten für Präsentationen.
- Detail-Fokus: Bauteil antippen, die App erhöht dort Splat-Budget und Bildauflösung und fordert gezielt weitere Aufnahmen an.

## Kompatibilität und Spiele-Engines

Das Ergebnis ist immer ein Standard-Splat, den jedes System liest. Alles Neue steckt in Aufnahme und Training, nie im Dateiformat.

**Formate**

- .ply im Inria-Standardlayout und .spz für alle bestehenden Viewer und Editoren.
- glTF 2.0 mit `KHR_gaussian_splatting`. Die Erweiterung wurde laut [RadianceFields](https://radiancefields.com/platforms/the-khronos-group) am 3. September 2026 von Khronos ratifiziert. Die Kompression folgt `KHR_gaussian_splatting_compression_spz`.
- Programme ohne Splat-Unterstützung zeigen die glTF-Datei als Punktwolke an, nichts geht verloren.

**Zusatzdaten, ohne den Standard zu brechen**

| Zusatz | Wozu | Woher in LiveSplat |
| --- | --- | --- |
| Normale pro Splat | Neubeleuchtung in Engines | fällt bei der Scheiben-Initialisierung ohnehin an |
| Kollisionsnetz | Laufen, Physik, Raycasts in Spielen | vereinfachtes Netz aus der verdichteten Tiefe |
| Detailstufen in Kacheln | große Szenen streamen | Chunks aus dem Renderer, als 3D Tiles |
| Maßstab und Achsen | CAD, BIM, Vermessung | ARKit-Metrik und Kontrollmaß |

Die Zusätze liegen als optionale glTF-Attribute oder separate Dateien vor. Ein Programm, das sie nicht kennt, ignoriert sie.

**Engines heute**

- Unreal Engine 5.9 bringt laut RadianceFields experimentelle Splat-Unterstützung mit, dazu kommen Plugins für Neubeleuchtung und große Szenen. Die [Epic-Dokumentation](https://dev.epicgames.com/documentation/unreal-engine/gaussian-splats-in-unreal-engine) beschreibt Kollision über ein separates, unsichtbares Netz, genau das liefert LiveSplat mit.
- Cesium für Unreal lädt Splat-Kacheln über 3D Tiles.
- Im Web lesen PlayCanvas, SuperSplat und Babylon.js den glTF-Standard.

Die Normalen pro Splat sind ein Vorteil gegenüber vielen anderen Trainern. Ein Relighting-Plugin wie StarLightGS benötigt sie, und LiveSplat erzeugt sie ohne Zusatzaufwand.

## Meilensteine

Die Meilensteine M0–M8 (Phase 1) und die Forschungsspur F1–F7 mit allen Abnahmekriterien stehen als laufende Checkliste in [`docs/ROADMAP.md`](ROADMAP.md). Dort wird auch der Fortschritt abgehakt.

## Gelernte Modelle und Trainingsdaten (Forschungsspur)

Ein gelernter Optimierer ersetzt Adam durch ein Netz, das aus vielen Szenen gelernt hat, größere und klügere Schritte zu machen. Er ist der spätere Turbo für den Feinschliff und ein eigener Forschungsbeitrag, weil es ihn in Kombination mit LiDAR-Startwerten auf dem Smartphone noch nicht gibt.

**Vorlagen**

| Arbeit | Kern | Bezug zu LiveSplat |
| --- | --- | --- |
| [G3R](https://arxiv.org/abs/2409.19405) (Waabi, ECCV 2024) | Netz, das aus Rendering-Gradienten Updates der Szene ableitet, startet von LiDAR-Punkten; mindestens 10-mal schneller als 3DGS bei vergleichbarer Qualität (Fahr- und Drohnendaten) | LiDAR-Start wie bei uns |
| [QuickSplat](https://arxiv.org/html/2505.05591v2) (TU München, ICCV 2025) | gelernter Initialisierer, Verdichter und Optimierer für 2DGS in Innenräumen, rund 68 Mio. Parameter, 124 s statt 1796 s; trainiert auf 902 ScanNet++-Szenen; Eingabe Fotos plus SfM-Punkte, kein LiDAR | flache Gaussians, Innenräume |
| [Learn2Splat](https://autonomousvision.github.io/learn2splat/) (Uni Tübingen, 2026) | meta-gelernter Optimierer pro Gaussian; je Schritt etwa doppelt so teuer wie Adam, erreicht aber jede Adam-Qualität in kürzerer Gesamtzeit; Lizenz noch nicht angegeben | Vorlage für die Update-Regel |

**Trainingsdaten**

| Datensatz | Inhalt | Verwendung |
| --- | --- | --- |
| [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/) | über 1000 Innenräume; iPhone-13-Pro-Farbbilder 1920 × 1440 und LiDAR 256 × 192 synchron mit 60 Hz, dazu Laserscan und DSLR-Fotos; iPhone-NVS-Benchmark seit Oktober 2025 | Haupt-Trainingsdaten und Benchmark; Zugang auf Antrag |
| [ARKitScenes](https://github.com/apple/ARKitScenes) | 5.048 Sequenzen aus 1.661 Szenen, iPad-Pro-LiDAR mit ARKit-Posen, Laserscan als Referenz | Vielfalt |
| [SceneSplat-7K](https://arxiv.org/html/2503.18052v2) | rund 7.900 fertig trainierte 3DGS-Innenraumszenen, u. a. aus ScanNet++ und ARKitScenes | fertige Zielmodelle, spart sehr viel GPU-Zeit |

**Weg:** Architektur nach QuickSplat und Learn2Splat, aber mit LiDAR-Startwerten und deutlich kleiner für die Neural Engine. Training auf ScanNet++ mit SceneSplat-7K als Ziel, danach Nachtraining mit eigenen Scans (Daten-Schwungrad). Kleine Modelle lassen sich vermutlich auf der RTX 5060 Ti trainieren, über Tage; für schnellere Versuche stundenweise Cloud-GPUs.

**Lizenzfolge:** Modelle, die auf Forschungsdatensätzen trainiert sind, gehören in den Forschungs-Build. In den App-Store-Build kommen sie nur, wenn die Nutzungsbedingungen der Daten das erlauben, oder nach Nachtraining auf eigenen, frei lizenzierten Scans.

**Unsicherheit pro Splat:** Messung (Fotos, LiDAR mit Konfidenz) und Erwartung (gelerntes Modell) werden verrechnet. Jeder Splat trägt eine Sicherheit, die App zeigt "gemessen" und "geschätzt" farbig an, und Maße erhalten eine Toleranzangabe. Fürs Aufmaß zählen nur gemessene Bereiche.

## Lizenzstrategie und App Store

LiveSplat wird kostenlos und nicht kommerziell im App Store veröffentlicht. Nicht kommerziell ist nicht dasselbe wie Forschung: Lizenzen, die nur wissenschaftliche Forschung erlauben, passen nicht zu einer öffentlichen App für alle.

- **App-Store-Build:** nur Bausteine mit freier Lizenz (MIT, Apache 2.0, BSD) und Modelle mit entsprechender Freigabe.
- **Forschungs-Build:** zusätzlich Forschungsmodelle (z. B. DepthPro2) und auf Forschungsdaten trainierte Netze, für Paper und Benchmark.
- **Umsetzung:** eine Modell-Registry mit Lizenzfeld; ein Build-Schalter entscheidet, was in die App kommt. Jede Abhängigkeit steht mit Lizenz in [`THIRD_PARTY.md`](../THIRD_PARTY.md).
- Anforderungen an die Einreichung stehen in [`docs/APP-STORE.md`](APP-STORE.md).

## Messpunkte und Ausweichlösungen

Jeder riskante Baustein hat einen Messpunkt und eine Ausweichlösung, die nachweislich funktioniert. So hängt das Projekt nie an einer einzelnen Idee.

| Baustein | Messpunkt | Ausweichlösung |
| --- | --- | --- |
| Prompt Depth Anything auf der Neural Engine | Laufzeit pro Keyframe unter dem Keyframe-Abstand | GPU-Bilateralfilter plus ARKit-Mesh als Tiefe, das Netz nur im Feinschliff |
| Farb-Löser (T3) | Konvergenz in höchstens 3 Durchgängen ohne Qualitätsverlust | Adam mit erhöhter Lernrate auf der Grundfarbe |
| Kachel-Batches (T5) | Gleiche Qualität in weniger Zeit als Vollbilder | Vollbilder, nur die Fehlerkacheln in voller Auflösung |
| Feinsortierung im Tile-Speicher (R1) | 120 Hz bei 1 Mio. Splats | Apples Beispiel hält nur eine feste Zahl Ebenen pro Pixel. Feinsortierung dann nur für die vordersten Ebenen, sonst globale Radix-Sortierung wie in bestehenden Viewern |
| Hochauflösende Einzelbilder | Tiefe und Bild unter 1 Pixel Versatz | nur Videobilder in 1440p oder 4K verwenden |
| Training während des Scans (M6) | Tracking stabil, keine Hitzedrosselung | Während des Scans nur Instant-Splats und Farb-Löser, volles Training danach |
| Rechnen in fp16 | entfällt | fp16 nur zum Speichern, wie die Erfahrung bei Scantic nahelegt |
| Speicher | Spitze unter 3 GB, auch ohne erhöhtes Limit | Splat-Budget anhand von `os_proc_available_memory()` senken, Keyframes nachladen |
| msplat auf iOS (M4) | Kernels laufen auf dem iPhone ohne Qualitätsverlust | Kernels einzeln portieren, Referenz bleibt der macOS-Lauf |
| Vorhersage-Netze auf dem iPhone (F4) | Laufzeit und Qualität nach Destillation | Vorhersage auf dem Mac, Feinschliff auf dem iPhone |
| Bewegte Personen in Filmen (F3) | Kulisse ohne Geisterbilder | Personen maskieren, nur die statische Kulisse rekonstruieren |

Die Untergrenze steht damit fest: Fallen alle neuen Beschleuniger weg, bleibt ein Trainer auf dem Niveau von Scantic, also etwa eine Minute auf dem iPhone, plus LiDAR-Startwerte.

## Arbeiten mit Claude Code

Projektregeln, Repo-Struktur und die nächsten Aufgaben stehen in [`CLAUDE.md`](../CLAUDE.md). Entscheidungen mit Begründung werden in [`docs/ENTSCHEIDUNGEN.md`](ENTSCHEIDUNGEN.md) protokolliert.

## Quellen

Stand der Recherche: 18. Dezember 2026.

- [Scantic: Training auf dem iPhone in rund einer Minute](https://radiancefields.com/i-tried-to-make-gaussian-splatting-1-000%C3%97-faster)
- [PocketGS: On-Device-Training von 3DGS](https://arxiv.org/html/2601.17354v3)
- [msplat: 3DGS-Trainer in Metal](https://github.com/rayanht/msplat)
- [MetalSplatter: Splat-Renderer für Apple-Plattformen](https://github.com/scier/MetalSplatter)
- [Prompt Depth Anything: metrische Tiefe mit LiDAR als Hinweis](https://promptda.github.io)
- [EDGS: dichte Initialisierung ohne Verdichtung](https://arxiv.org/html/2504.13204v1)
- [3DGS-LM: Levenberg-Marquardt für Gaussian Splatting](https://arxiv.org/html/2409.12892v2)
- [AnySplat: Feed-forward-3DGS aus unkalibrierten Bildern](https://arxiv.org/html/2505.23716v2)
- [SHARP (Apple): 3D-Gaussians aus einem Foto](https://arxiv.org/html/2512.10685v2)
- [KHR\_gaussian\_splatting: Status der glTF-Erweiterung](https://radiancefields.com/platforms/the-khronos-group)
- [Unreal Engine: Gaussian Splats und Kollision](https://dev.epicgames.com/documentation/unreal-engine/gaussian-splats-in-unreal-engine)
- [Apple: Tile-basiertes Rendern, Imageblocks und Tile-Shader](https://developer.apple.com/documentation/metal/tailor-your-apps-for-apple-gpus-and-tile-based-deferred-rendering)
- [Apple-Forum: reihenfolgeunabhängige Transparenz mit Imageblocks](https://developer.apple.com/forums/thread/774843)
- [MetalFX: Hochskalierung und Frame-Interpolation](https://developer.apple.com/videos/play/wwdc2025/211/)
- [ARKit 6: 4K-Videoformat](https://developer.apple.com/wwdc22/10126)
- [Apple-Forum: Versatz zwischen Tiefe und hochauflösendem Bild](https://developer.apple.com/forums/thread/808028)
- [Apple-Forum: Speicherlimit pro App auf dem iPhone](https://developer.apple.com/forums/thread/834805)
- [Prompt Depth Anything Small (Hugging Face, Apache 2.0)](https://huggingface.co/depth-anything/prompt-depth-anything-vits)
- [Depth Anything V2 Small als Core ML (Apple, Apache 2.0)](https://huggingface.co/apple/coreml-depth-anything-v2-small)
- [spz-Bibliothek von Niantic (MIT)](https://github.com/nianticlabs/spz)
- [G3R: Gradient Guided Generalizable Reconstruction](https://arxiv.org/abs/2409.19405)
- [QuickSplat: gelernte Initialisierung für 2DGS](https://arxiv.org/html/2505.05591v2)
- [Learn2Splat: gelernter Optimierer für 3DGS](https://autonomousvision.github.io/learn2splat/)
- [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/)
- [ARKitScenes](https://github.com/apple/ARKitScenes)
- [SceneSplat-7K](https://arxiv.org/html/2503.18052v2)
- [Apple-Forum: erhöhtes Speicherlimit in App-Store-Builds](https://developer.apple.com/forums/thread/770868)
