# LiveSplat auf dem eigenen iPhone starten

Gebraucht werden: Mac mit Xcode 26 oder neuer, iPhone 16 Pro (oder ein anderes Pro-Modell mit LiDAR und 8 GB) mit iOS 26, USB-C-Kabel, eine Apple-ID. Eine kostenlose Apple-ID genügt; die App läuft dann 7 Tage und muss danach neu aufgespielt werden.

## 1. Neuesten Stand holen

Im Terminal auf dem Mac:

```bash
cd ~/LiveSplat
```

```bash
git checkout claude/admiring-faraday-l8y6ob
```

```bash
git pull
```

## 2. Signatur eintragen (nur beim ersten Mal)

Gibt es `Config/Local.xcconfig` schon, diesen Schritt überspringen.

```bash
cp -n Config/Local.xcconfig.example Config/Local.xcconfig
```

```bash
open -e Config/Local.xcconfig
```

- `LIVESPLAT_BUNDLE_ID`: eine eigene, weltweit einmalige Kennung, zum Beispiel `com.meinname.livesplat`.
- `DEVELOPMENT_TEAM`: die zehnstellige Team-ID. Wer sie nicht kennt, löscht die Zeile und wählt das Team in Schritt 4 in Xcode aus.

## 3. iPhone vorbereiten

1. Per Kabel anschließen, entsperren, „Diesem Computer vertrauen“ bestätigen.
2. Einstellungen › Datenschutz & Sicherheit › Entwicklermodus einschalten, iPhone neu starten, bestätigen. Der Punkt erscheint erst, wenn das iPhone einmal mit Xcode verbunden war.

## 4. Bauen und starten

```bash
open LiveSplat.xcodeproj
```

1. Oben in der Leiste das Schema **LiveSplat** und daneben das iPhone wählen.
2. Meldet Xcode ein fehlendes Team: links das blaue Projekt anklicken, Ziel LiveSplat › Signing & Capabilities, bei „Team“ die Apple-ID wählen.
3. ▶ drücken. Der erste Bau dauert einige Minuten.
4. Meldet das iPhone „Nicht vertrauenswürdiger Entwickler“: Einstellungen › Allgemein › VPN & Geräteverwaltung, die eigene Apple-ID antippen, vertrauen, ▶ noch einmal drücken.
5. Kamerazugriff erlauben.

„Run“ baut die schnelle Release-Version. In der Debug-Version rechnet die App um ein Vielfaches langsamer.

## 5. Erster Test

1. Modus **Raum**, Videoformat **1920 × 1440**, Berechnung nach dem Scan **Schnell (1½ min)**.
2. Eine helle Zimmerecke 30 bis 60 Sekunden scannen: langsam seitwärts gehen, nicht nur auf der Stelle drehen. Orange Punkte brauchen eine weitere Richtung, gelbe ein näheres oder ruhigeres Foto, grüne sind gut.
3. Scan beenden. Die Berechnung startet von selbst. App offen lassen, das iPhone wird warm.
4. Im Modell umsehen. Es rechnet dabei weiter, der Hinweis über der Leiste zeigt die Restzeit.
5. Lineal wählen, den Finger auf eine Tischkante legen und langsam ziehen: Die Lupe erscheint, der Punkt rastet spürbar ein.
6. Ist das Ergebnis brauchbar, denselben Ablauf mit einem ganzen Raum und **Hoch (15 min)** wiederholen.

Für die Auswertung: den Scan gedrückt halten, „Messbericht“, teilen. Der Scan liegt in der Dateien-App unter „Auf meinem iPhone › LiveSplat › Scans“.

## Wenn etwas nicht klappt

- **Bau bricht ab:** in Xcode links das Symbol mit dem Ausrufezeichen öffnen, den ersten roten Eintrag komplett kopieren.
- **App schließt sich während der Berechnung:** den letzten Text unten im Xcode-Fenster kopieren. Der Scan ist gespeichert, die Berechnung lässt sich neu starten: in der Scan-Liste das Menü des Scans öffnen, „Berechnen“.
- **„Failed to register bundle identifier“:** Die Kennung ist vergeben, in `Config/Local.xcconfig` eine andere eintragen.
