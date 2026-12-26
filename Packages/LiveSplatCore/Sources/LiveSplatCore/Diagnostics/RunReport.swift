// Report of one computation (E80): how long each stage took, how much memory
// it held, how warm the phone became. Written while the computation runs, so
// it survives when iOS ends the app, and shared by the user as plain text.
//
// Holds no names, places, pictures or paths: device type, system version,
// date and numbers only.

import Foundation

public struct RunReport: Codable, Sendable, Identifiable {
    public static let folder = "reports"
    /// Older reports of a scan are removed.
    static let kept = 12

    public enum Heat: Int, Codable, Sendable, CaseIterable {
        case nominal, fair, serious, critical

        public var title: String { ["normal", "warm", "heiß, iOS drosselt", "sehr heiß, iOS drosselt stark"][rawValue] }

        public static var now: Heat? {
            #if canImport(Darwin)
            switch ProcessInfo.processInfo.thermalState {
            case .nominal: return .nominal
            case .fair: return .fair
            case .serious: return .serious
            case .critical: return .critical
            @unknown default: return nil
            }
            #else
            return nil
            #endif
        }
    }

    public struct Sample: Codable, Sendable, Equatable {
        /// Seconds since the start, without the time the app was in the background.
        public var time: Double
        public var phase: ScanReconstructor.Phase
        /// Position within the phase, 0...1.
        public var fraction: Double
        public var step = 0
        public var splats = 0
        public var psnr: Double?
        /// Memory of the app now, the highest value since the sample before, and what iOS would still allow.
        public var memory: UInt64
        public var peak: UInt64
        public var available: UInt64?
        public var heat: Heat?
    }

    public enum Outcome: Codable, Sendable, Equatable {
        case finished(ScanReconstructor.Summary)
        /// Ended before there was a result.
        case cancelled
        case failed(String)
        /// iOS or the user ended the app while it was computing.
        case interrupted
    }

    public struct Setup: Codable, Sendable, Equatable {
        public var app: String
        public var device: String
        public var system: String
        public var mode: ScanMode?
        public var photos: Int?
        /// Chosen quality, as shown in the app.
        public var quality: String
        public var continuing: Bool
        /// Battery saving slows the GPU down.
        public var lowPower: Bool

        public init(app: String, device: String = DeviceInfo.modelIdentifier, system: String = Self.systemVersion, mode: ScanMode?, photos: Int?,
                    quality: String, continuing: Bool, lowPower: Bool = Self.isLowPower) {
            self.app = app
            self.device = device
            self.system = system
            self.mode = mode
            self.photos = photos
            self.quality = quality
            self.continuing = continuing
            self.lowPower = lowPower
        }

        public static var systemVersion: String {
            let v = ProcessInfo.processInfo.operatingSystemVersion
            #if os(iOS)
            let name = "iOS"
            #elseif os(macOS)
            let name = "macOS"
            #else
            let name = "Linux"
            #endif
            return "\(name) \(v.majorVersion).\(v.minorVersion)" + (v.patchVersion > 0 ? ".\(v.patchVersion)" : "")
        }

        public static var isLowPower: Bool {
            #if canImport(Darwin)
            ProcessInfo.processInfo.isLowPowerModeEnabled
            #else
            false
            #endif
        }
    }

    public var id: Date { started }
    public var started: Date
    public var setup: Setup
    public var samples: [Sample] = []
    /// Time in the background, where nothing is computed.
    public var paused = 0.0
    /// Time in which the training waited for someone looking around (E89).
    public var looked: Double?
    /// nil while running.
    public var outcome: Outcome?

    public init(started: Date = Date(), setup: Setup) {
        self.started = started
        self.setup = setup
    }

    // MARK: Files

    static func file(_ started: Date, scan: URL) -> URL {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd_HH-mm-ss"
        return scan.appendingPathComponent(folder, isDirectory: true).appendingPathComponent(formatter.string(from: started) + ".json")
    }

    func write(to scan: URL) throws {
        let url = Self.file(started, scan: scan)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try JSONEncoder().encode(self).write(to: url, options: .atomic)
    }

    /// Reports of a scan, newest first.
    public static func list(_ scan: URL) -> [RunReport] {
        let base = scan.appendingPathComponent(folder, isDirectory: true)
        return ((try? FileManager.default.contentsOfDirectory(atPath: base.path)) ?? [])
            .filter { $0.hasSuffix(".json") }
            .sorted(by: >)
            .compactMap { try? JSONDecoder().decode(RunReport.self, from: Data(contentsOf: base.appendingPathComponent($0))) }
    }

    /// Marks reports that never got an outcome (the app was ended while it
    /// computed) and returns the newest of them. Only call while nothing is computing.
    public static func closeInterrupted(_ scan: URL) -> RunReport? {
        var newest: RunReport?
        for var report in list(scan) where report.outcome == nil {
            report.outcome = .interrupted
            try? report.write(to: scan)
            // Leaving the app during a run in the background is nothing to warn about.
            if newest == nil, report.setup.quality != BackgroundTraining.reportName { newest = report }
        }
        return newest
    }

    static func prune(_ scan: URL) {
        for old in list(scan).dropFirst(kept) { try? FileManager.default.removeItem(at: file(old.started, scan: scan)) }
    }

    // MARK: Evaluation

    public var duration: Double { samples.last?.time ?? 0 }
    public var peakMemory: UInt64 { samples.map(\.peak).max() ?? 0 }
    /// Memory at the peak and what iOS still allowed then: together the limit of the app.
    public var memoryLimit: UInt64? { samples.compactMap { s in s.available.map { $0 + s.memory } }.max() }
    /// Least memory that was left before iOS would have ended the app.
    public var leastAvailable: UInt64? { samples.compactMap(\.available).min() }

    public struct Stage: Sendable, Equatable {
        public var phase: ScanReconstructor.Phase
        public var seconds: Double
        public var peak: UInt64
    }

    public var stages: [Stage] {
        var out: [Stage] = []
        for (i, s) in samples.enumerated() {
            // A stage lasts until the next one is first seen.
            let seconds = i + 1 < samples.count ? samples[i + 1].time - s.time : 0
            if out.last?.phase == s.phase {
                out[out.count - 1].seconds += seconds
                out[out.count - 1].peak = max(out[out.count - 1].peak, s.peak)
            } else {
                out.append(Stage(phase: s.phase, seconds: seconds, peak: s.peak))
            }
        }
        return out
    }

    /// Seconds per state of heat, only those that occurred.
    public var heatTimes: [(heat: Heat, seconds: Double)] {
        var sums = [Heat: Double]()
        for (a, b) in zip(samples, samples.dropFirst()) { if let h = a.heat { sums[h, default: 0] += b.time - a.time } }
        if sums.isEmpty, let h = samples.last?.heat { sums[h] = 0 }
        return Heat.allCases.compactMap { h in sums[h].map { (h, $0) } }
    }

    /// Mean milliseconds per training step between two samples; nil without steps.
    static func stepTime(_ a: Sample, _ b: Sample) -> Double? {
        guard a.phase == .training, b.phase == .training, b.step > a.step else { return nil }
        return (b.time - a.time) * 1000 / Double(b.step - a.step)
    }

    public var outcomeText: String {
        switch outcome {
        case nil: return "läuft noch"
        case .finished(let s) where s.keptOld == true: return "keine Verbesserung, altes Modell behalten"
        case .finished(let s) where s.note != nil: return "vorzeitig beendet: \(Self.clean(s.note!))"
        case .finished(let s): return s.cancelled ? "von Hand fertiggestellt" : "fertig"
        case .cancelled: return "abgebrochen"
        case .failed(let why): return "Fehler: \(Self.clean(why))"
        case .interrupted: return "Die App wurde während der Berechnung beendet (oft: zu wenig Speicher)"
        }
    }

    /// The whole report as text for the share sheet.
    public var text: String {
        func mb(_ b: UInt64) -> String { "\(b / 1_048_576) MB" }
        func n(_ v: Int) -> String {
            var s = String(v), i = s.count - 3
            while i > 0 { s.insert(".", at: s.index(s.startIndex, offsetBy: i)); i -= 3 }
            return s
        }
        func f(_ v: Double, _ digits: Int) -> String { String(format: "%.\(digits)f", v).replacingOccurrences(of: ".", with: ",") }
        let day = DateFormatter()
        day.locale = Locale(identifier: "de_DE")
        day.dateFormat = "dd.MM.yyyy"
        var out: [String] = ["LiveSplat Messbericht", ""]
        out.append("Datum: \(day.string(from: started))")
        out.append("App \(setup.app), \(setup.device), \(setup.system)" + (setup.lowPower ? ", Stromsparmodus an" : ""))
        out.append("Aufgabe: \(setup.continuing ? "nachschärfen" : "neu berechnen"), \(setup.quality)")
        out.append("Scan: \(setup.mode?.rawValue ?? "?"), \(setup.photos.map(String.init) ?? "?") Fotos")
        out.append("Ergebnis: \(outcomeText)")
        if case .finished(let s) = outcome {
            out.append("Splats: \(n(s.splatsBefore)) → \(n(s.splatsAfter)), Bildbreite \(s.width) px" + (s.photoShare.map { ", Fotos auf \(f($0 * 100, 0)) % beschnitten" } ?? ""))
            out.append("Training: \(n(s.steps)) Schritte in \(Self.clock(s.seconds))" + (s.psnr.map { ", zuletzt \(f($0, 2)) dB" } ?? ""))
            if let a = s.photosBefore, let b = s.photosAfter { out.append("Vergleich mit den Fotos: \(f(a, 2)) → \(f(b, 2)) dB") }
            if let rounds = s.rounds { out.append("Runden: " + rounds.map { $0.early == true ? "\(Self.clock($0.seconds)) vorzeitig beendet" : "\(Self.clock($0.seconds)) \(f($0.photos, 2)) dB" }.joined(separator: ", ")) }
            if let a = s.pixelsBefore, let b = s.pixelsAfter { out.append("Kamerapositionen: \(f(Double(a), 1)) → \(f(Double(b), 1)) px" + (s.maxShift.map { ", bis \(f(Double($0) * 100, 1)) cm" } ?? "")) }
            if let b = s.backward {
                out.append("Rechenkern: einzeln \(f(b.single, 1)) ms, gebündelt \(f(b.grouped, 1)) ms, "
                    + (b.agrees ? "benutzt: \(b.usesGroups ? "gebündelt" : "einzeln")" : "Ergebnisse verschieden, benutzt: einzeln"))
            }
            if let p = s.prepared { out.append("Beim Scannen vorbereitet: \(p) von \(s.keyframes) Fotos") }
            if let p = s.photosUsed { out.append("Wegen des Speichers trainiert mit: \(p) von \(s.keyframes) Fotos") }
            if let p = s.imagesWithPeople { out.append("Fotos mit Personen: \(p)") }
            if let p = s.peopleNote { out.append("Personen nicht ausgeblendet: \(Self.clean(p))") }
        }
        out.append("Dauer: \(Self.clock(duration))" + (paused >= 1 ? ", dazu \(Self.clock(paused)) im Hintergrund" : "")
            + (looked ?? 0 >= 1 ? ", dazu \(Self.clock(looked ?? 0)) beim Umsehen angehalten" : ""))
        out.append("Speicher: Spitze \(mb(peakMemory))" + (memoryLimit.map { ", Grenze der App etwa \(mb($0))" } ?? "")
            + (leastAvailable.map { ", mindestens \(mb($0)) frei" } ?? ""))
        if !heatTimes.isEmpty { out.append("Wärme: " + heatTimes.map { "\($0.heat.title) \(Self.clock($0.seconds))" }.joined(separator: ", ")) }
        out += ["", "Abschnitt | Dauer | Spitzenspeicher"]
        for s in stages { out.append("\(Self.title(s.phase)) | \(Self.clock(s.seconds)) | \(mb(s.peak))") }
        out += ["", "Zeit | Abschnitt | Anteil | Schritt | ms je Schritt | Splats | dB | Speicher | frei | Wärme"]
        // About 40 lines, but every change of stage or heat.
        let every = max(1, samples.count / 40)
        var last: Sample?
        for (i, s) in samples.enumerated() {
            guard i % every == 0 || i == samples.count - 1 || s.phase != last?.phase || s.heat != last?.heat else { continue }
            let step = last.flatMap { Self.stepTime($0, s) }.map { f($0, 0) } ?? "–"
            out.append([Self.clock(s.time), Self.title(s.phase), "\(f(s.fraction * 100, 0)) %", s.step > 0 ? n(s.step) : "–", step,
                        s.splats > 0 ? n(s.splats) : "–", s.psnr.map { f($0, 1) } ?? "–", mb(s.memory), s.available.map(mb) ?? "–",
                        s.heat.map { ["normal", "warm", "heiß", "sehr heiß"][$0.rawValue] } ?? "–"].joined(separator: " | "))
            last = s
        }
        return out.joined(separator: "\n") + "\n"
    }

    /// Without file paths, which name folders of the phone.
    static func clean(_ message: String) -> String {
        message.replacingOccurrences(of: #"(file:/*)?/[^\s"',)]+/[^\s"',)]*"#, with: "…", options: .regularExpression)
    }

    public static func clock(_ seconds: Double) -> String {
        let s = max(0, Int(seconds.rounded()))
        return String(format: "%d:%02d min", s / 60, s % 60)
    }

    public static func title(_ phase: ScanReconstructor.Phase) -> String {
        switch phase {
        case .masking: "Personen suchen"
        case .aligning: "Kameras ausrichten"
        case .placing: "Splats setzen"
        case .training: "Training"
        }
    }
}

/// Collects a report while a computation runs: samples memory and heat on its
/// own timer (the stages before the training report rarely) and writes the
/// file every few seconds.
public final class RunRecorder: @unchecked Sendable {
    /// Time between two samples kept in the report; memory is read ten times as often.
    static let interval = 5.0

    private let scan: URL
    private let lock = NSLock()
    private var report: RunReport
    private let clock = ContinuousClock()
    private let began: ContinuousClock.Instant
    /// The clock stands still since then: in the background, or held.
    private var stoppedAt: ContinuousClock.Instant?
    private var paused = false
    private var held = false
    private var progress = ScanReconstructor.Progress(phase: .aligning, fraction: 0)
    private var peak: UInt64 = 0
    private var lastKept = -Double.infinity
    private var timer: (any DispatchSourceTimer)?

    public init(scan: URL, setup: RunReport.Setup) {
        self.scan = scan
        report = RunReport(setup: setup)
        began = clock.now
        RunReport.prune(scan)
        lock.withLock { keep() }
        let timer = DispatchSource.makeTimerSource(queue: DispatchQueue(label: "livesplat.report", qos: .utility))
        timer.schedule(deadline: .now() + Self.interval / 10, repeating: Self.interval / 10)
        timer.setEventHandler { [weak self] in self?.tick() }
        self.timer = timer
        timer.resume()
    }

    deinit { timer?.cancel() }

    public func update(_ progress: ScanReconstructor.Progress) {
        lock.withLock {
            guard report.outcome == nil else { return }
            let changed = progress.phase != self.progress.phase
            self.progress = progress
            self.progress.preview = nil
            self.progress.model = nil
            if changed { keep() }
        }
    }

    /// The app left the screen: nothing is computed and the clock stands still.
    public func setPaused(_ value: Bool) {
        lock.withLock {
            guard report.outcome == nil, value != paused else { return }
            if value, !held { keep() }
            bookStop()
            paused = value
            stoppedAt = paused || held ? clock.now : nil
        }
    }

    /// The training waits for someone who looks around in the model.
    public func setHeld(_ value: Bool) {
        lock.withLock {
            guard report.outcome == nil, value != held else { return }
            bookStop()
            held = value
            stoppedAt = paused || held ? clock.now : nil
        }
    }

    /// Adds the time since the clock was stopped to its reason (with the lock held).
    private func bookStop() {
        guard let since = stoppedAt else { return }
        let seconds = elapsed(since.duration(to: clock.now))
        if paused { report.paused += seconds } else { report.looked = (report.looked ?? 0) + seconds }
        stoppedAt = nil
    }

    @discardableResult
    public func finish(_ outcome: RunReport.Outcome) -> RunReport {
        lock.withLock {
            guard report.outcome == nil else { return report }
            bookStop()
            report.outcome = outcome
            keep()
            timer?.cancel()
            timer = nil
            return report
        }
    }

    private func tick() {
        lock.withLock {
            guard report.outcome == nil, stoppedAt == nil else { return }
            peak = max(peak, MemoryFootprint.sample()?.currentBytes ?? 0)
            if time - lastKept >= Self.interval { keep() }
        }
    }

    private var time: Double { elapsed(began.duration(to: clock.now)) - report.paused - (report.looked ?? 0) }

    /// Adds a sample and writes the file (with the lock held).
    private func keep() {
        let memory = MemoryFootprint.sample()?.currentBytes ?? 0
        #if os(iOS)
        let available: UInt64? = SplatBudget.availableMemory()
        #else
        let available: UInt64? = nil
        #endif
        lastKept = time
        report.samples.append(.init(time: lastKept, phase: progress.phase, fraction: progress.fraction, step: progress.step, splats: progress.splats,
                                    psnr: progress.psnr, memory: memory, peak: max(peak, memory), available: available, heat: .now))
        peak = 0
        try? report.write(to: scan)
    }
}
