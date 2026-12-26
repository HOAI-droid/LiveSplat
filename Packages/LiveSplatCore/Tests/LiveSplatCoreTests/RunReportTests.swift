import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct RunReportTests {
    private let setup = RunReport.Setup(app: "1.0", device: "iPhone17,1", system: "iOS 26.2", mode: .room, photos: 185, quality: "Standard",
                                        continuing: false, lowPower: false)

    private func sample(_ time: Double, _ phase: ScanReconstructor.Phase, step: Int = 0, mb: UInt64, free: UInt64 = 1000, heat: RunReport.Heat) -> RunReport.Sample {
        .init(time: time, phase: phase, fraction: 0.5, step: step, splats: step > 0 ? 1_234_567 : 0, psnr: step > 0 ? 24.56 : nil,
              memory: mb << 20, peak: (mb + 50) << 20, available: free << 20, heat: heat)
    }

    private var report: RunReport {
        var r = RunReport(started: Date(timeIntervalSince1970: 1_798_000_000), setup: setup)
        r.samples = [sample(0, .aligning, mb: 300, heat: .nominal), sample(10, .aligning, mb: 500, heat: .nominal),
                     sample(30, .placing, mb: 900, heat: .fair), sample(50, .training, step: 1, mb: 1500, free: 700, heat: .fair),
                     sample(60, .training, step: 101, mb: 1800, free: 400, heat: .serious), sample(70, .training, step: 151, mb: 1800, free: 400, heat: .serious)]
        return r
    }

    @Test func sumsUpStagesMemoryAndHeat() {
        let r = report
        #expect(r.stages.map(\.phase) == [.aligning, .placing, .training] && r.stages.map(\.seconds) == [30, 20, 20])
        #expect(r.peakMemory == 1850 << 20 && r.memoryLimit == 2200 << 20 && r.leastAvailable == 400 << 20)
        #expect(r.heatTimes.map(\.heat) == [.nominal, .fair, .serious] && r.heatTimes.map(\.seconds) == [30, 30, 10])
        #expect(RunReport.stepTime(r.samples[3], r.samples[4]) == 100)
        #expect(RunReport.stepTime(r.samples[2], r.samples[3]) == nil)
    }

    @Test func textIsReadableAndHoldsNoPaths() {
        var r = report
        r.outcome = .failed(#"Error "file:///private/var/mobile/Containers/Data/1234/Documents/Scans/x.jpg" and /var/mobile/y/z.png."#)
        let text = r.text
        #expect(text.contains("iPhone17,1, iOS 26.2") && text.contains("1.234.567") && text.contains("24,6") && text.contains("Training | 0:20 min | 1850 MB"))
        #expect(!text.contains("mobile") && !text.contains("Documents"), "\(text)")
        // Ordinary messages stay as they are.
        #expect(RunReport.clean("Speicher 1/2 voll. Mehr als 3 GB/s.") == "Speicher 1/2 voll. Mehr als 3 GB/s.")
    }

    @Test func survivesTheEndOfTheApp() throws {
        let scan = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        defer { try? FileManager.default.removeItem(at: scan) }
        do {
            // The recorder goes away without an outcome, as when iOS ends the app.
            let recorder = RunRecorder(scan: scan, setup: setup)
            recorder.update(.init(phase: .training, fraction: 0.1, step: 3, splats: 10))
        }
        #expect(RunReport.list(scan).first?.outcome == nil)
        let found = try #require(RunReport.closeInterrupted(scan))
        #expect(found.outcome == .interrupted && found.samples.last?.phase == .training)
        #expect(RunReport.closeInterrupted(scan) == nil, "only told once")
    }

    /// Whoever closes the app while the model improves by itself (E94) lost nothing.
    @Test func leavingDuringTheBackgroundTrainingIsNoAlarm() throws {
        let scan = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        defer { try? FileManager.default.removeItem(at: scan) }
        var quiet = setup
        quiet.quality = BackgroundTraining.reportName
        do { _ = RunRecorder(scan: scan, setup: quiet) }
        #expect(RunReport.closeInterrupted(scan) == nil)
        #expect(RunReport.list(scan).first?.outcome == .interrupted)
    }

    /// Looking around in the model (E89) is no computing time either, and told apart from the background.
    @Test func timeLookingAroundIsKeptApart() throws {
        let scan = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        defer { try? FileManager.default.removeItem(at: scan) }
        let recorder = RunRecorder(scan: scan, setup: setup)
        recorder.setHeld(true)
        Thread.sleep(forTimeInterval: 0.2)
        recorder.setPaused(true)
        Thread.sleep(forTimeInterval: 0.3)
        recorder.setHeld(false)
        recorder.setPaused(false)
        let r = recorder.finish(.cancelled)
        let looked = try #require(r.looked)
        #expect(looked >= 0.19 && r.paused >= 0.29 && r.duration < 0.2, "\(looked) \(r.paused) \(r.duration)")
        var long = r
        long.looked = 65
        #expect(long.text.contains("1:05 min beim Umsehen angehalten"))
    }

    @Test func clockStandsStillInTheBackground() throws {
        let scan = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        defer { try? FileManager.default.removeItem(at: scan) }
        let recorder = RunRecorder(scan: scan, setup: setup)
        recorder.setPaused(true)
        Thread.sleep(forTimeInterval: 0.3)
        recorder.setPaused(false)
        let r = recorder.finish(.cancelled)
        #expect(r.paused >= 0.3 && r.duration < 0.25, "\(r.paused) \(r.duration)")
        recorder.update(.init(phase: .training, fraction: 1))
        #expect(recorder.finish(.interrupted).outcome == .cancelled, "the first outcome counts")
        #expect(RunReport.list(scan).count == 1 && r.peakMemory > 0)
    }
}
