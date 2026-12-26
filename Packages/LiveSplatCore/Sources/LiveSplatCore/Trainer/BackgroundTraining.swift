// Training that goes on while someone already looks at the model (E94).
//
// The run after a scan is short: with the detail of the photos (E92) the
// viewer looks right after a quarter of the training. An export holds only
// the splats, and they need the whole time. So the rest of it follows while
// the model is open, whenever nobody moves in it.

import Foundation

public enum BackgroundTraining {
    /// Training time (s) after which a model is ready to be exported.
    public static let goal = 300.0
    /// Loading everything again is not worth it for less than this.
    static let least = 30.0
    /// Name of these runs in the report.
    public static let reportName = "Hintergrund"

    /// Seconds a finished model still lacks; nil if it is ready or cannot be trained further.
    public static func missing(_ scan: URL) -> Double? {
        guard ScanReconstructor.canContinue(scan), !ScanReconstructor.hasNewPhotos(scan), let summary = ScanReconstructor.summary(of: scan),
              summary.complete != true else { return nil }
        let rest = goal - (summary.totalSeconds ?? summary.seconds)
        return rest >= least ? rest : nil
    }

    /// One run over what is missing. It replaces the model it continues
    /// instead of leaving a version behind for every time the viewer was open.
    public static func parameters(seconds: Double) -> ScanReconstructor.Parameters {
        var p = ScanReconstructor.Parameters()
        p.seconds = seconds
        p.keepVersions = false
        return p
    }

    /// The phone is hot or saves its battery: nothing in the background should make that worse.
    public static var shouldRest: Bool {
        RunReport.Setup.isLowPower || RunReport.Heat.now.map { $0.rawValue >= RunReport.Heat.serious.rawValue } ?? false
    }

    /// Notes that a run went through, whether it improved the model or not:
    /// the same run would bring nothing new the next time.
    public static func complete(_ scan: URL) throws {
        guard var summary = ScanReconstructor.summary(of: scan) else { return }
        summary.complete = true
        try ScanReconstructor.write(summary, to: scan)
    }
}
