// Result tables for the terminal, the PR description and Research/.

import Foundation
import LiveSplatCore
#if canImport(Darwin)
import Darwin
#endif

public struct BenchReport: Codable, Sendable {
    public var date: Date
    /// OS and hardware of the machine that ran the evaluation (no host name).
    public var platform: String
    public var results: [MethodResult]
    /// Peak memory of the benchmark process itself.
    public var benchPeakMemoryBytes: UInt64?

    public init(date: Date = Date(), platform: String = BenchReport.currentPlatform(), results: [MethodResult], benchPeakMemoryBytes: UInt64? = MemoryFootprint.sample()?.peakBytes) {
        self.date = date
        self.platform = platform
        self.results = results
        self.benchPeakMemoryBytes = benchPeakMemoryBytes
    }

    public static func currentPlatform() -> String {
        var model = "unknown hardware"
        #if canImport(Darwin)
        var size = 0
        sysctlbyname("hw.model", nil, &size, nil, 0)
        if size > 0 {
            var buffer = [CChar](repeating: 0, count: size)
            sysctlbyname("hw.model", &buffer, &size, nil, 0)
            model = String(decoding: buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
        }
        #endif
        return "\(model), \(ProcessInfo.processInfo.operatingSystemVersionString)"
    }

    public func markdown() -> String {
        var lines = [
            "| Datensatz | Methode | PSNR (dB) | SSIM | Trainingszeit | Spitzenspeicher | Splats | Testbilder |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in results {
            lines.append("| \(r.dataset) | \(r.method) | \(format(r.meanPSNR, 2)) | \(format(r.meanSSIM, 4)) | \(seconds(r.meta?.trainSeconds)) | \(bytes(r.meta?.peakMemoryBytes)) | \(r.meta?.numSplats.map(String.init) ?? "–") | \(r.images.count) |")
        }
        return lines.joined(separator: "\n")
    }

    public func json() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        return try encoder.encode(self)
    }

    func format(_ value: Double, _ digits: Int) -> String {
        value.isFinite ? String(format: "%.\(digits)f", value) : "∞"
    }

    func seconds(_ value: Double?) -> String {
        guard let value else { return "–" }
        return String(format: "%.1f s", value)
    }

    func bytes(_ value: UInt64?) -> String {
        guard let value else { return "–" }
        return String(format: "%.2f GB", Double(value) / 1_073_741_824)
    }
}
