import LiveSplatCore
import SwiftUI

/// Lines, points and lengths of the measurements, drawn over the splats.
struct MeasureOverlay: View {
    let set: MeasurementSet
    let pending: SIMD3<Float>?
    let orbit: OrbitCamera
    let size: CGSize

    var body: some View {
        let camera = orbit.renderCamera(width: max(1, Int(size.width)), height: max(1, Int(size.height)))
        func screen(_ p: SIMD3<Float>) -> CGPoint? {
            SplatPicker.screen(p, camera: camera).map { CGPoint(x: CGFloat($0.x), y: CGFloat($0.y)) }
        }
        return ZStack {
            Canvas { context, _ in
                for segment in set.segments {
                    guard let a = screen(segment.a), let b = screen(segment.b) else { continue }
                    var line = Path()
                    line.move(to: a)
                    line.addLine(to: b)
                    context.stroke(line, with: .color(.black.opacity(0.5)), style: StrokeStyle(lineWidth: 4, lineCap: .round))
                    context.stroke(line, with: .color(Theme.measure), style: StrokeStyle(lineWidth: 2, lineCap: .round))
                    for p in [a, b] { dot(context, p) }
                }
                if let pending, let p = screen(pending) { dot(context, p) }
            }
            ForEach(set.segments) { segment in
                if let a = screen(segment.a), let b = screen(segment.b) {
                    Text(Self.format(set, segment))
                        .font(.caption.weight(.semibold).monospacedDigit())
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .glassEffect(.regular, in: .capsule)
                        .position(x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 - 18)
                }
            }
        }
        .allowsHitTesting(false)
    }

    private func dot(_ context: GraphicsContext, _ p: CGPoint) {
        let r: CGFloat = 6
        context.fill(Path(ellipseIn: CGRect(x: p.x - r, y: p.y - r, width: 2 * r, height: 2 * r)), with: .color(.white))
        context.fill(Path(ellipseIn: CGRect(x: p.x - r + 2, y: p.y - r + 2, width: 2 * r - 4, height: 2 * r - 4)), with: .color(Theme.measure))
    }

    /// "2,43 m ± 0,06" or "84,2 cm ± 0,9" (E82).
    static func format(_ set: MeasurementSet, _ segment: MeasurementSet.Segment) -> String {
        MeasurementSet.format(set.length(segment), tolerance: set.tolerance(segment), decimalSeparator: Locale.current.decimalSeparator ?? ",")
    }

    /// "2,431 m" or "84,2 cm".
    static func format(_ meters: Float) -> String {
        meters >= 1
            ? meters.formatted(.number.precision(.fractionLength(3))) + " m"
            : (meters * 100).formatted(.number.precision(.fractionLength(1))) + " cm"
    }
}

/// Reference length for the last measurement: shows the deviation and can
/// correct the scale of the scan.
struct CalibrationView: View {
    @Binding var set: MeasurementSet
    let segment: MeasurementSet.Segment

    @State private var centimeters: Double?
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    LabeledContent("Gemessen", value: MeasureOverlay.format(set, segment))
                    TextField("Sollmaß in cm", value: $centimeters, format: .number.precision(.fractionLength(0...1)))
                        .keyboardType(.decimalPad)
                } footer: {
                    Text("Eine bekannte Strecke nachmessen, z. B. eine Türbreite oder einen Zollstock. Die Abweichung zeigt, wie genau der Scan ist.")
                }
                if let reference = referenceMeters {
                    let deviation = MeasurementSet.deviation(measured: set.length(segment), reference: reference)
                    Section {
                        LabeledContent("Abweichung") {
                            Text(deviation.formatted(.percent.precision(.fractionLength(2))))
                                .foregroundStyle(abs(deviation) < 0.01 ? Theme.coverage : Theme.warning)
                        }
                        Button("Maßstab korrigieren") {
                            set.calibrate(segment, toMeters: reference)
                            dismiss()
                        }
                    } footer: {
                        if !MeasurementSet.isUseful(reference: reference, segment: segment) {
                            Text("Diese Strecke ist zu kurz, um den Maßstab zu verbessern. Nimm besser eine von einem Meter oder mehr.")
                        }
                        Text("Alle Maße und Exporte dieses Scans werden um den Faktor \(Self.factor(reference / max(set.length(segment), 1e-6))) skaliert.")
                    }
                }
                if set.scale != 1 {
                    Section {
                        Button("Maßstab zurücksetzen", role: .destructive) {
                            set.scale = 1
                            set.reference = nil
                            dismiss()
                        }
                    } footer: {
                        Text("Aktuell korrigiert um den Faktor \(Self.factor(set.scale)).")
                    }
                }
            }
            .navigationTitle("Kontrollmaß")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Schließen") { dismiss() } }
            }
        }
    }

    private var referenceMeters: Float? {
        guard let centimeters, centimeters > 0 else { return nil }
        return Float(centimeters / 100)
    }

    static func factor(_ f: Float) -> String {
        f.formatted(.number.precision(.fractionLength(4)))
    }
}
