import LiveSplatCore
import QuartzCore
import SwiftUI
import UIKit

/// Lines, points and lengths of the measurements, drawn over the splats.
struct MeasureOverlay: View {
    let set: MeasurementSet
    let pending: SIMD3<Float>?
    let orbit: OrbitCamera
    let size: CGSize
    /// Points can be taken hold of: they get a ring for the finger.
    var movable = false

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
        if movable {
            let ring: CGFloat = 13
            context.stroke(Path(ellipseIn: CGRect(x: p.x - ring, y: p.y - ring, width: 2 * ring, height: 2 * ring)),
                           with: .color(.white.opacity(0.55)), lineWidth: 1.5)
        }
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

// MARK: Setting points exactly (E95)

/// The point under the finger. Asks away from the main thread what lies below
/// it: always with the newest place, never two questions at a time.
@MainActor @Observable
final class PointPlacer {
    enum Target: Equatable { case new, pending, end(MeasurementSet.End) }

    struct Drag {
        var target: Target
        /// What lies below, with the picture for the magnifier; nil before the first answer.
        var look: SplatProbe.Look?
        /// Where the point is on the screen without snapping.
        var place: CGPoint
    }

    private(set) var drag: Drag?
    @ObservationIgnored private var fine = FineDrag(point: .zero, finger: .zero)
    @ObservationIgnored private var time = 0.0
    @ObservationIgnored private var probe: SplatProbe?
    @ObservationIgnored private var camera: RenderCamera?
    @ObservationIgnored private var asking = false
    /// Place the last answer was asked for.
    @ObservationIgnored private var answered: SIMD2<Float>?
    @ObservationIgnored private var whenDone: ((GeometrySnap.Hit?) -> Void)?
    @ObservationIgnored private let corner = UIImpactFeedbackGenerator(style: .heavy)
    @ObservationIgnored private let edge = UIImpactFeedbackGenerator(style: .rigid)
    @ObservationIgnored private let surface = UIImpactFeedbackGenerator(style: .soft)

    /// Enlarged part around the point: side in screen points, and how much larger.
    nonisolated static let magnifier: (side: Float, zoom: Float) = (128, 2.5)
    /// A dragged point is seen in the magnifier: it may pass closer by an edge than a tap.
    private nonisolated static let dragging: GeometrySnap.Parameters = {
        var p = GeometrySnap.Parameters()
        p.edgeReach = 8
        p.cornerReach = 10
        return p
    }()

    /// - Parameters:
    ///   - finger: where it touched.
    ///   - point: where the point it holds is on the screen; nil for a new one.
    func begin(_ target: Target, finger: CGPoint, point: CGPoint?, camera: RenderCamera, renderer: MetalSplatRenderer) {
        // The last one is still being answered.
        guard drag == nil, let probe = try? SplatProbe(renderer) else { return }
        let from = point ?? finger
        self.probe = probe
        self.camera = camera
        fine = FineDrag(point: SIMD2(from), finger: SIMD2(finger))
        time = CACurrentMediaTime()
        answered = nil
        drag = Drag(target: target, look: nil, place: from)
        for g in [corner, edge, surface] { g.prepare() }
        ask()
    }

    func move(to finger: CGPoint) {
        guard drag != nil, whenDone == nil else { return }
        let now = CACurrentMediaTime()
        fine.move(to: SIMD2(finger), seconds: Float(now - time))
        time = now
        drag?.place = CGPoint(x: CGFloat(fine.position.x), y: CGFloat(fine.position.y))
        ask()
    }

    /// The finger left: `done` gets the point once the last place has its answer.
    func end(_ done: @escaping (GeometrySnap.Hit?) -> Void) {
        guard drag != nil, whenDone == nil else { return }
        whenDone = done
        if !asking { finish() }
    }

    func cancel() {
        drag = nil
        probe = nil
        whenDone = nil
    }

    private func finish() {
        guard let done = whenDone else { return }
        let hit = drag?.look?.hit
        cancel()
        done(hit)
    }

    private func ask() {
        guard !asking, let probe, let camera, drag != nil else { return }
        let place = fine.position, previous = drag?.look?.hit
        asking = true
        Task {
            let look = await Task.detached(priority: .userInitiated) {
                try? probe.look(at: place, camera: camera, previous: previous, parameters: Self.dragging,
                                magnifier: (Self.magnifier.side, Self.magnifier.zoom, 3))
            }.value
            asking = false
            // Given up meanwhile, or already the next one.
            guard drag != nil, self.probe === probe else { return ask() }
            answered = place
            if let look {
                if let hit = look.hit, let kind = GeometrySnap.click(from: previous, to: hit) { click(kind) }
                drag?.look = look
            }
            if answered != fine.position { ask() } else if whenDone != nil { finish() }
        }
    }

    /// One tap without a magnifier.
    func tap(at place: CGPoint, camera: RenderCamera, renderer: MetalSplatRenderer) async -> GeometrySnap.Hit? {
        guard let probe = try? SplatProbe(renderer) else { return nil }
        for g in [corner, edge, surface] { g.prepare() }
        let at = SIMD2<Float>(place)
        let hit = await Task.detached(priority: .userInitiated) { try? probe.look(at: at, camera: camera).hit }.value
        if let hit { click(hit.kind) }
        return hit
    }

    /// An edge clicks, a corner knocks, a surface is just felt.
    private func click(_ kind: GeometrySnap.Kind) {
        switch kind {
        case .corner: corner.impactOccurred(intensity: 1)
        case .edge: edge.impactOccurred(intensity: 0.8)
        case .surface: surface.impactOccurred(intensity: 0.5)
        }
        for g in [corner, edge, surface] { g.prepare() }
    }
}

extension SIMD2<Float> {
    init(_ p: CGPoint) { self.init(Float(p.x), Float(p.y)) }
}

/// Shows the place below the finger enlarged, beside it.
struct Magnifier: View {
    let drag: PointPlacer.Drag
    /// Camera of the view in screen points, and its size.
    let camera: RenderCamera
    let size: CGSize

    private var side: CGFloat { CGFloat(PointPlacer.magnifier.side) }

    var body: some View {
        let hit = drag.look?.hit
        let point = hit.flatMap { SplatPicker.screen($0.point, camera: camera) }.map { CGPoint(x: CGFloat($0.x), y: CGFloat($0.y)) } ?? drag.place
        ZStack {
            Color.black
            if let picture = drag.look?.picture {
                Image(decorative: picture, scale: 1).resizable().interpolation(.high)
            }
            Canvas { context, canvas in
                let middle = CGPoint(x: canvas.width / 2, y: canvas.height / 2)
                if let hit, let axis = hit.axis, let line = edgeLine(hit.point, axis) {
                    context.stroke(line, with: .color(.black.opacity(0.45)), lineWidth: 4)
                    context.stroke(line, with: .color(color), lineWidth: 2)
                }
                var cross = Path()
                for (x, y) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
                    cross.move(to: CGPoint(x: middle.x + 5 * x, y: middle.y + 5 * y))
                    cross.addLine(to: CGPoint(x: middle.x + 15 * x, y: middle.y + 15 * y))
                }
                context.stroke(cross, with: .color(.black.opacity(0.6)), lineWidth: 3)
                context.stroke(cross, with: .color(.white), lineWidth: 1.5)
                let dot = CGRect(x: middle.x - 2, y: middle.y - 2, width: 4, height: 4)
                context.fill(Path(ellipseIn: dot), with: .color(color))
            }
        }
        .frame(width: side, height: side)
        .clipShape(.circle)
        .overlay { Circle().stroke(color, lineWidth: 3) }
        .overlay(alignment: .bottom) {
            Text(name)
                .font(.caption.weight(.semibold))
                .padding(.horizontal, 10)
                .padding(.vertical, 4)
                .glassEffect(.regular, in: .capsule)
                .offset(y: 14)
        }
        .shadow(radius: 8)
        .position(place(point))
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }

    private var name: LocalizedStringKey {
        switch drag.look?.hit?.kind {
        case .corner: "Ecke"
        case .edge: "Kante"
        case .surface: "Fläche"
        case nil: drag.look == nil ? "…" : "Keine Fläche"
        }
    }

    private var color: Color {
        switch drag.look?.hit?.kind {
        case .corner: Theme.coverage
        case .edge: Theme.warning
        case .surface: .white
        case nil: Theme.recording
        }
    }

    /// The found edge as a line across the picture.
    private func edgeLine(_ point: SIMD3<Float>, _ axis: SIMD3<Float>) -> Path? {
        guard let part = drag.look?.camera, let a = SplatPicker.screen(point, camera: part),
              let b = SplatPicker.screen(point + axis * 0.002, camera: part) else { return nil }
        let way = b - a, long = (way * way).sum().squareRoot()
        guard long > 1e-4 else { return nil }
        let scale = Float(side) / Float(max(1, part.intrinsics.width)), middle = a * scale, step = way / long * Float(side)
        var line = Path()
        line.move(to: CGPoint(x: CGFloat(middle.x - step.x), y: CGFloat(middle.y - step.y)))
        line.addLine(to: CGPoint(x: CGFloat(middle.x + step.x), y: CGFloat(middle.y + step.y)))
        return line
    }

    /// Above the finger; near the upper edge beside it.
    private func place(_ point: CGPoint) -> CGPoint {
        let half = side / 2 + 8, above = point.y - side / 2 - 62
        if above > half + 90 { return CGPoint(x: min(max(point.x, half), max(half, size.width - half)), y: above) }
        let x = point.x < size.width / 2 ? point.x + side / 2 + 62 : point.x - side / 2 - 62
        return CGPoint(x: min(max(x, half), max(half, size.width - half)), y: max(point.y, half + 90))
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
