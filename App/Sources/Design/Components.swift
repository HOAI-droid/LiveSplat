import LiveSplatCore
import SwiftUI

/// One of the three scan modes as a large selectable tile.
struct ModeTile: View {
    let title: LocalizedStringKey
    let subtitle: LocalizedStringKey
    let symbol: String
    let isSelected: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            VStack(alignment: .leading) {
                Image(systemName: symbol)
                    .font(.title2)
                Spacer(minLength: 12)
                Text(title).font(.subheadline.weight(.semibold))
                Text(subtitle)
                    .font(.caption)
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
                    .foregroundStyle(isSelected ? AnyShapeStyle(.white.opacity(0.8)) : AnyShapeStyle(.secondary))
            }
            .frame(maxWidth: .infinity, minHeight: 104, alignment: .leading)
            .padding(14)
            .foregroundStyle(isSelected ? Color.white : Color.primary)
            .background(
                isSelected ? AnyShapeStyle(Theme.accent) : AnyShapeStyle(Color(.secondarySystemGroupedBackground)),
                in: .rect(cornerRadius: Theme.cardRadius)
            )
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(isSelected ? .isSelected : [])
        .sensoryFeedback(.selection, trigger: isSelected)
    }
}

/// Small rounded label, e.g. "LiDAR".
struct TagLabel: View {
    let text: LocalizedStringKey

    var body: some View {
        Text(text)
            .font(.caption.weight(.medium))
            .padding(.horizontal, 9)
            .padding(.vertical, 5)
            .background(Color(.tertiarySystemGroupedBackground), in: .rect(cornerRadius: 10))
    }
}

/// Wide primary action, capsule shaped.
struct PrimaryActionButton: View {
    let title: LocalizedStringKey
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 10) {
                Circle().fill(.white).frame(width: 14, height: 14)
                    .overlay(Circle().stroke(.white.opacity(0.35), lineWidth: 6))
                Text(title)
            }
            .font(.headline)
            .frame(maxWidth: .infinity, minHeight: 56)
        }
        .buttonStyle(.glassProminent)
        .tint(Theme.accent)
    }
}

/// Glass capsule over the camera image.
struct GlassCapsule<Content: View>: View {
    @ViewBuilder var content: Content

    var body: some View {
        HStack(spacing: 10) { content }
            .font(.subheadline.weight(.semibold))
            .monospacedDigit()
            .padding(.horizontal, 16)
            .frame(minHeight: 44)
            .glassEffect(.regular, in: .capsule)
    }
}

/// Round glass icon button (44 pt target).
struct GlassIconButton: View {
    let symbol: String
    let label: LocalizedStringKey
    var isOn = false
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.body.weight(.semibold))
                .frame(width: 44, height: 44)
        }
        .buttonStyle(.glass)
        .buttonBorderShape(.circle)
        .tint(isOn ? .white : nil)
        .accessibilityLabel(Text(label))
    }
}

/// Virtual stick for the left thumb: -1...1 per axis, y forward.
struct WalkStick: View {
    @Binding var value: SIMD2<Float>
    private let radius: CGFloat = 52

    private var knob: some View {
        let reach = radius - 20, x = CGFloat(value.x) * reach, y = CGFloat(value.y) * reach
        return Image(systemName: "figure.walk")
            .font(.title3.weight(.semibold))
            .frame(width: 48, height: 48)
            .glassEffect(.regular, in: .circle)
            .offset(x: x, y: -y)
    }

    var body: some View {
        ZStack {
            Circle().fill(Color.black.opacity(0.25))
            knob
        }
        .frame(width: radius * 2, height: radius * 2)
        .overlay { Circle().stroke(Color.white.opacity(0.35), lineWidth: 1) }
        .contentShape(Circle())
        .gesture(
            DragGesture(minimumDistance: 0)
                .onChanged { drag in value = stick(at: drag.location) }
                .onEnded { _ in withAnimation(.snappy) { value = .zero } }
        )
        .onDisappear { value = .zero }
        .accessibilityLabel(Text("Laufen"))
    }

    /// Where the thumb is counts, not how far it moved.
    private func stick(at location: CGPoint) -> SIMD2<Float> {
        let x = Float((location.x - radius) / radius)
        let y = Float((radius - location.y) / radius)
        let size = (x * x + y * y).squareRoot()
        return SIMD2(x, y) / max(1, size)
    }
}

/// Color bar of a heat map with its end labels.
struct HeatLegend: View {
    let title: LocalizedStringKey
    let scale: HeatScale
    let low: LocalizedStringKey
    let high: LocalizedStringKey
    var note: LocalizedStringKey?

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title).font(.subheadline.weight(.semibold))
            LinearGradient(colors: scale.stops.map { Color(red: Double($0.color.x), green: Double($0.color.y), blue: Double($0.color.z)) },
                           startPoint: .leading, endPoint: .trailing)
                .frame(height: 10)
                .clipShape(.capsule)
            HStack {
                Text(low)
                Spacer(minLength: 8)
                Text(high)
            }
            .font(.caption)
            if let note { Text(note).font(.caption).foregroundStyle(.secondary) }
        }
    }
}

/// Metric with optional progress ring, e.g. coverage.
struct MetricCard: View {
    let value: String
    let label: LocalizedStringKey
    var progress: Double?
    var symbol: String?

    var body: some View {
        HStack(spacing: 12) {
            if let progress {
                ZStack {
                    Circle().stroke(.white.opacity(0.25), lineWidth: 4)
                    Circle().trim(from: 0, to: progress)
                        .stroke(Theme.coverage, style: StrokeStyle(lineWidth: 4, lineCap: .round))
                        .rotationEffect(.degrees(-90))
                }
                .frame(width: 34, height: 34)
            } else if let symbol {
                Image(systemName: symbol).font(.title3)
            }
            VStack(alignment: .leading, spacing: 0) {
                Text(value).font(.headline).monospacedDigit().contentTransition(.numericText())
                Text(label).font(.caption).foregroundStyle(.white.opacity(0.8))
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 14)
        .frame(maxWidth: .infinity, minHeight: 64)
        .glassEffect(.regular, in: .rect(cornerRadius: Theme.cardRadius))
        .accessibilityElement(children: .combine)
    }
}

/// Stop button in the style of the camera shutter.
struct ShutterStopButton: View {
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            ZStack {
                Circle().strokeBorder(.white, lineWidth: 4).frame(width: 78, height: 78)
                RoundedRectangle(cornerRadius: 8).fill(Theme.recording).frame(width: 30, height: 30)
            }
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Scan beenden")
    }
}

/// Yellow hint over the camera image ("Etwas langsamer").
struct HintCapsule: View {
    let text: LocalizedStringKey
    var symbol = "tortoise"

    var body: some View {
        Label(text, systemImage: symbol)
            .font(.subheadline.weight(.semibold))
            .foregroundStyle(.black)
            .padding(.horizontal, 16)
            .frame(minHeight: 40)
            .background(Theme.warning.opacity(0.92), in: .capsule)
            .shadow(color: .black.opacity(0.25), radius: 10, y: 6)
            .transition(.move(edge: .bottom).combined(with: .opacity))
    }
}

/// Square scan preview with title and subtitle.
struct ScanCard: View {
    let title: String
    let subtitle: LocalizedStringKey
    let preview: URL?
    /// Optional SF Symbol in the corner, e.g. for computed scans.
    var badge: String? = nil

    @State private var thumbnail: UIImage?

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Color(.secondarySystemGroupedBackground)
                .aspectRatio(1, contentMode: .fit)
                .overlay {
                    if let thumbnail {
                        Image(uiImage: thumbnail).resizable().scaledToFill()
                            .transition(.opacity)
                    } else {
                        Image(systemName: "cube.transparent").font(.largeTitle).foregroundStyle(.tertiary)
                    }
                }
                .clipShape(.rect(cornerRadius: Theme.thumbnailRadius))
                .overlay(alignment: .topTrailing) {
                    if let badge {
                        Image(systemName: badge)
                            .font(.caption.weight(.semibold))
                            .padding(6)
                            .glassEffect(.regular, in: .circle)
                            .padding(6)
                            .accessibilityLabel("Berechnet")
                    }
                }
            VStack(alignment: .leading, spacing: 1) {
                Text(title).font(.subheadline.weight(.semibold)).lineLimit(1)
                Text(subtitle).font(.caption).foregroundStyle(.secondary)
            }
            .padding(.horizontal, 4)
        }
        .task(id: preview) {
            guard let preview else { return }
            // Keyframes are full sensor size; decode a small copy off the main thread.
            let image = await Task.detached(priority: .utility) {
                UIImage(contentsOfFile: preview.path)?.preparingThumbnail(of: CGSize(width: 480, height: 360))
            }.value
            withAnimation(.easeOut(duration: 0.2)) { thumbnail = image }
        }
    }
}
