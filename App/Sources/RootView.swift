import LiveSplatCore
import SwiftUI

struct RootView: View {
    @State private var support = DeviceSupport.check()
    @State private var showingSettings = false

    var body: some View {
        NavigationStack {
            Group {
                switch support {
                case .supported:
                    ScanHomeView()
                case .noLiDAR, .noWorldTracking, .unsupportedPlatform:
                    UnsupportedDeviceView(status: support)
                }
            }
            .navigationTitle("LiveSplat")
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Einstellungen", systemImage: "gearshape") { showingSettings = true }
                }
            }
            .sheet(isPresented: $showingSettings) {
                SettingsView()
            }
        }
    }
}

/// Shown on devices without LiDAR until phase 2 (F1) supports them.
struct UnsupportedDeviceView: View {
    let status: DeviceSupport.Status

    var body: some View {
        ContentUnavailableView {
            Label("LiDAR-Sensor benötigt", systemImage: "sensor.tag.radiowaves.forward")
        } description: {
            Text(message)
        }
    }

    private var message: LocalizedStringKey {
        switch status {
        case .noWorldTracking:
            "Dieses Gerät unterstützt kein ARKit-Weltentracking. LiveSplat kann hier keine Scans aufnehmen."
        default:
            "LiveSplat misst Räume und Bauteile mit dem LiDAR-Sensor der iPhone-Pro-Modelle. Dieses Gerät hat keinen LiDAR-Sensor. Die Unterstützung für Geräte ohne LiDAR ist geplant."
        }
    }
}

#Preview("LiDAR fehlt") {
    UnsupportedDeviceView(status: .noLiDAR)
}
