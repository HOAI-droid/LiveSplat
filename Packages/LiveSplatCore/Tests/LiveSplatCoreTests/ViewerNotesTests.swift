import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct ViewerNotesTests {
    @Test func clipKeepsCentersInside() {
        var cloud = GaussianCloud(count: 5, shDegree: 1)
        for i in 0..<5 { cloud.positions[i * 3 + 1] = Float(i) }
        cloud.shRest[3 * 3 * 2] = 7 // splat 2, first SH coefficient, red
        let box = ClipBox(min: [-1, 0.5, -1], max: [1, 2.5, 1])
        let clipped = cloud.clipped(to: box)
        #expect(clipped.count == 2 && clipped.positions[1] == 1 && clipped.positions[4] == 2)
        #expect(clipped.shRest[3 * 3] == 7)
    }

    @Test func floorPlanCutsAboveTheFloor() {
        let room = SplatExportTests.syntheticRoom(yaw: 0.2, floor: -1.4)
        let plan = ClipBox.floorPlan(room)
        #expect(abs(plan.min.y + 1.45) < 0.03)
        #expect(abs(plan.max.y + 0.2) < 0.03)
        let cut = room.clipped(to: plan)
        // No ceiling left (it is 2.5 m above the floor), walls and floor stay.
        #expect((0..<cut.count).allSatisfy { cut.position($0).y <= plan.max.y } && plan.max.y < 0.5)
        #expect(cut.count > 1500)
    }

    @Test func aroundIgnoresStrayCenters() {
        var cloud = GaussianCloud(count: 1000, shDegree: 0)
        for i in 0..<1000 { cloud.positions[i * 3] = Float(i % 100) / 100 }
        cloud.positions[0] = 500 // one far outlier
        let box = ClipBox.around(cloud)
        #expect(box.max.x < 1.5 && box.min.x >= 0)
    }

    @Test func notesPersistNextToTheScan() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("notes-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = directory.appendingPathComponent("room.spz")
        #expect(ViewerNotes.sidecar(for: file).lastPathComponent == "room.views.json")
        var notes = ViewerNotes()
        #expect(notes.nextName(prefix: "Ansicht") == "Ansicht 1")
        notes.views.append(SavedView(name: "Ansicht 1", orbit: OrbitCamera(target: [1, 2, 3], distance: 4, yaw: 0.5, pitch: 1.5),
                                     clip: ClipBox(min: [-1, -1, -1], max: [1, 1, 1])))
        notes.clip = ClipBox(min: .zero, max: [2, 2, 2])
        #expect(notes.nextName(prefix: "Ansicht") == "Ansicht 2")
        try notes.save(for: file)
        #expect(ViewerNotes.load(for: file) == notes)
        try Data("{}".utf8).write(to: directory.appendingPathComponent("transforms.json"))
        #expect(ViewerNotes.sidecar(for: file).lastPathComponent == "views.json")
    }
}
