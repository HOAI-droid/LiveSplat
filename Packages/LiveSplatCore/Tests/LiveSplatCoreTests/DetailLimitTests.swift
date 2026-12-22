import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct DetailLimitTests {
    @Test func widensOnlyWhatIsFinerThanAPixel() {
        let k = CameraIntrinsics(fx: 500, fy: 500, cx: 320, cy: 240, width: 640, height: 480)
        let cameras = [Float(4), 2].map { RenderCamera(pose: .lookAt(eye: [0, 0, $0], target: .zero), intrinsics: k) }
        var cloud = GaussianCloud(count: 3, shDegree: 0)
        for a in 0..<3 {
            cloud.logScales[a] = log(1e-5)     // needle at the origin
            cloud.logScales[3 + a] = log(0.1)  // large splat
            cloud.logScales[6 + a] = log(1e-5) // never seen
        }
        cloud.positions[3] = 0.1
        cloud.positions[6] = 100
        DetailLimit.bake(&cloud, cameras: cameras)
        // Nearest camera: 250 px per meter.
        #expect(abs(cloud.scale(0).x - Float(0.3).squareRoot() / 250) < 1e-5)
        #expect(abs(cloud.scale(1).x - 0.1) < 1e-4)
        #expect(cloud.scale(2).x < 2e-5)
    }
}
