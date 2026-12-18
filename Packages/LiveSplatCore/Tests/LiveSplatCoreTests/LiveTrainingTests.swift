import Foundation
import Testing
@testable import LiveSplatCore

@Suite struct LiveTrainingTests {
    @Test func budgetFollowsLateFramesAndHeat() {
        var budget = LiveTrainingBudget()
        #expect(abs(budget.share(thermal: .nominal) - 0.4) < 1e-6)
        // 0.1 s of work at 40 % -> 0.15 s pause.
        #expect(abs(budget.pause(afterWorking: 0.1, thermal: .nominal)! - 0.15) < 1e-6)
        #expect(budget.share(thermal: .serious) < budget.share(thermal: .fair))
        #expect(budget.pause(afterWorking: 0.1, thermal: .critical) == nil)
        for _ in 0..<3 { budget.frame(interval: 0.05, expected: 1.0 / 60) }
        #expect(budget.lateFrames == 3)
        #expect(abs(budget.health - 0.343) < 1e-3)
        for _ in 0..<1000 { budget.frame(interval: 1.0 / 60, expected: 1.0 / 60) }
        #expect(budget.health == 1)
        for _ in 0..<20 { budget.frame(interval: 0.1, expected: 1.0 / 60) }
        #expect(budget.pause(afterWorking: 0.1, thermal: .nominal) == nil) // backed off completely
    }

    @Test func trainerFollowsRemovedAndNewSplats() {
        let scene = SyntheticScene.wall(color: SyntheticScene.checker(size: 0.2))
        var splatter = InstantSplatter()
        let k = testIntrinsics
        let first = scene.keyframe(pose: .identity, intrinsics: k)
        splatter.add(first)
        let view = TrainingView(image: first.color, camera: RenderCamera(pose: .identity, intrinsics: k, near: 0.05))
        var p = LiveInstantSplats.Training().parameters
        p.threads = 1
        var trainer = SplatTrainer(cloud: splatter.cloud, views: [view], parameters: p)
        trainer.train(steps: 3)

        // The splatter drops two splats and appends a few.
        var changed = trainer.cloud
        changed.remove([1, 4])
        var extra = GaussianCloud(count: 3, shDegree: 0)
        for i in 0..<3 { extra.positions[i * 3 + 2] = -2 }
        changed = SplatExportTests.concatenate(changed, extra)
        let pose = Pose.lookAt(eye: [0.2, 0, 0], target: [0.2, 0, -2])
        let next = TrainingView(image: scene.render(pose: pose, intrinsics: k).0, camera: RenderCamera(pose: pose, intrinsics: k, near: 0.05))
        trainer.sync(cloud: changed, removed: [1, 4], newView: next, maxViews: 1)
        #expect(trainer.cloud.count == changed.count)
        #expect(trainer.views.count == 1) // the oldest view dropped out
        trainer.train(steps: 3)
        #expect(trainer.cloud.isConsistent && trainer.step == 6)
    }

    @Test func liveTrainingImprovesHeldOutViews() throws {
        let scene = SyntheticScene(planes: [
            .init(normal: [0, 0, 1], offset: -2.2, color: SyntheticScene.checker(size: 0.12)),
            .init(normal: [0, 1, 0], offset: -0.6, color: { p in [0.3 + 0.2 * sin(p.x * 9), 0.5, 0.4 + 0.2 * cos(p.z * 7)] }),
        ])
        let k = testIntrinsics
        let poses = (0..<6).map { i in Pose.lookAt(eye: [Float(i) * 0.08 - 0.2, 0.05, 0], target: [0, -0.2, -2]) }
        let heldOut = Pose.lookAt(eye: [0.05, 0.1, 0.05], target: [0.02, -0.2, -2])
        func run(_ training: LiveInstantSplats.Training?) -> (GaussianCloud, Int) {
            let live = LiveInstantSplats(training: training) { _ in }
            for pose in poses {
                let (color, _) = scene.render(pose: pose, intrinsics: k)
                let depth = scene.lidar(pose: pose, intrinsics: k, width: 48, height: 36)
                live.submit(.init(color: color, depth: depth, confidence: nil, intrinsics: k, cameraToWorld: pose))
                live.flush()
            }
            if training != nil {
                let deadline = Date().addingTimeInterval(120)
                while live.trainingSteps < 30 && Date() < deadline { Thread.sleep(forTimeInterval: 0.05) }
            }
            let steps = live.trainingSteps
            return (live.finish(), steps)
        }
        var training = LiveInstantSplats.Training()
        training.budget.share = 1 // tests do not share the machine with ARKit
        training.parameters.threads = 1
        let (plain, _) = run(nil)
        let (trained, steps) = run(training)
        #expect(steps >= 30)
        func error(_ cloud: GaussianCloud) -> Float {
            let truth = scene.render(pose: heldOut, intrinsics: k).0
            let render = CPURasterizer.render(cloud, camera: RenderCamera(pose: heldOut, intrinsics: k, near: 0.05))
            return zip(render.pixels, truth.rgb).map { abs($0 - $1) }.reduce(0, +) / Float(truth.rgb.count)
        }
        let before = error(plain), after = error(trained)
        #expect(after < before, "held-out L1 \(before) -> \(after) after \(steps) steps")
        print("live training: held-out L1 \(before) -> \(after) after \(steps) steps")
    }

    @Test func criticalHeatStopsTraining() {
        let scene = SyntheticScene.wall(color: SyntheticScene.checker(size: 0.2))
        var training = LiveInstantSplats.Training()
        training.thermal = { .critical }
        training.budget.maximumPause = 0.05
        let live = LiveInstantSplats(training: training) { _ in }
        let (color, _) = scene.render(pose: .identity, intrinsics: testIntrinsics)
        let depth = scene.lidar(pose: .identity, intrinsics: testIntrinsics, width: 48, height: 36)
        live.submit(.init(color: color, depth: depth, confidence: nil, intrinsics: testIntrinsics, cameraToWorld: .identity))
        live.flush()
        Thread.sleep(forTimeInterval: 0.3)
        #expect(live.trainingSteps == 0)
        _ = live.finish()
    }
}

extension SplatExportTests {
    static func concatenate(_ a: GaussianCloud, _ b: GaussianCloud) -> GaussianCloud {
        var out = GaussianCloud(count: a.count + b.count, shDegree: 0)
        out.positions = a.positions + b.positions
        out.rotations = a.rotations + b.rotations
        out.logScales = a.logScales + b.logScales
        out.logitOpacities = a.logitOpacities + b.logitOpacities
        out.shDC = a.shDC + b.shDC
        return out
    }
}
