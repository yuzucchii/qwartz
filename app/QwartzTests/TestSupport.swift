import Foundation

@testable import Qwartz

/// Shared helpers. Integration tests run the real worker process with the fake engine (no weights).
enum TestSupport {
    static let repoRoot = URL(filePath: #filePath)
        .deletingLastPathComponent()  // QwartzTests
        .deletingLastPathComponent()  // app
        .deletingLastPathComponent()

    static var workerDirectory: URL { repoRoot.appending(path: "worker", directoryHint: .isDirectory) }

    static func temporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appending(path: "QwartzTests-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    static func fakeConfiguration(stepDelay: Double = 0.02, logFile: URL? = nil) -> WorkerConfiguration {
        WorkerConfiguration(
            workerDirectory: workerDirectory,
            engine: .fake,
            extraArguments: ["--fake-step-delay", String(stepDelay)],
            logFile: logFile,
            readyTimeout: .seconds(30)
        )
    }

    static func generate(
        into folder: URL, name: String = "a.png", steps: Int? = 3, width: Int = 256, height: Int = 192
    ) -> GenerateParams {
        GenerateParams(
            prompt: "a lighthouse at dusk", negativePrompt: nil, seed: 42, steps: steps, guidance: nil,
            width: width, height: height, initImage: nil, imageStrength: nil,
            outputPath: folder.appending(path: name).path)
    }

    /// Polls until `condition` holds. Returns false if it never did within `timeout`.
    @MainActor
    static func eventually(within timeout: Duration = .seconds(15), _ condition: () -> Bool) async -> Bool {
        let deadline = ContinuousClock.now + timeout
        while !condition() {
            if ContinuousClock.now > deadline { return false }
            try? await Task.sleep(for: .milliseconds(20))
        }
        return true
    }

    static func model(
        key: String = "z-image-turbo", family: String = "z_image", guidance: Bool = false,
        modes: [String] = ["img2img", "txt2img"], sizeMultiple: Int = 16, rgba: Bool = false, cached: Bool = true
    ) -> ModelInfo {
        ModelInfo(
            key: key, family: family, label: key, defaultSteps: 9, minSteps: 1, guidance: guidance,
            guidanceRange: guidance ? [1, 20] : nil, modes: modes, sizeMultiple: sizeMultiple, minSize: 128,
            maxSize: 2048, maxReferences: 0, rgba: rgba,
            checkpoints: [CheckpointInfo(repo: "org/\(key)", revision: nil, bits: 4, bytes: 5_000_000_000, cached: cached)])
    }
}
