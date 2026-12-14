import AppKit
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

import Testing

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

    /// A window that stays off every screen. AppKit moves a titled window onto a screen when it is created,
    /// when it's ordered front and while a sheet is up; this one keeps its origin through all of them.
    final class OffscreenWindow: NSWindow {
        static let origin = NSPoint(x: -20000, y: -20000)

        convenience init(size: NSSize) {
            self.init(contentRect: NSRect(origin: .zero, size: size), styleMask: [.titled, .resizable], backing: .buffered, defer: false)
            isReleasedWhenClosed = false
            setFrameOrigin(Self.origin)
        }

        override func constrainFrameRect(_ frameRect: NSRect, to screen: NSScreen?) -> NSRect { frameRect }
        override func setFrameOrigin(_ point: NSPoint) { super.setFrameOrigin(Self.origin) }
        override func setFrame(_ frameRect: NSRect, display flag: Bool) {
            super.setFrame(NSRect(origin: Self.origin, size: frameRect.size), display: flag)
        }
        override func setFrame(_ frameRect: NSRect, display displayFlag: Bool, animate animateFlag: Bool) {
            super.setFrame(NSRect(origin: Self.origin, size: frameRect.size), display: displayFlag, animate: animateFlag)
        }
    }

    /// The window, and its sheet if one is up, lie off every screen.
    @MainActor static func expectOffscreen(_ window: NSWindow, sourceLocation: SourceLocation = #_sourceLocation) {
        for shown in [window, window.attachedSheet].compactMap({ $0 }) {
            let onScreen = NSScreen.screens.contains { $0.frame.intersects(shown.frame) }
            #expect(!onScreen, "on a display: \(shown.frame)", sourceLocation: sourceLocation)
        }
    }

    /// A settings suite stored in a temporary folder (a suite named by a path is kept at that path), so tests
    /// leave nothing in ~/Library/Preferences. Pass the same `name` to reopen it, as after a relaunch.
    static func defaults(_ name: String? = nil) throws -> UserDefaults {
        let path = try name ?? temporaryDirectory().appending(path: "settings").path
        return try #require(UserDefaults(suiteName: path))
    }

    static func fakeConfiguration(stepDelay: Double = 0.02, logFile: URL? = nil) -> WorkerConfiguration {
        WorkerConfiguration(
            workerDirectory: workerDirectory,
            engine: .fake,
            extraArguments: ["--fake-step-delay", String(stepDelay)],
            logFile: logFile,
            // Never the user's real custom models folder.
            modelsDirectory: FileManager.default.temporaryDirectory.appending(path: "QwartzTests-no-models"),
            readyTimeout: .seconds(30)
        )
    }

    // MARK: The chat worker

    /// A chat worker with the fake chat engine (`--role chat --engine fake`) on `models`, a temporary models folder:
    /// never the user's. `stepDelay` is the pause per word.
    static func fakeChatConfiguration(models: URL, stepDelay: Double = 0.005, logFile: URL? = nil) -> WorkerConfiguration {
        WorkerConfiguration(
            workerDirectory: workerDirectory,
            role: .chat,
            engine: .fake,
            extraArguments: ["--fake-step-delay", String(stepDelay)],
            logFile: logFile,
            modelsDirectory: models,
            readyTimeout: .seconds(30)
        )
    }

    /// Stand-ins for the built-in chat models, as the hub helper installs them (worker/tests/conftest.py,
    /// `make_builtin_chat_folder`): the folder name, the model type and a complete install record naming the
    /// pinned repo, so the chat worker's scan finds them. Tiny shards, no real weights.
    enum ChatFolder {
        /// DeepSeek-V4 Qwen3.5 9B: thinking and tools, resident 6.1 GB, context 32768.
        static let big = "deepseek-v4-qwen3.5-9b"
        /// Phi-3.5 mini: neither thinking nor tools, context 4096.
        static let small = "phi-3.5-mini"

        struct Builtin {
            let folder: String
            let repo: String
            let sha: String
            let modelType: String
        }

        static let builtins: [String: Builtin] = [
            big: Builtin(
                folder: "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit",
                repo: "digiflow/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit",
                sha: "6471ad9cbc5f4de34601d52380bfc0fabdfffc7f", modelType: "qwen3_5"),
            small: Builtin(
                folder: "phi_3_5_mini_instruct_4bit", repo: "tbhrc/phi_3_5_mini_instruct_4bit",
                sha: "ba906a71b6d19447f5fc3c9bfcf115ba2e0f6fe6", modelType: "phi3"),
        ]
    }

    /// The hub helper's `chat_models` entry for an installed built-in (`ChatFolder.big` or `.small`), with the
    /// registry's figures (worker/src/qwartz/registry.py, `CHAT_MODELS`): what the Chat screen hands `AppModel`.
    static func chatModel(_ key: String, path: URL? = nil) -> ChatModelInfo {
        let builtin = ChatFolder.builtins[key]
        let big = key == ChatFolder.big
        return ChatModelInfo(
            key: key, label: big ? "DeepSeek-V4 Qwen3.5 9B" : "Phi-3.5 mini", repo: builtin?.repo, revision: builtin?.sha,
            bytes: big ? 5_975_599_072 : 2_152_083_759, folderName: builtin?.folder ?? key, thinking: big, tools: big,
            contextLimit: big ? 32768 : 4096, maxTokens: big ? 8192 : 2048,
            samplingThink: big
                ? ChatSampling(temperature: 1.0, topP: 0.95, topK: 20, minP: 0, presencePenalty: 1.5, repetitionPenalty: nil) : nil,
            samplingPlain: big
                ? ChatSampling(temperature: 0.7, topP: 0.8, topK: 20, minP: 0, presencePenalty: 1.5, repetitionPenalty: nil)
                : ChatSampling(temperature: 0),
            residentGb: big ? 6.1 : 3.7, role: big ? "quality" : "fast", custom: false, path: path?.path, installed: true)
    }

    /// An installed built-in chat model (`ChatFolder.big` or `.small`) in `root`: config.json, an index, two
    /// 1000-byte shards and a complete `.qwartz-install.json`. Returns its folder.
    @discardableResult
    static func makeChatModelFolder(in root: URL, key: String) throws -> URL {
        let builtin = try #require(ChatFolder.builtins[key], "not a built-in chat model: \(key)")
        let folder = root.appending(path: builtin.folder, directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let shards = (1...2).map { "model-0000\($0)-of-00002.safetensors" }
        let config: [String: Any] = ["model_type": builtin.modelType, "quantization": ["group_size": 64, "bits": 4]]
        let weightMap = Dictionary(uniqueKeysWithValues: shards.enumerated().map { ("layers.\($0.offset).weight", $0.element) })
        let record: [String: Any] = [
            "status": "complete", "repo": builtin.repo, "sha": builtin.sha, "kind": "chat", "base": builtin.modelType,
            "include": [String](), "exclude": [String](), "files": [String: Any](), "pid": 4321,
            "started": "2026-12-13T10:00:00Z", "finished": "2026-12-13T10:05:00Z",
        ]
        try JSONSerialization.data(withJSONObject: config).write(to: folder.appending(path: "config.json"))
        try JSONSerialization.data(withJSONObject: ["metadata": [String: Any](), "weight_map": weightMap])
            .write(to: folder.appending(path: "model.safetensors.index.json"))
        try JSONSerialization.data(withJSONObject: record).write(to: folder.appending(path: ".qwartz-install.json"))
        for shard in shards {
            try Data(repeating: 0x77, count: 1000).write(to: folder.appending(path: shard))
        }
        return folder
    }

    /// An app for the Chat screen: the hub helper scans `models` (a temporary folder; pass `chatModels` to put
    /// stand-ins for built-in chat models in it), both workers run the fake engines with their logs in `output`, and
    /// the scan has been read. `chatDelay` is the fake chat engine's pause per word, `imageDelay` the fake image
    /// engine's per step.
    @MainActor
    static func chatApp(
        chatModels: [String] = [ChatFolder.big, ChatFolder.small], chatDelay: Double = 0.005, imageDelay: Double = 0.01
    ) async throws -> (app: AppModel, output: URL) {
        let models = try temporaryDirectory()
        for key in chatModels { try makeChatModelFolder(in: models, key: key) }
        let output = try temporaryDirectory()
        let settings = try hubSettings(
            models: models,
            extra: [
                "QWARTZ_ENGINE": "fake",
                "QWARTZ_LOG_FILE": output.appending(path: "worker.log").path,
                "QWARTZ_CHAT_LOG_FILE": output.appending(path: "chat-worker.log").path,
                "QWARTZ_FAKE_CHAT_DELAY": String(chatDelay),
                "QWARTZ_FAKE_IMAGE_DELAY": String(imageDelay),
            ])
        settings.outputFolderPath = output.appending(path: "images").path
        let app = AppModel(settings: settings)
        await app.library.refresh()
        return (app, output)
    }

    // MARK: Accessibility

    /// One element an accessibility client (VoiceOver, UI tests) finds: its role and the text it reads out.
    struct AccessibleElement: CustomStringConvertible {
        var role: NSAccessibility.Role?
        /// The label, else the title, else a text value.
        var text: String

        var isButton: Bool { role == .button }
        var description: String { "\(role?.rawValue ?? "?"): \(text)" }
    }

    /// Every element under `view` that has a text, depth first, as an accessibility client sees them. SwiftUI builds
    /// its elements only for an assistive app, so this switches the app's `AXEnhancedUserInterface` on (as VoiceOver
    /// does) while it reads, then back. SwiftUI's elements conform to the accessibility protocol only in Objective-C,
    /// so their methods are called dynamically. Works in a hosting view off every screen.
    @MainActor
    static func accessibleElements(in view: NSView) -> [AccessibleElement] {
        let enhanced = NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface")
        let previous = NSApp.accessibilityAttributeValue(enhanced)
        NSApp.accessibilitySetValue(true, forAttribute: enhanced)
        defer { NSApp.accessibilitySetValue(previous ?? false, forAttribute: enhanced) }
        var found: [AccessibleElement] = []
        var seen: Set<ObjectIdentifier> = []
        func visit(_ element: Any, depth: Int) {
            let object = element as AnyObject
            guard depth < 100, seen.insert(ObjectIdentifier(object)).inserted else { return }
            // `accessibilityValue` has several Objective-C signatures, so it is sent by selector, and only to an
            // element that answers it (KVC on one that doesn't raises, and AppKit swallows the exception).
            let getValue = NSSelectorFromString("accessibilityValue")
            let value = (object as? NSObject).flatMap { $0.responds(to: getValue) ? $0.perform(getValue)?.takeUnretainedValue() : nil }
                as? String
            let texts: [String?] = [object.accessibilityLabel?() ?? nil, object.accessibilityTitle?() ?? nil, value]
            if let text = texts.compactMap({ $0 }).first(where: { !$0.isEmpty }) {
                found.append(AccessibleElement(role: object.accessibilityRole?() ?? nil, text: text))
            }
            for child in (object.accessibilityChildren?() ?? nil) ?? [] { visit(child, depth: depth + 1) }
        }
        visit(view, depth: 0)
        return found
    }

    // MARK: The hub helper

    /// The recorded Hugging Face answers the hub helper's `--fake` reads.
    static var hubFixtures: URL { workerDirectory.appending(path: "tests/fixtures/hub", directoryHint: .isDirectory) }

    /// The stand-in for `hf download` (worker/tests/fake_hf.py), which follows the plan in `FAKE_HF_PLAN`.
    static var fakeHF: URL { workerDirectory.appending(path: "tests/fake_hf.py") }

    /// A hub helper that answers from `fixtures` and installs with the fake `hf`. Its Hugging Face home is a
    /// temporary folder with no token file, and it is offline, so no test reads the user's `hf auth login` token
    /// or reaches the network. `environment` is added to the inherited one (the client strips tokens from both).
    static func hubConfiguration(
        fixtures: URL? = hubFixtures, token: String? = nil, environment: [String: String] = [:]
    ) throws -> HubConfiguration {
        let home = try temporaryDirectory().appending(path: "hf-home", directoryHint: .isDirectory)
        var base = ProcessInfo.processInfo.environment
        base["HF_HOME"] = home.path
        base["HF_TOKEN_PATH"] = home.appending(path: "token").path
        base["HF_HUB_OFFLINE"] = "1"
        base.merge(environment) { $1 }
        let encoder = JSONEncoder()
        encoder.outputFormatting = .withoutEscapingSlashes
        let python = workerDirectory.appending(path: ".venv/bin/python")
        let hfCommand = String(decoding: try encoder.encode([python.path, fakeHF.path]), as: UTF8.self)
        return HubConfiguration(
            workerDirectory: workerDirectory, fixtures: fixtures, hfCommand: hfCommand, token: token,
            baseEnvironment: base)
    }

    /// Settings for a Models screen (`ModelLibrary`) whose hub helper answers from `--fake` fixtures and installs
    /// with the fake `hf`, as `hubConfiguration` sets them up, with `models` as the models folder and a token kept
    /// in memory. Nothing reaches the network, the user's token or the user's models folder. `worker` replaces the
    /// worker folder (a `RecordingWorker`'s); `extra` is added to the app's environment.
    @MainActor
    static func hubSettings(
        models: URL, hub: FakeHub? = nil, worker: URL? = nil, extra: [String: String] = [:]
    ) throws -> AppSettings {
        let configuration = try hubConfiguration(fixtures: hub?.fixtures ?? hubFixtures, environment: hub?.environment ?? [:])
        var environment = configuration.baseEnvironment.merging(extra) { $1 }
        environment["QWARTZ_WORKER_DIR"] = (worker ?? workerDirectory).path
        environment["QWARTZ_MODELS_DIR"] = models.path
        environment["QWARTZ_HUB_FIXTURES"] = configuration.fixtures?.path
        environment["QWARTZ_HF_COMMAND"] = configuration.hfCommand
        environment["QWARTZ_NO_AUTOSTART"] = "1"
        environment["QWARTZ_TOKEN_FILE"] = try temporaryDirectory().appending(path: "hf_token").path
        return AppSettings(defaults: try defaults(), environment: environment, tokenStore: MemoryTokenStore())
    }

    /// A worker folder whose `.venv/bin/python` writes each launch's arguments to `log`, one line per launch, then
    /// runs the real interpreter: it shows what reached a child's argv, which is what `ps` shows.
    struct RecordingWorker {
        let directory: URL
        let log: URL

        /// Every launch so far, its arguments joined by spaces.
        func launches() -> [String] {
            ((try? String(contentsOf: log, encoding: .utf8)) ?? "").split(separator: "\n").map(String.init)
        }
    }

    static func makeRecordingWorker() throws -> RecordingWorker {
        let root = try temporaryDirectory()
        let directory = root.appending(path: "worker", directoryHint: .isDirectory)
        let bin = directory.appending(path: ".venv/bin", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)
        let log = root.appending(path: "argv.log")
        let python = workerDirectory.appending(path: ".venv/bin/python")
        let script = """
            #!/bin/sh
            printf '%s\\n' "$*" >> '\(log.path)'
            exec '\(python.path)' "$@"

            """
        let wrapper = bin.appending(path: "python")
        try Data(script.utf8).write(to: wrapper)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: wrapper.path)
        return RecordingWorker(directory: directory, log: log)
    }

    /// A worker folder whose `.venv/bin/python` waits at a gate before it runs the real interpreter: a launch with
    /// `HF_TOKEN` (a Settings token) at the `token` gate, one without at the `plain` gate. Both start closed; a launch
    /// gives up waiting after 30 s, so a failed test leaves nothing behind. It decides which of two helper runs
    /// answers first.
    struct GatedWorker {
        enum Gate: String {
            case token = "token-gate"
            case plain = "plain-gate"
        }

        let directory: URL
        let root: URL

        func open(_ gate: Gate) throws { try Data().write(to: root.appending(path: gate.rawValue)) }
        func close(_ gate: Gate) { try? FileManager.default.removeItem(at: root.appending(path: gate.rawValue)) }
    }

    static func makeGatedWorker() throws -> GatedWorker {
        let root = try temporaryDirectory()
        let directory = root.appending(path: "worker", directoryHint: .isDirectory)
        let bin = directory.appending(path: ".venv/bin", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)
        let python = workerDirectory.appending(path: ".venv/bin/python")
        let script = """
            #!/bin/sh
            if [ -n "$HF_TOKEN" ]; then gate='\(root.appending(path: GatedWorker.Gate.token.rawValue).path)'
            else gate='\(root.appending(path: GatedWorker.Gate.plain.rawValue).path)'; fi
            i=0
            while [ ! -e "$gate" ] && [ $i -lt 600 ]; do sleep 0.05; i=$((i + 1)); done
            exec '\(python.path)' "$@"

            """
        let wrapper = bin.appending(path: "python")
        try Data(script.utf8).write(to: wrapper)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: wrapper.path)
        return GatedWorker(directory: directory, root: root)
    }

    /// Whether some process holds the install lock in `folder` (PROTOCOL, install, "The install lock").
    static func installLockHeld(in folder: URL) -> Bool {
        let descriptor = open(folder.appending(path: ".qwartz-install.lock").path, O_RDONLY)
        guard descriptor >= 0 else { return false }
        defer { close(descriptor) }
        return flock(descriptor, LOCK_SH | LOCK_NB) != 0
    }

    /// A synthetic chat repo for installs: `config.json`, an index and three 200 kB shards, recorded the way
    /// `--fake` reads repos, beside links to the recorded ones; and the plan the fake `hf` follows to "download" it.
    struct FakeHub {
        static let repo = "qwartz-test/tiny-chat-4bit"
        static let sha = "0123456789abcdef0123456789abcdef01234567"
        static let name = "tiny-chat-4bit"
        static let shardBytes = 200_000
        static let shards = (1...3).map { "model-0000\($0)-of-00003.safetensors" }

        /// The `--fake` folder: the recorded repos and this one.
        let fixtures: URL
        let planFile: URL
        /// Every file of the repo and its size: what install fetches (there is no `*.py`).
        let files: [String: Int64]

        var total: Int64 { files.values.reduce(0, +) }
        /// What the helper's environment needs so the fake `hf` finds its plan.
        var environment: [String: String] { ["FAKE_HF_PLAN": planFile.path] }

        /// How fast the fake `hf` writes: `chunk` bytes every `delay` seconds.
        func setPlan(chunk: Int, delay: Double, fail: String? = nil) throws {
            let source = fixtures.appending(path: Self.repo.replacingOccurrences(of: "/", with: "--") + "/files")
            let plan: [String: Any] = [
                "files": files, "chunk": chunk, "delay": delay, "fail": fail ?? NSNull(), "source": source.path,
                "log": NSNull(),
            ]
            try JSONSerialization.data(withJSONObject: plan).write(to: planFile)
        }
    }

    static func makeFakeHub(chunk: Int = 16384, delay: Double = 0.02) throws -> FakeHub {
        let root = try temporaryDirectory()
        let fixtures = root.appending(path: "hub", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: fixtures, withIntermediateDirectories: true)
        for entry in try FileManager.default.contentsOfDirectory(atPath: hubFixtures.path) {
            try FileManager.default.createSymbolicLink(
                at: fixtures.appending(path: entry), withDestinationURL: hubFixtures.appending(path: entry))
        }
        let folder = fixtures.appending(path: FakeHub.repo.replacingOccurrences(of: "/", with: "--"), directoryHint: .isDirectory)
        let source = folder.appending(path: "files", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        let config = #"{"model_type": "llama", "quantization": {"group_size": 64, "bits": 4}}"#
        let weightMap = Dictionary(uniqueKeysWithValues: FakeHub.shards.enumerated().map { ("layers.\($0.offset).weight", $0.element) })
        let index = try JSONSerialization.data(withJSONObject: ["metadata": [String: String](), "weight_map": weightMap])
        var files: [String: Int64] = [:]
        for (path, data) in [("config.json", Data(config.utf8)), ("model.safetensors.index.json", index)] {
            try data.write(to: source.appending(path: path))
            files[path] = Int64(data.count)
        }
        for shard in FakeHub.shards { files[shard] = Int64(FakeHub.shardBytes) }
        let info: [String: Any] = [
            "id": FakeHub.repo, "sha": FakeHub.sha, "library_name": "mlx", "pipeline_tag": "text-generation",
            "gated": false, "tags": ["mlx", "safetensors", "llama", "text-generation", "license:mit"],
            "cardData": ["license": "mit"],
            "siblings": files.keys.sorted().map { ["rfilename": $0, "size": files[$0]!] as [String: Any] },
        ]
        try JSONSerialization.data(withJSONObject: info).write(to: folder.appending(path: "info.json"))
        let hub = FakeHub(fixtures: fixtures, planFile: root.appending(path: "fake-hf-plan.json"), files: files)
        try hub.setPlan(chunk: chunk, delay: delay)
        return hub
    }

    static func generate(
        into folder: URL, name: String = "a.png", steps: Int? = 3, width: Int = 256, height: Int = 192
    ) -> GenerateParams {
        GenerateParams(
            prompt: "a lighthouse at dusk", negativePrompt: nil, seed: 42, steps: steps, guidance: nil,
            width: width, height: height, initImage: nil, imageStrength: nil,
            outputPath: folder.appending(path: name).path)
    }

    /// A stand-in for a saved mflux model in a custom models folder: tiny shards, no real weights.
    @discardableResult
    static func makeModelFolder(in root: URL, name: String) throws -> URL {
        let folder = root.appending(path: name, directoryHint: .isDirectory)
        for component in ["transformer", "vae", "text_encoder"] {
            let directory = folder.appending(path: component, directoryHint: .isDirectory)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try Data(repeating: 0x78, count: 100).write(to: directory.appending(path: "0.safetensors"))
            try Data(#"{"metadata":{"quantization_level":"4"},"weight_map":{}}"#.utf8)
                .write(to: directory.appending(path: "model.safetensors.index.json"))
        }
        return folder
    }

    /// A solid-colour PNG, for reference images.
    static func writePNG(width: Int, height: Int, to url: URL) throws {
        try writeImage(width: width, height: height, to: url, type: .png)
    }

    /// A solid image of any type ImageIO can encode (HEIC included), with an optional EXIF orientation.
    static func writeImage(width: Int, height: Int, to url: URL, type: UTType, orientation: Int? = nil) throws {
        let context = try #require(
            CGContext(
                data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        context.setFillColor(CGColor(red: 0.8, green: 0.2, blue: 0.2, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        let image = try #require(context.makeImage())
        let destination = try #require(CGImageDestinationCreateWithURL(url as CFURL, type.identifier as CFString, 1, nil))
        let properties = orientation.map { [kCGImagePropertyOrientation: $0] as CFDictionary }
        CGImageDestinationAddImage(destination, image, properties)
        guard CGImageDestinationFinalize(destination) else { throw CocoaError(.fileWriteUnknown) }
    }

    /// Polls until `value` returns something. Returns nil if it never did within `timeout`.
    @MainActor
    static func eventuallyValue<T>(within timeout: Duration = .seconds(10), _ value: () -> T?) async -> T? {
        let deadline = ContinuousClock.now + timeout
        while true {
            if let found = value() { return found }
            if ContinuousClock.now > deadline { return nil }
            try? await Task.sleep(for: .milliseconds(50))
        }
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
        modes: [String] = ["img2img", "txt2img"], sizeMultiple: Int = 16, rgba: Bool = false, cached: Bool = true,
        maxReferences: Int = 0
    ) -> ModelInfo {
        ModelInfo(
            key: key, family: family, label: key, defaultSteps: 9, minSteps: 1, guidance: guidance,
            guidanceRange: guidance ? [1, 20] : nil, modes: modes, sizeMultiple: sizeMultiple, minSize: 128,
            maxSize: 2048, maxReferences: maxReferences, rgba: rgba,
            checkpoints: [CheckpointInfo(repo: "org/\(key)", revision: nil, bits: 4, bytes: 5_000_000_000, cached: cached)])
    }
}
