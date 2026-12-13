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
