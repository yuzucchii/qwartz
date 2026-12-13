import Foundation
import Observation

/// User settings, kept in UserDefaults. Milestone 5 adds the rest (defaults, idle unload, RAM tiers).
@MainActor
@Observable
final class AppSettings {
    private enum Key {
        static let workerDirectory = "workerDirectory"
        static let engine = "workerEngine"
        static let outputFolder = "outputFolder"
        static let lowRam = "lowRam"
    }

    @ObservationIgnored private let defaults: UserDefaults
    @ObservationIgnored let environment: [String: String]
    @ObservationIgnored private let bundle: Bundle

    /// A worker folder chosen in Settings. Empty means "use the default".
    var workerDirectoryOverride: String {
        didSet { defaults.set(workerDirectoryOverride, forKey: Key.workerDirectory) }
    }

    var engine: WorkerConfiguration.Engine {
        didSet { defaults.set(engine.rawValue, forKey: Key.engine) }
    }

    var outputFolderPath: String {
        didSet { defaults.set(outputFolderPath, forKey: Key.outputFolder) }
    }

    /// Small MLX cache and tiled VAE decode (PROTOCOL.md, load). On by default on 16 GB Macs.
    var lowRam: Bool {
        didSet { defaults.set(lowRam, forKey: Key.lowRam) }
    }

    init(
        defaults: UserDefaults = .standard,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        bundle: Bundle = .main
    ) {
        self.defaults = defaults
        self.environment = environment
        self.bundle = bundle
        workerDirectoryOverride = defaults.string(forKey: Key.workerDirectory) ?? ""
        engine = defaults.string(forKey: Key.engine).flatMap(WorkerConfiguration.Engine.init(rawValue:)) ?? .mflux
        outputFolderPath = defaults.string(forKey: Key.outputFolder) ?? Self.defaultOutputFolder.path
        lowRam = defaults.object(forKey: Key.lowRam) as? Bool ?? (Self.physicalMemoryGB <= 16.5)
    }

    static let physicalMemoryGB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824

    static var defaultOutputFolder: URL {
        URL.picturesDirectory.appending(path: "Qwartz", directoryHint: .isDirectory)
    }

    static var defaultLogFile: URL {
        URL.libraryDirectory.appending(path: "Logs/Qwartz/worker.log")
    }

    /// `QWARTZ_LOG_FILE` overrides it (tests use their own).
    var logFile: URL {
        environment["QWARTZ_LOG_FILE"].map { URL(filePath: $0) } ?? Self.defaultLogFile
    }

    var outputFolder: URL { URL(filePath: outputFolderPath, directoryHint: .isDirectory) }

    /// Where custom models go: `QWARTZ_MODELS_DIR` (tests), else `$XDG_CONFIG_HOME/qwartz/models`, else
    /// `~/.config/qwartz/models`. An app opened from Finder only sees `XDG_CONFIG_HOME` if it was set with
    /// `launchctl setenv`, not in a shell profile.
    var customModelsFolder: URL {
        if let override = environment["QWARTZ_MODELS_DIR"], !override.isEmpty {
            return URL(filePath: override, directoryHint: .isDirectory)
        }
        let config = environment["XDG_CONFIG_HOME"].flatMap { $0.hasPrefix("/") ? URL(filePath: $0, directoryHint: .isDirectory) : nil }
            ?? URL.homeDirectory.appending(path: ".config", directoryHint: .isDirectory)
        return config.appending(path: "qwartz/models", directoryHint: .isDirectory)
    }

    /// The engine actually used: `QWARTZ_ENGINE` (scheme or shell) wins over Settings.
    var effectiveEngine: WorkerConfiguration.Engine {
        environment["QWARTZ_ENGINE"].flatMap(WorkerConfiguration.Engine.init(rawValue:)) ?? engine
    }

    /// The worker folder, in order: Settings, `QWARTZ_WORKER_DIR`, this checkout (Debug builds only, from
    /// Info.plist), then the copy inside the app bundle (Milestone 6).
    var workerDirectory: URL? {
        let configured: [String?] = [
            workerDirectoryOverride,
            environment["QWARTZ_WORKER_DIR"],
            bundle.object(forInfoDictionaryKey: "QwartzDevWorkerDirectory") as? String,
        ]
        for case let path? in configured where !path.isEmpty {
            return URL(filePath: path, directoryHint: .isDirectory).standardizedFileURL
        }
        if let bundled = bundle.resourceURL?.appending(path: "worker", directoryHint: .isDirectory),
            FileManager.default.fileExists(atPath: bundled.path)
        {
            return bundled
        }
        return nil
    }

    func workerConfiguration() -> WorkerConfiguration? {
        guard let workerDirectory else { return nil }
        return WorkerConfiguration(
            workerDirectory: workerDirectory, engine: effectiveEngine, logFile: logFile, modelsDirectory: customModelsFolder)
    }
}
