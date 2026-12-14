import Foundation
import Observation

/// What happens to the chat model when an image job gets the GPU (spec E). Either way, chat and images never run
/// at the same time.
enum ChatMemoryRule: String, CaseIterable, Identifiable, Sendable {
    /// The chat worker unloads its model before every image job (the default).
    case free
    /// It stays loaded when the image model's peak plus the chat model fit in the GPU working set.
    case keepWhenFits

    var id: String { rawValue }

    var label: String {
        switch self {
        case .free: "Free it"
        case .keepWhenFits: "Keep it when both fit"
        }
    }
}

/// User settings, kept in UserDefaults. Defaults that depend on memory come from the RAM tier (RECON §10).
@MainActor
@Observable
final class AppSettings {
    private enum Key {
        static let workerDirectory = "workerDirectory"
        static let engine = "workerEngine"
        static let outputFolder = "outputFolder"
        static let lowRam = "lowRam"
        static let defaultGenerateModel = "defaultGenerateModel"
        static let defaultEditModel = "defaultEditModel"
        static let previewsByDefault = "previewsByDefault"
        static let idleUnloadMinutes = "idleUnloadMinutes"
        static let chatMemoryRule = "chatMemoryRule"
        static let chatImageModel = "chatImageModel"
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

    /// The model Generate starts with.
    var defaultGenerateModel: String {
        didSet { defaults.set(defaultGenerateModel, forKey: Key.defaultGenerateModel) }
    }

    /// The model Edit starts with. Only Qwen-Image-2.1 edits, so this doesn't depend on the tier.
    var defaultEditModel: String {
        didSet { defaults.set(defaultEditModel, forKey: Key.defaultEditModel) }
    }

    /// Whether new forms decode a live preview every few steps (each costs a VAE decode).
    var previewsByDefault: Bool {
        didSet { defaults.set(previewsByDefault, forKey: Key.previewsByDefault) }
    }

    /// Unload the model after this many minutes without a job; 0 means never.
    var idleUnloadMinutes: Int {
        didSet { defaults.set(idleUnloadMinutes, forKey: Key.idleUnloadMinutes) }
    }

    static let idleUnloadChoices = [0, 5, 10, 15, 30, 60]

    /// Settings → Chat, "Chat model memory during image jobs".
    var chatMemoryRule: ChatMemoryRule {
        didSet { defaults.set(chatMemoryRule.rawValue, forKey: Key.chatMemoryRule) }
    }

    /// Settings → Chat, "Images from chat use": the image model of the chat's `generate_image`. Until one is
    /// chosen, the default Generate model, following it when that changes.
    var chatImageModel: String {
        get { chatImageModelChoice ?? defaultGenerateModel }
        set { chatImageModelChoice = newValue }
    }

    private var chatImageModelChoice: String? {
        didSet { defaults.set(chatImageModelChoice, forKey: Key.chatImageModel) }
    }

    @ObservationIgnored let tier: RAMTier
    @ObservationIgnored let physicalMemoryGB: Double

    /// The Hugging Face token from Settings (spec H): `QWARTZ_TOKEN_FILE` if set, else
    /// `~/Library/Application Support/Qwartz/hf_token`. Tests can pass a store of their own.
    @ObservationIgnored let tokenStore: any TokenStore

    init(
        defaults: UserDefaults = .standard,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        bundle: Bundle = .main,
        physicalMemoryGB: Double = AppSettings.physicalMemoryGB,
        tokenStore: (any TokenStore)? = nil
    ) {
        let tier = RAMTier(physicalMemoryGB: physicalMemoryGB)
        self.tier = tier
        self.physicalMemoryGB = physicalMemoryGB
        self.defaults = defaults
        self.environment = environment
        self.bundle = bundle
        self.tokenStore = tokenStore ?? FileTokenStore(
            url: environment["QWARTZ_TOKEN_FILE"].flatMap { $0.isEmpty ? nil : URL(filePath: $0) } ?? Self.defaultTokenFile)
        workerDirectoryOverride = defaults.string(forKey: Key.workerDirectory) ?? ""
        engine = defaults.string(forKey: Key.engine).flatMap(Self.imageEngine(_:)) ?? .mflux
        outputFolderPath = defaults.string(forKey: Key.outputFolder) ?? Self.defaultOutputFolder.path
        lowRam = defaults.object(forKey: Key.lowRam) as? Bool ?? tier.lowRamByDefault
        defaultGenerateModel = defaults.string(forKey: Key.defaultGenerateModel) ?? tier.defaultGenerateModel
        defaultEditModel = defaults.string(forKey: Key.defaultEditModel) ?? "qwen-image-2.1-turbo"
        previewsByDefault = defaults.object(forKey: Key.previewsByDefault) as? Bool ?? tier.previewsByDefault
        idleUnloadMinutes = defaults.object(forKey: Key.idleUnloadMinutes) as? Int ?? 10
        chatMemoryRule = defaults.string(forKey: Key.chatMemoryRule).flatMap(ChatMemoryRule.init(rawValue:)) ?? .free
        chatImageModelChoice = defaults.string(forKey: Key.chatImageModel)
    }

    static let physicalMemoryGB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824

    static var defaultOutputFolder: URL {
        URL.picturesDirectory.appending(path: "Qwartz", directoryHint: .isDirectory)
    }

    static var defaultLogFile: URL {
        URL.libraryDirectory.appending(path: "Logs/Qwartz/worker.log")
    }

    static var defaultChatLogFile: URL {
        URL.libraryDirectory.appending(path: "Logs/Qwartz/chat-worker.log")
    }

    static var defaultTokenFile: URL {
        URL.applicationSupportDirectory.appending(path: "Qwartz/hf_token")
    }

    /// The image worker's log. `QWARTZ_LOG_FILE` overrides it (tests use their own).
    var logFile: URL {
        environment["QWARTZ_LOG_FILE"].map { URL(filePath: $0) } ?? Self.defaultLogFile
    }

    /// The chat worker's log. `QWARTZ_CHAT_LOG_FILE` overrides it (tests use their own).
    var chatLogFile: URL {
        environment["QWARTZ_CHAT_LOG_FILE"].map { URL(filePath: $0) } ?? Self.defaultChatLogFile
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

    /// The image worker's engine actually used: `QWARTZ_ENGINE` (scheme or shell) wins over Settings. The chat
    /// worker follows it (`chatWorkerConfiguration`).
    var effectiveEngine: WorkerConfiguration.Engine {
        environment["QWARTZ_ENGINE"].flatMap(Self.imageEngine(_:)) ?? engine
    }

    /// An engine name that can run the image worker; `mlxlm` runs only the chat worker.
    private static func imageEngine(_ name: String) -> WorkerConfiguration.Engine? {
        WorkerConfiguration.Engine(rawValue: name).flatMap { $0.runs(.image) ? $0 : nil }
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

    /// How to run the hub helper, with the token as it is now: ask again after the token changes.
    /// `QWARTZ_HUB_FIXTURES` (recorded answers) and `QWARTZ_HF_COMMAND` (a fake `hf`) are for tests.
    func hubConfiguration() -> HubConfiguration? {
        guard let workerDirectory else { return nil }
        return HubConfiguration(
            workerDirectory: workerDirectory,
            fixtures: environment["QWARTZ_HUB_FIXTURES"].flatMap { $0.isEmpty ? nil : URL(filePath: $0, directoryHint: .isDirectory) },
            hfCommand: environment["QWARTZ_HF_COMMAND"].flatMap { $0.isEmpty ? nil : $0 },
            token: tokenStore.read(),
            baseEnvironment: environment)
    }

    /// The image worker. With the fake engine, `QWARTZ_FAKE_IMAGE_DELAY` (tests) sets its pause per step.
    func workerConfiguration() -> WorkerConfiguration? {
        guard let workerDirectory else { return nil }
        let engine = effectiveEngine
        let delay = environment["QWARTZ_FAKE_IMAGE_DELAY"].flatMap { engine == .fake && !$0.isEmpty ? $0 : nil }
        // The Settings token reaches the image worker too, for built-in downloads (spec H).
        return WorkerConfiguration(
            workerDirectory: workerDirectory, role: .image, engine: engine,
            extraArguments: delay.map { ["--fake-step-delay", $0] } ?? [], logFile: logFile,
            modelsDirectory: customModelsFolder, token: tokenStore.read())
    }

    /// The chat worker: the fake chat engine when the image worker runs the fake engine, else mlx-lm. It scans the
    /// same models folder and gets no token: it never downloads, and spec H gives the Settings token only to the hub
    /// helper and the image worker. With the fake engine, `QWARTZ_FAKE_CHAT_DELAY` (tests) sets its pause per word.
    func chatWorkerConfiguration() -> WorkerConfiguration? {
        guard let workerDirectory else { return nil }
        let engine: WorkerConfiguration.Engine = effectiveEngine == .fake ? .fake : .mlxlm
        let delay = environment["QWARTZ_FAKE_CHAT_DELAY"].flatMap { engine == .fake && !$0.isEmpty ? $0 : nil }
        return WorkerConfiguration(
            workerDirectory: workerDirectory, role: .chat, engine: engine,
            extraArguments: delay.map { ["--fake-step-delay", $0] } ?? [], logFile: chatLogFile,
            modelsDirectory: customModelsFolder)
    }
}
