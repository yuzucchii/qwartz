import AppKit
import Foundation
import Observation

/// The sidebar's sections. Kept in the app model so actions ("Use as Reference") can switch screens.
enum AppSection: String, CaseIterable, Identifiable {
    case generate, edit, history
    var id: String { rawValue }

    var title: String {
        switch self {
        case .generate: "Generate"
        case .edit: "Edit"
        case .history: "History"
        }
    }

    var icon: String {
        switch self {
        case .generate: "sparkles"
        case .edit: "paintbrush"
        case .history: "clock"
        }
    }
}

/// The app's state: the worker, the models it offers, what's loaded, and system resources.
@MainActor
@Observable
final class AppModel {
    struct LoadedModel: Equatable {
        var key: String
        var checkpoint: String
        var bits: Int?
        var lowRam: Bool
    }

    let settings: AppSettings
    let queue: JobQueue
    let generate = GenerateModel()
    let edit = EditModel()

    private(set) var workerState: WorkerState = .stopped
    private(set) var ready: ReadyInfo?
    private(set) var models: [ModelInfo] = []
    /// Folders in the custom models folder that can't run, with the reason.
    private(set) var unusableModels: [UnusableModel] = []
    var section: AppSection = .generate
    private(set) var loaded: LoadedModel?
    private(set) var workerStats: WorkerStats?
    private(set) var system: SystemSnapshot?
    private(set) var logTail: [String] = []
    /// Why the worker couldn't start (missing folder, launch failure, no answer). Cleared on the next try.
    var launchProblem: String?

    private(set) var client: WorkerClient?
    @ObservationIgnored private var notificationsTask: Task<Void, Never>?
    @ObservationIgnored private var samplerTask: Task<Void, Never>?
    @ObservationIgnored private var sampler = SystemSampler()
    @ObservationIgnored private var starting = false

    init(settings: AppSettings) {
        self.settings = settings
        queue = JobQueue()
        queue.app = self
    }

    /// Tests set QWARTZ_NO_AUTOSTART, because the test host is the app itself.
    var autostartAllowed: Bool { settings.environment["QWARTZ_NO_AUTOSTART"] != "1" }

    var isCrashed: Bool {
        if case .crashed = workerState { return true }
        return false
    }

    func model(_ key: String) -> ModelInfo? { models.first { $0.key == key } }

    // MARK: Worker lifecycle

    func startWorker() async {
        guard !starting, !workerState.isRunning else { return }
        starting = true
        defer { starting = false }
        launchProblem = nil
        guard let configuration = settings.workerConfiguration() else {
            launchProblem = "No worker folder is set. Choose one in Settings."
            return
        }
        if let problem = configuration.problem {
            launchProblem = problem
            return
        }
        let client = WorkerClient(configuration: configuration)
        attach(client)
        do {
            ready = try await client.start()
            queue.message = nil
            try await refreshModels()
        } catch {
            launchProblem = error.localizedDescription
        }
        startSampling()
    }

    func stopWorker() async {
        guard let client else { return }
        queue.cancelAll()
        await client.stop()
        detach()
        workerState = .stopped
    }

    func restartWorker() async {
        await stopWorker()
        await startWorker()
    }

    /// Starts the worker if it's stopped. A crashed worker waits for the user to restart it.
    func ensureWorker() async throws -> WorkerClient {
        if workerState == .stopped || client == nil { await startWorker() }
        guard let client, workerState.isRunning else {
            if case .crashed(let exit) = workerState { throw WorkerError.exited(exit) }
            throw WorkerError.launchFailed(launchProblem ?? "The worker isn't running.")
        }
        return client
    }

    func refreshModels() async throws {
        guard let client else { throw WorkerError.notRunning }
        if case .models(let list, let unusable) = try await client.request(.models) {
            models = list
            unusableModels = unusable
        }
    }

    /// "Use as Reference": the image becomes the one being edited, and the Edit screen opens.
    func useAsReference(_ url: URL) {
        edit.useAsFirst(url)
        section = .edit
    }

    /// "Use as Init Image": Generate starts from this image.
    func useAsInitImage(_ url: URL) {
        generate.initImage = url
        section = .generate
    }

    /// Shows the custom models folder in Finder, creating the (empty) folder first if it's missing.
    func openModelsFolder() {
        let folder = settings.customModelsFolder
        do {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            NSWorkspace.shared.open(folder)
        } catch {
            queue.report(error)
        }
    }

    func simulateCrash() async {
        await client?.sendSignal(SIGKILL)
    }

    private func attach(_ client: WorkerClient) {
        detach()
        self.client = client
        notificationsTask = Task { [weak self] in
            for await note in client.notifications {
                self?.handle(note, from: client)
            }
        }
    }

    private func detach() {
        notificationsTask?.cancel()
        notificationsTask = nil
        client = nil
        ready = nil
        loaded = nil
        workerStats = nil
    }

    private func handle(_ note: WorkerNotification, from source: WorkerClient) {
        guard source === client else { return }
        switch note {
        case .state(let state):
            workerState = state
            if !state.isRunning {
                ready = nil
                loaded = nil
                workerStats = nil
            }
        case .event(.stats(let stats)):
            workerStats = stats
            if stats.model == nil { loaded = nil }
        case .event:
            break
        case .log(let line):
            logTail.append(line)
            if logTail.count > WorkerLog.tailLimit { logTail.removeFirst(logTail.count - WorkerLog.tailLimit) }
        }
    }

    // MARK: Models

    /// Loads `model` unless it's already loaded with the same options. Download progress (when the
    /// weights aren't cached yet) goes to `progress`. Throws `JobCancelled` if the load was cancelled.
    func ensureLoaded(_ model: ModelInfo, lowRam: Bool, progress: (WorkerEvent) -> Void) async throws {
        if let loaded, loaded.key == model.key, loaded.lowRam == lowRam { return }
        let client = try await ensureWorker()
        let params = LoadParams(model: model.key, lowRam: lowRam, computePrecision: computePrecision)
        let job = try await client.send(.load(params))
        var cached = model.defaultCheckpoint?.cached ?? true
        for try await event in job.events {
            switch event {
            case .loaded(let info):
                loaded = LoadedModel(key: info.model, checkpoint: info.checkpoint, bits: info.bits, lowRam: lowRam)
            case .cancelled:
                throw JobCancelled()
            case .downloadProgress:
                cached = false
                progress(event)
            default:
                progress(event)
            }
        }
        if !cached { try? await refreshModels() }
    }

    /// Whether queuing a job for `model` would download its weights first.
    func needsDownload(_ model: ModelInfo) -> Bool {
        !(model.defaultCheckpoint?.cached ?? true) && loaded?.key != model.key
    }

    func unload() async {
        guard let client, loaded != nil, workerState == .idle else { return }
        do {
            _ = try await client.request(.unload)
            loaded = nil
        } catch {
            queue.report(error)
        }
    }

    /// M1-family GPUs need float16 compute (RECON §10); newer chips keep mflux's default.
    private var computePrecision: String? {
        guard let chip = ready?.chip, chip.range(of: #"\bM1\b"#, options: .regularExpression) != nil else { return nil }
        return "float16"
    }

    // MARK: Resources

    /// Samples system resources every 2 seconds for the status bar.
    func startSampling() {
        guard samplerTask == nil else { return }
        samplerTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                let pid = await self.client?.pid
                self.system = self.sampler.sample(workerPID: pid)
                try? await Task.sleep(for: .seconds(2))
            }
        }
    }
}

struct JobCancelled: Error {}
