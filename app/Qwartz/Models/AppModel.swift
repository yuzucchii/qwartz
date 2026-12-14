import AppKit
import Foundation
import Observation

/// The sidebar's sections. Kept in the app model so actions ("Use as Reference") can switch screens.
enum AppSection: String, CaseIterable, Identifiable {
    case generate, edit, history, chat, models
    var id: String { rawValue }

    var title: String {
        switch self {
        case .generate: "Generate"
        case .edit: "Edit"
        case .history: "History"
        case .chat: "Chat"
        case .models: "Models"
        }
    }

    var icon: String {
        switch self {
        case .generate: "sparkles"
        case .edit: "paintbrush"
        case .history: "clock"
        case .chat: "bubble.left.and.text.bubble.right"
        case .models: "shippingbox"
        }
    }
}

/// The app's state: the two workers (image and chat), the models they offer, what's loaded, the GPU lease, and
/// system resources.
@MainActor
@Observable
final class AppModel {
    struct LoadedModel: Equatable {
        var key: String
        var checkpoint: String
        var bits: Int?
        var lowRam: Bool
    }

    /// The chat worker's model (PROTOCOL.md, Chat worker, load), with the hub helper's figures for it.
    struct ChatLoaded: Equatable {
        var key: String
        var label: String
        /// Its folder.
        var path: String
        var bits: Int?
        /// The model's default cap on prompt tokens.
        var contextLimit: Int
        /// Its memory once loaded, the context at its cap included (GB).
        var residentGb: Double
    }

    let settings: AppSettings
    let queue: JobQueue
    /// One GPU user at a time: an image job or a chat generation (spec E).
    let arbiter = ComputeArbiter()
    let history: HistoryStore
    /// The Models screen: search, installs and what the models folder holds (through the hub helper).
    let library: ModelLibrary
    let generate = GenerateModel()
    let edit = EditModel()
    /// The Chat screen and its agent loop, with the saved chats.
    let chat: ChatModel

    private(set) var workerState: WorkerState = .stopped
    private(set) var ready: ReadyInfo?
    private(set) var models: [ModelInfo] = []
    /// Folders in the custom models folder that can't run, with the reason.
    private(set) var unusableModels: [UnusableModel] = []
    var section: AppSection = .generate
    private(set) var loaded: LoadedModel?
    /// When the last job finished (or the app started). Idle unload counts from here.
    private(set) var lastActivity = Date.now
    /// A short note for the status bar, such as why the model was unloaded. Cleared by the next job.
    private(set) var statusNote: String?
    /// The unload in flight, if any: `ensureLoaded` waits for it so a queued job never meets a model that's going away.
    @ObservationIgnored private var unloading: Task<Void, Never>?
    private(set) var workerStats: WorkerStats?
    private(set) var system: SystemSnapshot?
    private(set) var logTail: [String] = []
    /// Why the worker couldn't start (missing folder, launch failure, no answer). Cleared on the next try.
    var launchProblem: String?
    /// The Settings token changed after the image worker started. The worker reads it only at launch, so its
    /// built-in downloads use the old one (or none) until it restarts (spec H).
    private(set) var workerTokenOutdated = false

    private(set) var client: WorkerClient?
    @ObservationIgnored private var notificationsTask: Task<Void, Never>?
    @ObservationIgnored private var samplerTask: Task<Void, Never>?
    @ObservationIgnored private var sampler = SystemSampler()
    @ObservationIgnored private var starting = false
    /// The image worker's restart in flight, if any: a second restart joins it.
    @ObservationIgnored private var restarting: Task<Void, Never>?

    // The chat worker (PROTOCOL.md, Chat worker): a second process with its own state, model, log and idle clock.
    // Its exits and errors never reach `queue`, so they never drop image jobs.
    private(set) var chatClient: WorkerClient?
    private(set) var chatWorkerState: WorkerState = .stopped
    private(set) var chatReady: ReadyInfo?
    private(set) var chatLoaded: ChatLoaded?
    private(set) var chatStats: WorkerStats?
    private(set) var chatLogTail: [String] = []
    /// When the chat model was last loaded or used. Its idle unload counts from here.
    private(set) var chatLastActivity = Date.now
    /// Why the chat worker couldn't start. Cleared on the next try.
    var chatLaunchProblem: String?
    /// A short note for the chat's status line: why its model was unloaded, or the worker stopped. Cleared by the
    /// next load or reply.
    private(set) var chatStatusNote: String?
    /// How long an image job waits for the chat worker's `unloaded` before it kills the worker (spec E).
    @ObservationIgnored var chatUnloadTimeout: Duration = .seconds(10)
    @ObservationIgnored private var chatNotificationsTask: Task<Void, Never>?
    /// The chat worker's start in flight, if any (until `ready` or the failure): a second start, and a message that
    /// needs the worker, wait for it.
    @ObservationIgnored private var chatStarting: Task<Void, Never>?
    /// The chat worker's restart in flight, if any: a second restart joins it.
    @ObservationIgnored private var chatRestarting: Task<Void, Never>?
    /// The chat model's unload in flight, if any: a load waits for it, and a second unload joins it.
    @ObservationIgnored private var chatUnloading: Task<Void, Never>?

    /// `history` and `chats` default to in-memory stores (tests); the app passes `HistoryStore.forApp` and
    /// `ChatStore.forApp`. `library` defaults to one that moves removed models to the Trash.
    init(settings: AppSettings, history: HistoryStore? = nil, chats: ChatStore? = nil, library: ModelLibrary? = nil) {
        self.settings = settings
        self.history = history ?? .inMemory()
        self.library = library ?? ModelLibrary(settings: settings)
        queue = JobQueue()
        chat = ChatModel(store: chats ?? .inMemory())
        queue.app = self
        chat.app = self
        queue.onFinished = { [weak self] result in self?.history.record(result) }
        self.library.onChange = { [weak self] in
            Task { await self?.modelsFolderChanged() }
        }
        self.library.onDownloadBuiltinImage = { [weak self] key in
            Task { await self?.downloadBuiltinImage(key) }
        }
        self.library.onTokenChange = { [weak self] in self?.tokenChanged() }
        self.library.workingSetBytes = { [weak self] in
            self?.ready?.gpuWorkingSetGb.map { Int64($0 * 1e9) }
        }
        generate.modelKey = settings.defaultGenerateModel
        generate.showPreviews = settings.previewsByDefault
        edit.modelKey = settings.defaultEditModel
        edit.showPreviews = settings.previewsByDefault
    }

    /// Tests set QWARTZ_NO_AUTOSTART, because the test host is the app itself.
    var autostartAllowed: Bool { settings.environment["QWARTZ_NO_AUTOSTART"] != "1" }

    var isCrashed: Bool {
        if case .crashed = workerState { return true }
        return false
    }

    func model(_ key: String) -> ModelInfo? { models.first { $0.key == key } }

    /// The image models Settings → Chat offers for the chat's images: those that make an image from a prompt and are
    /// on this Mac (downloaded built-ins, custom folders). The chat never downloads one without asking.
    var chatImageModels: [ModelInfo] {
        models.filter { $0.modes.contains("txt2img") && ($0.defaultCheckpoint?.cached ?? true) }
    }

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
        queue.dropAll()
        await client.stop()
        // A restart that overlapped this stop may have started a new worker meanwhile: that one stays.
        guard client === self.client else { return }
        detach()
        workerState = .stopped
    }

    /// Stops the worker and starts a new one. A second call while one runs (a double click, the banner and the menu)
    /// joins it, rather than stopping the worker it is starting.
    func restartWorker() async {
        if let restarting { return await restarting.value }
        let task = Task { @MainActor in
            await self.stopWorker()
            await self.startWorker()
        }
        restarting = task
        await task.value
        if restarting == task { restarting = nil }
    }

    /// Settings saved or cleared the token: a worker started with another one needs a restart to use it.
    private func tokenChanged() {
        workerTokenOutdated = client.map { $0.configuration.token != settings.tokenStore.read() } ?? false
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

    /// The Models screen installed or removed a folder: the image worker lists its models again, if it runs.
    func modelsFolderChanged() async {
        guard client != nil, workerState.isRunning else { return }
        do {
            try await refreshModels()
        } catch {
            queue.report(error)
        }
    }

    /// Queues the image worker's `download` of a built-in image model (Models → Download), starting the worker
    /// if needed. It waits its turn behind image jobs.
    func downloadBuiltinImage(_ key: String) async {
        if model(key) == nil {
            do {
                _ = try await ensureWorker()
            } catch {
                queue.report(error)
                return
            }
        }
        guard let model = model(key) else {
            queue.message = "The image worker doesn't offer the model \(key). Restart the worker and try again."
            return
        }
        guard !queue.isDownloading(key) else { return }
        queue.enqueue([JobQueue.Job(model: model, lowRam: settings.lowRam, work: .download(model: model))])
    }

    /// A download job ended: the worker's list says whether the model is cached now, and so does the Models
    /// screen's, once it has been read.
    func downloadEnded() async {
        try? await refreshModels()
        if library.scan != nil { await library.refresh() }
    }

    /// "Use as Reference": the image becomes the one being edited, and the Edit screen opens.
    func useAsReference(_ url: URL) {
        edit.useAsFirst(url)
        section = .edit
    }

    /// "Reuse Settings": fills Generate or Edit from a History row and opens that screen. Rows this app
    /// recorded carry their exact request; imported rows give what their sidecar had, and their model and
    /// steps only when the model is one Qwartz knows.
    func reuse(_ item: HistoryItem) {
        guard item.isLive else { return }
        if let params = item.editParams {
            edit.apply(params, modelKey: item.modelKey)
            section = .edit
            return
        }
        if let params = item.generateParams {
            generate.apply(params, modelKey: item.modelKey)
            section = .generate
            return
        }
        let known = model(item.modelKey) != nil
        if item.isEdit {
            let params = EditParams(
                prompt: item.prompt, negativePrompt: item.negativePrompt, seed: item.seed ?? edit.fixedSeed,
                steps: known ? item.steps : nil, guidance: item.guidance, references: item.references, outputPath: "")
            edit.apply(params, modelKey: known ? item.modelKey : edit.modelKey)
            section = .edit
        } else {
            let size = model(generate.modelKey).map { generate.size(for: $0) } ?? (1024, 1024)
            let params = GenerateParams(
                prompt: item.prompt, negativePrompt: item.negativePrompt, seed: item.seed ?? generate.fixedSeed,
                steps: known ? item.steps : nil, guidance: item.guidance, width: item.width ?? size.0,
                height: item.height ?? size.1, initImage: item.initImage, imageStrength: item.imageStrength, outputPath: "")
            generate.apply(params, modelKey: known ? item.modelKey : generate.modelKey)
            section = .generate
        }
    }

    /// A History row waiting for the user to confirm Move to Trash. The dialog sits on HistoryView's root:
    /// a dialog attached inside a context menu or `Menu` never appears.
    private(set) var pendingTrash: HistoryItem?

    func requestTrash(_ item: HistoryItem) {
        if item.isLive { pendingTrash = item }
    }

    func cancelTrash() { pendingTrash = nil }

    /// Moves `item` (or the pending row) to the Trash; a failure shows in the message banner.
    func confirmTrash(_ item: HistoryItem? = nil) {
        guard let item = item ?? pendingTrash else { return }
        pendingTrash = nil
        guard item.isLive else { return }  // already gone from History
        do {
            try history.moveToTrash(item)
        } catch {
            queue.report(error)
        }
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

    func simulateChatCrash() async {
        await chatClient?.sendSignal(SIGKILL)
    }

    private func attach(_ client: WorkerClient) {
        detach()
        self.client = client
        tokenChanged()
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
        workerTokenOutdated = false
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

    // MARK: Chat worker

    var isChatCrashed: Bool {
        if case .crashed = chatWorkerState { return true }
        return false
    }

    /// Starts the chat worker without loading a model (the Chat screen does this when it first opens). A call while
    /// a start runs joins it, so it returns once that worker has said `ready` or failed.
    func startChatWorker() async {
        if let chatStarting { return await chatStarting.value }
        guard !chatWorkerState.isRunning else { return }
        // In a task of its own, which runs to `ready` even if the caller is cancelled meanwhile: a start cut short
        // leaves the worker running but `starting` for good, which every later message would wait on.
        let task = Task { @MainActor in
            await self.launchChatWorker()
            self.chatStarting = nil  // before any caller resumes: one that starts again then starts anew
        }
        chatStarting = task
        await task.value
    }

    private func launchChatWorker() async {
        chatLaunchProblem = nil
        guard let configuration = settings.chatWorkerConfiguration() else {
            chatLaunchProblem = "No worker folder is set. Choose one in Settings."
            return
        }
        if let problem = configuration.problem {
            chatLaunchProblem = problem
            return
        }
        let client = WorkerClient(configuration: configuration)
        attachChat(client)
        do {
            chatReady = try await client.start()
        } catch {
            chatLaunchProblem = error.localizedDescription
        }
        startSampling()
    }

    /// Stops the chat worker. Image jobs carry on.
    func stopChatWorker() async {
        await chatUnloading?.value
        guard let client = chatClient else { return }
        await client.stop()
        // A restart that overlapped this stop may have started a new worker meanwhile: that one stays.
        guard client === chatClient else { return }
        detachChat()
        chatWorkerState = .stopped
    }

    /// Stops the chat worker and starts a new one. A second call while one runs (a double click, Restart Chat Worker
    /// during the turn's own restart) joins it, rather than stopping the worker it is starting.
    func restartChatWorker() async {
        if let chatRestarting { return await chatRestarting.value }
        let task = Task { @MainActor in
            await self.stopChatWorker()
            await self.chatStarting?.value  // a start that was running: the stop ended it
            await self.startChatWorker()
        }
        chatRestarting = task
        await task.value
        if chatRestarting == task { chatRestarting = nil }
    }

    /// Restart Chat Worker (the banner and the Worker menu). A turn using the chat worker stops first: one that saw its
    /// worker go would restart it on its own as well. A turn waiting for the GPU or making its images goes on, and
    /// meets the new worker when it next needs one.
    func restartChatWorkerByUser() async {
        if chat.isUsingChatWorker { chat.stopTurn() }
        await restartChatWorker()
    }

    /// Settings' Restart Workers to Apply: the worker folder and the engine are both workers', so a chat worker that
    /// was started restarts too. One that wasn't stays stopped.
    func restartWorkersToApply() async {
        await restartWorker()
        if chatClient != nil { await restartChatWorkerByUser() }
    }

    /// Before quitting: the chat's turn stops (so it neither restarts its worker nor continues), then both workers
    /// stop together, each with `shutdown`, then signals if it doesn't exit.
    func stopWorkers() async {
        chat.stopTurn()
        async let chatStopped: Void = stopChatWorker()
        async let imageStopped: Void = stopWorker()
        _ = await (chatStopped, imageStopped)
    }

    /// Whether Unload Chat Model can run now: a chat model is loaded and no chat is answering or waiting for the GPU.
    var canUnloadChat: Bool {
        chatLoaded != nil && chatWorkerState == .idle && chat.turn == nil && arbiter.holder?.isChat != true
    }

    /// Unload Chat Model (the Worker menu): frees the chat model's memory. The next message loads it again.
    func unloadChatModel() async {
        guard canUnloadChat else { return }
        await unloadChat(timeout: chatUnloadTimeout)
    }

    /// Starts the chat worker if it's stopped. A crashed one throws `exited`: the chat decides whether to restart it
    /// (once per message, spec F). It returns only a worker that has said `ready`: an unload, a restart or a start
    /// in flight ends first (an unload that doesn't answer in time kills the worker, and a new one starts here).
    func ensureChatWorker() async throws -> WorkerClient {
        await chatUnloading?.value
        await chatRestarting?.value
        await chatStarting?.value
        if chatWorkerState == .stopped || chatClient == nil { await startChatWorker() }
        guard let chatClient, chatWorkerState.isRunning else {
            if case .crashed(let exit) = chatWorkerState { throw WorkerError.exited(exit) }
            throw WorkerError.launchFailed(chatLaunchProblem ?? "The chat worker isn't running.")
        }
        return chatClient
    }

    /// Loads `model` in the chat worker unless it's loaded already, starting the worker if needed, and returns that
    /// worker. Call it while holding the chat's lease, after `prepareForChat`. Throws `JobCancelled` if the load was
    /// cancelled.
    @discardableResult
    func ensureChatLoaded(_ model: ChatModelInfo) async throws -> WorkerClient {
        await chatUnloading?.value
        if chatLoaded?.key == model.key, chatWorkerState.isRunning, let chatClient { return chatClient }
        let client = try await ensureChatWorker()
        let reply = try await client.request(.loadChat(ChatLoadParams(model: model.key)))
        switch reply {
        case .loaded(let info):
            chatLoaded = ChatLoaded(
                key: info.model, label: model.label, path: info.checkpoint, bits: info.bits,
                contextLimit: info.contextLimit ?? model.contextLimit, residentGb: model.residentGb)
            noteChatActivity()
            return client
        case .cancelled:
            throw JobCancelled()
        default:
            throw WorkerError.unexpectedReply("\(reply)")
        }
    }

    /// Frees the chat model's memory, joining an unload already in flight. The worker answers `unloaded` after it has
    /// saved the prompt cache. A reply still ending (Stop releases the lease at once) is cancelled and gets until
    /// `timeout` to end. If the worker hasn't answered by then, or fails, it is killed and this waits for its exit
    /// (spec E): an image job never waits longer, and a chat worker that misbehaves never stops the image queue.
    func unloadChat(timeout: Duration = .seconds(10)) async {
        if let chatUnloading { return await chatUnloading.value }
        guard let client = chatClient, chatWorkerState.isRunning else {
            chatLoaded = nil
            return
        }
        let task = Task { @MainActor in
            let deadline = ContinuousClock.now + timeout
            do {
                guard await self.settleChat(client, until: deadline) else { throw WorkerError.busy }
                _ = try await client.request(.unload, timeout: max(deadline - ContinuousClock.now, .milliseconds(1)))
                self.chatLoaded = nil
                return
            } catch {
                // A worker that has exited holds no memory any more.
                guard await client.state.isRunning else {
                    self.chatLoaded = nil
                    return
                }
                client.log.append("[qwartz] no unloaded within \(timeout) (\(error.localizedDescription)); killing the chat worker")
            }
            await self.killChatWorker(client)
        }
        chatUnloading = task
        await task.value
        chatUnloading = nil
    }

    /// Waits until the chat worker is idle, cancelling what it runs. True when it is idle or has exited, false if
    /// it is still busy at `deadline` or the calling task was cancelled (the sleep can't wait in a cancelled task).
    private func settleChat(_ client: WorkerClient, until deadline: ContinuousClock.Instant) async -> Bool {
        var cancelled = false
        while true {
            let state = await client.state
            if state == .idle || !state.isRunning { return true }
            if !cancelled, state != .starting {
                await client.cancelActiveWork()
                cancelled = true
            }
            guard ContinuousClock.now < deadline, !Task.isCancelled else { return false }
            try? await Task.sleep(for: .milliseconds(20))
        }
    }

    /// Waits until the chat worker runs nothing, before a chat sends it work: a reply cancelled by Stop may still be
    /// ending (Stop lets go of the lease at once). False if it is still busy after `chatUnloadTimeout`.
    func settleChatWorker() async -> Bool {
        guard let client = chatClient else { return true }
        return await settleChat(client, until: ContinuousClock.now + chatUnloadTimeout)
    }

    /// Kills a chat worker that didn't unload or end its reply in time (for an image job, an idle unload or Unload
    /// Chat Model). It counts as stopped, not crashed: the next message starts it again.
    private func killChatWorker(_ client: WorkerClient) async {
        await client.forceStop()
        guard client === chatClient else { return }
        detachChat()
        chatWorkerState = .stopped
        chatStatusNote = "The chat worker didn't answer in time, so Qwartz stopped it. It starts again with the next message."
    }

    /// Called when a chat reply starts or ends: the chat model's idle unload counts from the last call.
    func noteChatActivity(_ date: Date = .now) {
        chatLastActivity = date
        chatStatusNote = nil
    }

    /// Unloads the chat model if it hasn't been used for `settings.idleUnloadMinutes` (its own clock). Never while
    /// a chat holds the GPU lease or the worker is busy, and never when set to 0.
    @discardableResult
    func unloadChatIfIdle(now: Date = .now) async -> Bool {
        let minutes = settings.idleUnloadMinutes
        guard minutes > 0, let current = chatLoaded, let client = chatClient, arbiter.holder?.isChat != true,
            now.timeIntervalSince(chatLastActivity) >= Double(minutes) * 60,
            await client.state == .idle  // the client's own state: `chatWorkerState` follows it a moment later
        else { return false }
        await unloadChat()
        guard chatLoaded == nil, chatWorkerState.isRunning else { return false }
        chatStatusNote = "Unloaded \(current.label) after \(minutes) minutes idle to free memory."
        return true
    }

    private func attachChat(_ client: WorkerClient) {
        detachChat()
        chatClient = client
        chatNotificationsTask = Task { [weak self] in
            for await note in client.notifications {
                self?.handleChat(note, from: client)
            }
        }
    }

    private func detachChat() {
        chatNotificationsTask?.cancel()
        chatNotificationsTask = nil
        chatClient = nil
        chatReady = nil
        chatLoaded = nil
        chatStats = nil
    }

    private func handleChat(_ note: WorkerNotification, from source: WorkerClient) {
        guard source === chatClient else { return }
        switch note {
        case .state(let state):
            chatWorkerState = state
            if !state.isRunning {
                chatReady = nil
                chatLoaded = nil
                chatStats = nil
            }
        case .event(.stats(let stats)):
            chatStats = stats
            if stats.model == nil { chatLoaded = nil }
        case .event:
            break
        case .log(let line):
            chatLogTail.append(line)
            if chatLogTail.count > WorkerLog.tailLimit { chatLogTail.removeFirst(chatLogTail.count - WorkerLog.tailLimit) }
        }
    }

    // MARK: Memory: one GPU lease, and the user's rule (spec E)

    /// What the two workers' models must fit in together: the GPU working set a worker reports (12.7 GB on a 16 GB
    /// Mac), else three quarters of the RAM.
    var budgetGB: Double {
        ready?.gpuWorkingSetGb ?? chatReady?.gpuWorkingSetGb ?? settings.physicalMemoryGB * 0.75
    }

    /// Whether two models' memory fits in `budget`. Compared in hundredths of a GB: the figures come to 0.1 GB, and
    /// a sum that equals the budget can land a hair above it in floating point (2.4 + 10.3 against 12.7).
    static func fits(_ first: Double, _ second: Double, in budget: Double) -> Bool {
        ((first + second) * 100).rounded() <= (budget * 100).rounded()
    }

    /// Called by an image job holding the lease, before its model loads. The chat model is unloaded when the rule
    /// is "Free it", or when the image's peak plus the chat model wouldn't fit; either way a reply still ending
    /// stops first, so the two never compute at once. `phase` hears what the job waits for meanwhile.
    func prepareForImage(_ job: JobQueue.Job, phase: (JobQueue.Phase) -> Void = { _ in }) async {
        if let chatUnloading {
            phase(.freeingChatMemory)
            await chatUnloading.value
        }
        guard let client = chatClient, chatWorkerState.isRunning else { return }
        let chat = chatLoaded
        if let chat, settings.chatMemoryRule == .keepWhenFits,
            Self.fits(job.model.peakGb ?? 15, chat.residentGb, in: budgetGB)
        {
            if await client.state != .idle { phase(.waitingForChat) }
            let settled = await settleChat(client, until: ContinuousClock.now + chatUnloadTimeout)
            if !settled { await killChatWorker(client) }
            return
        }
        if chat == nil {
            // Nothing loaded and nothing running: a worker still starting has no model yet either.
            let state = await client.state
            if state == .idle || state == .starting { return }
        }
        phase(.freeingChatMemory)
        await unloadChat(timeout: chatUnloadTimeout)
        if let chat, chatLoaded == nil, chatWorkerState.isRunning {
            chatStatusNote = "Unloaded \(chat.label) while images generate."
        }
    }

    /// Called by a chat holding the lease, before its model loads. An image model whose resident memory plus the
    /// chat model's wouldn't fit is unloaded first, even with image jobs queued (they wait for the lease), and the
    /// status bar says so. Z-Image stays beside the big chat model; Qwen-Image doesn't.
    ///
    /// A built-in download doesn't take the lease, and the image worker keeps its model loaded through it and can't
    /// unload until it ends. So when the image model has to go, the chat waits for the download to finish (its
    /// status line says so) rather than loading beside it (call). Cancelling the calling task (the chat's Stop)
    /// ends the wait without unloading; the caller checks for cancellation afterwards.
    ///
    /// Returns the note when it unloaded the image model, for the chat's status line (the status bar has it too).
    @discardableResult
    func prepareForChat(_ chat: ChatModelInfo) async -> String? {
        await finishUnloading()
        guard arbiter.holder?.isChat == true, let current = loaded, workerState.isRunning,
            !Self.fits(model(current.key)?.residentGb ?? 10, chat.residentGb, in: budgetGB)
        else { return nil }
        let label = model(current.key)?.label ?? current.key
        let note = "Waiting for the download to finish, then \(label) is unloaded to make room for \(chat.label)."
        defer { if chatStatusNote == note { chatStatusNote = nil } }
        while !(await imageWorkerIsIdle()) {
            chatStatusNote = note
            try? await Task.sleep(for: .milliseconds(50))
            // Stopped, or the worker exited (its model went with it).
            guard !Task.isCancelled, loaded == current, workerState.isRunning else { return nil }
        }
        await unloadForChat()
        guard loaded == nil else { return nil }
        let unloaded = "Unloaded \(label) to make room for \(chat.label)."
        statusNote = unloaded
        return unloaded
    }

    /// Whether the image worker runs nothing: its client's own state, and `workerState`, which follows it a moment
    /// later (`unloadForChat` reads that one).
    private func imageWorkerIsIdle() async -> Bool {
        guard let client else { return true }
        return await client.state == .idle && workerState == .idle
    }

    /// The image model's `unload` for a chat: unlike `unload()` it runs while image jobs are queued, because none
    /// of them can start while the chat holds the lease. Only a chat holding it may call this.
    private func unloadForChat() async {
        if let unloading { return await unloading.value }
        guard arbiter.holder?.isChat == true, let client, loaded != nil, workerState == .idle else { return }
        let task = Task { @MainActor in
            do {
                _ = try await client.request(.unload)
                self.loaded = nil
            } catch {
                let label = self.loaded.map { self.model($0.key)?.label ?? $0.key } ?? "the image model"
                self.statusNote = "Couldn't unload \(label) for the chat: \(error.localizedDescription)"
            }
        }
        unloading = task
        await task.value
        unloading = nil
    }

    // MARK: Models

    /// Loads `model` unless it's already loaded with the same options. Download progress (when the
    /// weights aren't cached yet) goes to `progress`. Throws `JobCancelled` if the load was cancelled.
    func ensureLoaded(_ model: ModelInfo, lowRam: Bool, progress: (WorkerEvent) -> Void) async throws {
        await finishUnloading()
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

    /// Waits for an unload in flight: a job queued meanwhile loads again afterwards.
    func finishUnloading() async {
        if let unloading { await unloading.value }
    }

    /// Whether Unload Model can run now: never while jobs are queued or running, even between two of them.
    var canUnload: Bool { loaded != nil && workerState == .idle && !queue.isWorking }

    func unload() async {
        if let unloading { return await unloading.value }
        guard let client, canUnload else { return }
        let task = Task { @MainActor in
            do {
                _ = try await client.request(.unload)
                self.loaded = nil
            } catch {
                self.queue.report(error)
            }
        }
        unloading = task
        await task.value
        unloading = nil
    }

    /// Called when a job starts or finishes: idle unload counts from the last call.
    func noteActivity(_ date: Date = .now) {
        lastActivity = date
        statusNote = nil
    }

    /// Unloads the model if nothing has run for `settings.idleUnloadMinutes` (this is a laptop: a loaded
    /// Qwen model holds about 10 GB). Never while a job is queued or running, and never when set to 0.
    @discardableResult
    func unloadIfIdle(now: Date = .now) async -> Bool {
        let minutes = settings.idleUnloadMinutes
        guard minutes > 0, let current = loaded, !queue.isWorking, workerState == .idle,
            now.timeIntervalSince(lastActivity) >= Double(minutes) * 60
        else { return false }
        await unload()
        guard loaded == nil else { return false }
        let name = model(current.key)?.label ?? current.key
        statusNote = "Unloaded \(name) after \(minutes) minutes idle to free memory."
        return true
    }

    /// M1-family GPUs need float16 compute (RECON §10); newer chips keep mflux's default.
    private var computePrecision: String? {
        guard let chip = ready?.chip, chip.range(of: #"\bM1\b"#, options: .regularExpression) != nil else { return nil }
        return "float16"
    }

    // MARK: Resources

    /// Samples system resources every 2 seconds for the status bar, and checks each worker's idle unload every 30 s.
    func startSampling() {
        guard samplerTask == nil else { return }
        samplerTask = Task { [weak self] in
            var ticks = 0
            while !Task.isCancelled {
                guard let self else { return }
                let pid = await self.client?.pid
                let chatPID = await self.chatClient?.pid
                self.system = self.sampler.sample(workerPID: pid, chatPID: chatPID)
                ticks += 1
                if ticks % 15 == 0 {  // every 30 s
                    await self.unloadIfIdle()
                    await self.unloadChatIfIdle()
                }
                try? await Task.sleep(for: .seconds(2))
            }
        }
    }
}

struct JobCancelled: Error {}
