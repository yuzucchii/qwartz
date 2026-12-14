import AppKit
import Foundation
import Observation

/// The app owns the job queue (PROTOCOL.md): jobs run one at a time, each after making sure its model
/// is loaded. Generate and Edit both add jobs here, the Models screen adds downloads of built-in models, and a
/// chat's image tool adds jobs it owns. An image job holds the GPU lease (`ComputeArbiter`) while it runs.
@MainActor
@Observable
final class JobQueue {
    /// Who asked for a job: the user (Generate, Edit, Models) or a chat's image tool. A chat's images go to History
    /// but not to Generate's results, and the chat can cancel its own jobs.
    enum Owner: Hashable, Sendable {
        case user
        /// The chat, by its id.
        case chat(UUID)
    }

    /// How a job ended, for the completion given to `enqueue`, which gets exactly one per job.
    enum Outcome: Equatable, Sendable {
        /// An image job made its image: the result's id and file. A download reports its own job id and the folder
        /// it filled, since it makes no result.
        case finished(Result.ID, URL)
        /// The job failed; the message is written for the user.
        case failed(String)
        /// Cancelled, while it ran or while it waited.
        case cancelled
        /// It never ran: the image worker stopped or exited first.
        case dropped
    }

    struct Job: Identifiable, Sendable, Equatable {
        enum Work: Sendable, Equatable {
            case generate(GenerateParams)
            case edit(EditParams)
            /// The image worker's `download` of a built-in model into the Hugging Face cache: no load, no image.
            case download(model: ModelInfo)
        }

        let id = UUID()
        var model: ModelInfo
        var lowRam: Bool
        var work: Work
        var owner: Owner = .user

        var generateParams: GenerateParams? {
            if case .generate(let params) = work { return params }
            return nil
        }

        var editParams: EditParams? {
            if case .edit(let params) = work { return params }
            return nil
        }

        var isEdit: Bool { editParams != nil }

        var isDownload: Bool {
            if case .download = work { return true }
            return false
        }

        /// The prompt; empty for a download.
        var prompt: String {
            switch work {
            case .generate(let p): p.prompt
            case .edit(let p): p.prompt
            case .download: ""
            }
        }

        var seed: Int {
            switch work {
            case .generate(let p): p.seed
            case .edit(let p): p.seed
            case .download: 0
            }
        }

        /// Where the image goes; empty for a download.
        var outputPath: String {
            switch work {
            case .generate(let p): p.outputPath
            case .edit(let p): p.outputPath
            case .download: ""
            }
        }
    }

    enum Phase: Equatable {
        /// A chat reply holds the GPU (`ComputeArbiter`), or one still ends after Stop; the job starts when it ends.
        case waitingForChat
        /// The chat worker unloads its model before the job's model loads (spec E).
        case freeingChatMemory
        case waitingForWorker
        case downloading(bytes: Int64, total: Int64)
        case loadingModel
        case preparing
        case step(StepProgress)

        /// What the job is doing, for the Generate screen's progress panel and the chat's image cards. `model` is the
        /// job's model label.
        func text(model: String) -> String {
            switch self {
            case .waitingForChat: "Waiting for the chat reply to finish…"
            case .freeingChatMemory: "Freeing the chat model's memory…"
            case .waitingForWorker: "Starting the image worker…"
            case .downloading(let bytes, let total):
                "Downloading \(bytes.formatted(.byteCount(style: .file))) of \(total.formatted(.byteCount(style: .file)))"
            case .loadingModel: "Loading \(model)…"
            case .preparing: "Preparing (reading weights and the prompt)…"
            case .step(let progress): "Step \(progress.step) of \(progress.of)"
            }
        }

        /// How far the download or the steps have come, from 0 to 1, when that is known.
        var fraction: Double? {
            switch self {
            case .downloading(let bytes, let total) where total > 0: Double(bytes) / Double(total)
            case .step(let progress) where progress.of > 0: Double(progress.step) / Double(progress.of)
            default: nil
            }
        }
    }

    struct Running: Equatable {
        var job: Job
        var phase: Phase = .waitingForWorker
        var workerRequest: String?
        var previewURL: URL?
        var startedAt = Date.now
    }

    struct Result: Identifiable {
        let id = UUID()
        var job: Job
        var url: URL
        var metadataURL: URL?
        var width: Int?
        var height: Int?
        var seconds: Double
        var peakMemoryGB: Double?
        var image: NSImage?
        var finishedAt = Date.now
    }

    @ObservationIgnored weak var app: AppModel?

    private(set) var pending: [Job] = []
    private(set) var running: Running?
    /// This session's images from the user's jobs, newest first. History keeps every session's, a chat's included.
    private(set) var results: [Result] = []
    var selectedResultID: Result.ID?
    /// Called for every finished image, a chat's included (History records it).
    @ObservationIgnored var onFinished: ((Result) -> Void)?
    /// The last failure, shown until dismissed or the next success. A chat's own job failing goes to its chat
    /// instead; a worker that is gone is reported here whoever owned the job.
    var message: String?

    /// Where PNG copies of images the worker can't open go (tests use a temporary folder).
    @ObservationIgnored var convertedFolder = WorkerImage.defaultFolder
    @ObservationIgnored private var runner: Task<Void, Never>?
    @ObservationIgnored private var cancelRequested = false
    /// The running job's wait for the GPU, so Cancel can end it.
    @ObservationIgnored private var leaseWait: Task<ComputeArbiter.Lease, any Error>?
    /// Each job's completion from `enqueue`, until it is called.
    @ObservationIgnored private var completions: [Job.ID: (Job.ID, Outcome) -> Void] = [:]

    var isWorking: Bool { running != nil || !pending.isEmpty }

    /// Output paths of queued and running jobs: their files don't exist yet, so new jobs must not reuse them.
    var outputPaths: Set<String> {
        Set((pending.map(\.outputPath) + [running?.job.outputPath].compactMap { $0 }).filter { !$0.isEmpty })
    }

    /// Whether a download of `key` is queued or running.
    func isDownloading(_ key: String) -> Bool {
        ([running?.job].compactMap { $0 } + pending).contains { job in
            if case .download(let model) = job.work { return model.key == key }
            return false
        }
    }

    var selectedResult: Result? {
        results.first { $0.id == selectedResultID } ?? results.first
    }

    /// Adds jobs at the end of the queue. `completion` is called exactly once for each of them, with how it ended.
    func enqueue(_ jobs: [Job], completion: ((Job.ID, Outcome) -> Void)? = nil) {
        guard !jobs.isEmpty else { return }
        if jobs.contains(where: { $0.owner == .user }) { message = nil }
        if let completion {
            for job in jobs { completions[job.id] = completion }
        }
        pending.append(contentsOf: jobs)
        guard runner == nil else { return }
        runner = Task { [weak self] in
            await self?.drain()
            self?.runner = nil
        }
    }

    /// Stops the running job at its next step. A load or download in progress is cancelled too, and so is a wait
    /// for the GPU.
    func cancelCurrent() {
        guard running != nil else { return }
        cancelRequested = true
        leaseWait?.cancel()
        Task { await app?.client?.cancelActiveWork() }
    }

    /// Cancel All: the queued jobs end `cancelled`, and the running one stops.
    func cancelAll() {
        dropPending(.cancelled)
        cancelCurrent()
    }

    /// The image worker is stopping: the queued jobs end `dropped`, and the running one stops.
    func dropAll() {
        dropPending(.dropped)
        cancelCurrent()
    }

    /// Cancels `owner`'s jobs, queued and running, and no one else's (a chat's Stop).
    func cancel(owner: Owner) {
        let theirs = pending.filter { $0.owner == owner }
        pending.removeAll { $0.owner == owner }
        for job in theirs {
            Self.discardMask(of: job)
            complete(job, .cancelled)
        }
        if running?.job.owner == owner { cancelCurrent() }
    }

    func report(_ error: any Error) {
        message = error.localizedDescription
    }

    // MARK: Running

    private func drain() async {
        while !pending.isEmpty {
            let job = pending.removeFirst()
            let keepGoing = await run(job)
            if !keepGoing {
                let dropped = pending.count
                dropPending(.dropped)
                if dropped > 0, let message {
                    self.message = message + " \(dropped) queued \(dropped == 1 ? "job was" : "jobs were") dropped."
                }
            }
        }
    }

    /// Runs one job. Returns false when the rest of the queue should stop (the worker is gone).
    private func run(_ job: Job) async -> Bool {
        cancelRequested = false
        running = Running(job: job)
        var previews: Set<URL> = []
        var outcome = Outcome.failed("The worker ended the job without an image. The worker log has the details.")
        var lease: ComputeArbiter.Lease?
        defer {
            lease?.release()
            running = nil
            app?.noteActivity()
            for url in previews { try? FileManager.default.removeItem(at: url) }
            if case .finished = outcome {} else { Self.discardMask(of: job) }
            complete(job, outcome)
        }
        guard let app else {
            outcome = .dropped
            return false
        }
        app.noteActivity()
        do {
            // Downloads don't use the GPU; image jobs wait for a chat reply that holds it.
            if !job.isDownload { lease = try await acquireLease(for: job, from: app.arbiter) }
            let client = try await app.ensureWorker()
            try checkCancelled()
            if case .download(let model) = job.work {
                outcome = try await download(job, model, with: client, app: app)
                return true
            }
            // The chat model leaves first when the memory rule says so (spec E); this waits for its `unloaded`.
            await app.prepareForImage(job) { [weak self] phase in self?.running?.phase = phase }
            try checkCancelled()
            running?.phase = .loadingModel
            // An idle unload may be running: wait for it, and honour a Cancel pressed meanwhile before loading.
            await app.finishUnloading()
            try checkCancelled()
            try await app.ensureLoaded(job.model, lowRam: job.lowRam) { [weak self] event in
                if case .downloadProgress(let bytes, let total) = event {
                    self?.running?.phase = .downloading(bytes: bytes, total: total)
                }
            }
            try checkCancelled()
            running?.phase = .preparing
            try FileManager.default.createDirectory(
                at: URL(filePath: job.outputPath).deletingLastPathComponent(), withIntermediateDirectories: true)
            // HEIC and other formats the worker's Pillow can't open become PNG copies (off the main actor).
            let command = try await Task.detached(priority: .userInitiated) { [job, convertedFolder] in
                try job.workerCommand(convertingInto: convertedFolder)
            }.value
            let request = try await client.send(command)
            running?.workerRequest = request.id
            if cancelRequested { await client.cancelActiveWork() }
            for try await event in request.events {
                switch event {
                case .progress(let progress):
                    running?.phase = .step(progress)
                    if let path = progress.previewPath {
                        let url = URL(filePath: path)
                        previews.insert(url)
                        running?.previewURL = url
                    }
                case .done(let done):
                    outcome = .finished(finished(job, done), URL(filePath: done.path))
                case .cancelled:
                    outcome = .cancelled
                default:
                    break
                }
            }
            return true
        } catch is JobCancelled {
            outcome = .cancelled
            return true
        } catch is CancellationError {
            outcome = .cancelled
            return true
        } catch WorkerError.exited(let exit) {
            let what = job.isDownload ? "The download wasn't finished." : "The image wasn't finished."
            let text = "\(exit.summary) \(what) Restart the worker to continue."
            message = text
            outcome = .failed(text)
            return false
        } catch WorkerError.launchFailed(let why) {
            message = why
            outcome = .failed(why)
            return false
        } catch {
            let text = error.localizedDescription
            if job.owner == .user { message = text }
            outcome = .failed(text)
            return true
        }
    }

    /// Waits for the GPU: a chat reply that holds it ends first (spec E). Cancel ends the wait.
    private func acquireLease(for job: Job, from arbiter: ComputeArbiter) async throws -> ComputeArbiter.Lease {
        if arbiter.holder?.isChat == true { running?.phase = .waitingForChat }
        let wait = Task { try await arbiter.acquire(.image(job.id)) }
        leaseWait = wait
        defer { leaseWait = nil }
        if cancelRequested { wait.cancel() }
        let lease = try await wait.value
        running?.phase = .waitingForWorker
        return lease
    }

    /// The image worker's `download`: progress shows as the job's phase. Afterwards the model list is read again,
    /// so the model shows as cached (or, after a cancel, still not).
    private func download(_ job: Job, _ model: ModelInfo, with client: WorkerClient, app: AppModel) async throws -> Outcome {
        running?.phase = .downloading(bytes: 0, total: model.defaultCheckpoint?.bytes ?? 0)
        // Downloads don't take the lease, so a chat holding it may be unloading the image model (`prepareForChat`):
        // the worker takes one work command at a time.
        await app.finishUnloading()
        try checkCancelled()
        let request = try await client.send(.download(DownloadParams(model: model.key)))
        running?.workerRequest = request.id
        if cancelRequested { await client.cancelActiveWork() }
        var outcome = Outcome.failed("The worker ended the download without finishing it. The worker log has the details.")
        for try await event in request.events {
            switch event {
            case .downloadProgress(let bytes, let total): running?.phase = .downloading(bytes: bytes, total: total)
            case .downloaded(let info): outcome = .finished(job.id, URL(filePath: info.path, directoryHint: .isDirectory))
            case .cancelled: outcome = .cancelled
            default: break
            }
        }
        await app.downloadEnded()
        return outcome
    }

    /// Queued jobs that won't run: their painted masks go too, and each completion gets `outcome`.
    private func dropPending(_ outcome: Outcome) {
        let dropped = pending
        pending.removeAll()
        for job in dropped {
            Self.discardMask(of: job)
            complete(job, outcome)
        }
    }

    /// Calls a job's completion, once.
    private func complete(_ job: Job, _ outcome: Outcome) {
        completions.removeValue(forKey: job.id)?(job.id, outcome)
    }

    /// A painted `<stem>.mask.png` is written when the job is made; it only stays if the image is made. If an
    /// image of that name already exists (same second, same seed), the mask is that image's and stays.
    private static func discardMask(of job: Job) {
        if case .edit(let params) = job.work, let path = params.maskPath,
            !FileManager.default.fileExists(atPath: job.outputPath)
        {
            try? FileManager.default.removeItem(atPath: path)
        }
    }

    private func checkCancelled() throws {
        if cancelRequested { throw JobCancelled() }
    }

    /// Records a finished image and returns its result's id. Only the user's images join Generate's results; a
    /// chat's go to History and to its chat.
    private func finished(_ job: Job, _ done: JobDone) -> Result.ID {
        let url = URL(filePath: done.path)
        let mine = job.owner == .user
        let result = Result(
            job: job,
            url: url,
            metadataURL: done.metadataPath.map { URL(filePath: $0) },
            width: done.width,
            height: done.height,
            seconds: done.seconds,
            peakMemoryGB: done.peakMemoryGb,
            image: mine ? NSImage(contentsOf: url) : nil
        )
        if mine {
            results.insert(result, at: 0)
            selectedResultID = result.id
            message = nil
        }
        onFinished?(result)
        return result.id
    }
}
