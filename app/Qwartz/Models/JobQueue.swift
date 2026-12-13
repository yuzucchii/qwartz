import AppKit
import Foundation
import Observation

/// The app owns the job queue (PROTOCOL.md): jobs run one at a time, each after making sure its model
/// is loaded. Generate and Edit both add jobs here, and the Models screen adds downloads of built-in models.
@MainActor
@Observable
final class JobQueue {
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
        case waitingForWorker
        case downloading(bytes: Int64, total: Int64)
        case loadingModel
        case preparing
        case step(StepProgress)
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
    /// This session's images, newest first. History keeps every session's.
    private(set) var results: [Result] = []
    var selectedResultID: Result.ID?
    /// Called for every finished image (History records it).
    @ObservationIgnored var onFinished: ((Result) -> Void)?
    /// The last failure, shown until dismissed or the next success.
    var message: String?

    /// Where PNG copies of images the worker can't open go (tests use a temporary folder).
    @ObservationIgnored var convertedFolder = WorkerImage.defaultFolder
    @ObservationIgnored private var runner: Task<Void, Never>?
    @ObservationIgnored private var cancelRequested = false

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

    func enqueue(_ jobs: [Job]) {
        guard !jobs.isEmpty else { return }
        message = nil
        pending.append(contentsOf: jobs)
        guard runner == nil else { return }
        runner = Task { [weak self] in
            await self?.drain()
            self?.runner = nil
        }
    }

    /// Stops the running job at its next step. A load or download in progress is cancelled too.
    func cancelCurrent() {
        guard running != nil else { return }
        cancelRequested = true
        Task { await app?.client?.cancelActiveWork() }
    }

    func cancelAll() {
        dropPending()
        cancelCurrent()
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
                dropPending()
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
        var finishedImage = false
        defer {
            running = nil
            app?.noteActivity()
            for url in previews { try? FileManager.default.removeItem(at: url) }
            if !finishedImage { Self.discardMask(of: job) }
        }
        guard let app else { return false }
        app.noteActivity()
        do {
            let client = try await app.ensureWorker()
            try checkCancelled()
            if case .download(let model) = job.work {
                try await download(model, with: client, app: app)
                return true
            }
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
                    finishedImage = true
                    finished(job, done)
                default:
                    break
                }
            }
            return true
        } catch is JobCancelled {
            return true
        } catch WorkerError.exited(let exit) {
            let what = job.isDownload ? "The download wasn't finished." : "The image wasn't finished."
            message = "\(exit.summary) \(what) Restart the worker to continue."
            return false
        } catch WorkerError.launchFailed(let why) {
            message = why
            return false
        } catch {
            message = error.localizedDescription
            return true
        }
    }

    /// The image worker's `download`: progress shows as the job's phase. Afterwards the model list is read again,
    /// so the model shows as cached (or, after a cancel, still not).
    private func download(_ model: ModelInfo, with client: WorkerClient, app: AppModel) async throws {
        running?.phase = .downloading(bytes: 0, total: model.defaultCheckpoint?.bytes ?? 0)
        let request = try await client.send(.download(DownloadParams(model: model.key)))
        running?.workerRequest = request.id
        if cancelRequested { await client.cancelActiveWork() }
        for try await event in request.events {
            if case .downloadProgress(let bytes, let total) = event {
                running?.phase = .downloading(bytes: bytes, total: total)
            }
        }
        await app.downloadEnded()
    }

    /// Queued jobs that won't run: their painted masks go too.
    private func dropPending() {
        for job in pending { Self.discardMask(of: job) }
        pending.removeAll()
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

    private func finished(_ job: Job, _ done: JobDone) {
        let url = URL(filePath: done.path)
        let result = Result(
            job: job,
            url: url,
            metadataURL: done.metadataPath.map { URL(filePath: $0) },
            width: done.width,
            height: done.height,
            seconds: done.seconds,
            peakMemoryGB: done.peakMemoryGb,
            image: NSImage(contentsOf: url)
        )
        results.insert(result, at: 0)
        selectedResultID = result.id
        message = nil
        onFinished?(result)
    }
}
