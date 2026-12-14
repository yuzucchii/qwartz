import Darwin
import Foundation
import Synchronization

/// How to launch a worker.
struct WorkerConfiguration: Sendable, Equatable {
    /// Which worker: mflux image models, or mlx-lm language models (PROTOCOL.md, Transport; Chat worker).
    enum Role: String, Sendable, CaseIterable {
        case image, chat
    }

    /// `mflux` and `fake` run the image role, `mlxlm` and `fake` the chat role. Any other pair makes the worker
    /// exit with status 2 before `ready`.
    enum Engine: String, Sendable, CaseIterable, Identifiable {
        case mflux, mlxlm, fake
        var id: String { rawValue }

        func runs(_ role: Role) -> Bool {
            switch self {
            case .fake: true
            case .mflux: role == .image
            case .mlxlm: role == .chat
            }
        }
    }

    var workerDirectory: URL
    var role: Role = .image
    var engine: Engine = .mflux
    var extraArguments: [String] = []
    var logFile: URL?
    /// The custom models folder, passed as `--models-dir` (PROTOCOL.md, ready).
    var modelsDirectory: URL?
    /// Python imports mlx and mflux before it answers `hello`; a cold start takes a few seconds.
    var readyTimeout: Duration = .seconds(90)
    /// The Hugging Face token from Settings, given to the worker as `HF_TOKEN` and nowhere else. Nil leaves
    /// huggingface_hub to its own token file (`hf auth login`).
    var token: String?

    /// The venv's interpreter, launched directly: GUI apps don't get the shell's PATH, so never `uv`.
    var python: URL { workerDirectory.appending(path: ".venv/bin/python") }

    /// Why this configuration can't launch a worker, or nil if it can.
    var problem: String? {
        guard engine.runs(role) else { return "The \(engine.rawValue) engine can't run the \(role.rawValue) worker." }
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: workerDirectory.path, isDirectory: &isDirectory), isDirectory.boolValue else {
            return "There is no worker folder at \(workerDirectory.path)."
        }
        guard FileManager.default.isExecutableFile(atPath: python.path) else {
            return "The worker folder has no Python environment. Run `uv sync` in \(workerDirectory.path)."
        }
        return nil
    }
}

enum WorkerState: Sendable, Equatable {
    case stopped
    case starting
    case idle
    /// A `download` or `load` is running.
    case loading
    /// A `generate`, `edit`, `chat` or `unload` is running.
    case busy
    case crashed(WorkerExit)

    var isRunning: Bool {
        switch self {
        case .starting, .idle, .loading, .busy: true
        case .stopped, .crashed: false
        }
    }
}

/// How a worker process ended.
struct WorkerExit: Sendable, Equatable {
    var status: Int32
    var signaled: Bool
    var logTail: [String]

    var summary: String {
        guard signaled else { return "The worker exited with status \(status)." }
        switch status {
        case SIGKILL: return "The worker was killed (SIGKILL). macOS does this when it runs out of memory."
        case SIGSEGV: return "The worker crashed (segmentation fault)."
        case SIGBUS: return "The worker crashed (bus error)."
        case SIGABRT: return "The worker aborted (SIGABRT)."
        case SIGTERM: return "The worker was terminated (SIGTERM)."
        default: return "The worker stopped on signal \(status)."
        }
    }
}

enum WorkerError: Error, Equatable, LocalizedError {
    case notRunning
    case busy
    case launchFailed(String)
    case startTimedOut
    case exited(WorkerExit)
    /// The worker answered with an `error` event.
    case failed(WorkerFailure)
    /// A reply that decodes but doesn't fit the request: the wrong event, or one this app doesn't know.
    case unexpectedReply(String)
    /// A command went unanswered for its time limit (`request(_:timeout:)`).
    case noReply(command: String, within: Duration)
    /// A line about the request that the app can't decode. The line itself is in the worker log.
    case unreadableReply

    var errorDescription: String? {
        switch self {
        case .notRunning: "The worker isn't running."
        case .busy: "The worker is busy with another job."
        case .launchFailed(let why): why
        case .startTimedOut: "The worker didn't answer within the startup time limit."
        case .exited(let exit): exit.summary
        case .failed(let failure): failure.message
        case .unexpectedReply(let what):
            "The worker sent a reply Qwartz didn't expect (\(what)). Restart the worker; the worker log has the details."
        case .noReply(let command, let limit):
            "The worker didn't answer \(command) within \(limit.brief). Restart the worker."
        case .unreadableReply:
            "The worker sent a reply Qwartz can't read. Restart the worker; the worker log has the line."
        }
    }
}

extension Duration {
    /// "30 s", "300 ms", "1.5 s".
    fileprivate var brief: String {
        let milliseconds = Int((Double(components.seconds) * 1000 + Double(components.attoseconds) / 1e15).rounded())
        if milliseconds < 1000 { return "\(milliseconds) ms" }
        if milliseconds % 1000 == 0 { return "\(milliseconds / 1000) s" }
        return "\(Double(milliseconds) / 1000) s"
    }
}

/// A request in flight. `events` yields its events in order and ends after the terminal one. It throws
/// `WorkerError.failed` for an `error` event, `WorkerError.exited` if the worker dies first, and
/// `WorkerError.unreadableReply` after a line about it that can't be read (for running work, once the worker
/// has ended it).
struct WorkerJob: Sendable {
    let id: String
    let events: AsyncThrowingStream<WorkerEvent, any Error>

    /// Waits for the terminal event.
    func result() async throws -> WorkerEvent {
        var last: WorkerEvent?
        for try await event in events { last = event }
        guard let last else { throw WorkerError.unexpectedReply("no reply to request \(id)") }
        return last
    }
}

enum WorkerNotification: Sendable {
    case state(WorkerState)
    /// An event with no request id: `stats` after work, or an `error` about an unreadable line.
    case event(WorkerEvent)
    /// One line of the worker's stderr.
    case log(String)
}

/// Owns one worker process at a time: launches it, speaks the protocol (docs/PROTOCOL.md) and notices
/// when it exits. One instance can start, stop and start again.
actor WorkerClient {
    nonisolated let configuration: WorkerConfiguration
    nonisolated let log: WorkerLog
    /// State changes, unsolicited events and log lines, for a single consumer (the app model).
    nonisolated let notifications: AsyncStream<WorkerNotification>
    private nonisolated let notifier: AsyncStream<WorkerNotification>.Continuation

    private(set) var state: WorkerState = .stopped
    private(set) var ready: ReadyInfo?
    private var process: Process?
    private var input: FileHandle?
    /// Bumped on every launch, so late callbacks from an earlier process are ignored.
    private var generation = 0
    private var lastRequestNumber = 0
    private var pending: [String: AsyncThrowingStream<WorkerEvent, any Error>.Continuation] = [:]
    private var activeWork: String?
    /// Running work that sent a line the app can't read: the client has cancelled it, drops its events, and
    /// ends its stream with `unreadableReply` when the worker ends the job.
    private var failing: Set<String> = []
    private var stopRequested = false
    private var exitStatus: (status: Int32, signaled: Bool)?
    private var outputClosed = false

    init(configuration: WorkerConfiguration) {
        self.configuration = configuration
        log = WorkerLog(fileURL: configuration.logFile)
        (notifications, notifier) = AsyncStream.makeStream(bufferingPolicy: .bufferingNewest(5000))
    }

    deinit {
        notifier.finish()
    }

    var pid: Int32? { process?.processIdentifier }

    // MARK: Lifecycle

    /// Launches the worker and waits for `ready`. Returns at once if it's already running.
    @discardableResult
    func start() async throws -> ReadyInfo {
        if let ready, process != nil { return ready }
        guard process == nil else { throw WorkerError.busy }  // another start() is waiting for ready
        if let problem = configuration.problem { throw WorkerError.launchFailed(problem) }
        signal(SIGPIPE, SIG_IGN)  // a write to a dead worker must fail, not kill the app

        let process = Process()
        process.executableURL = configuration.python
        process.arguments =
            ["-m", "qwartz", "--role", configuration.role.rawValue, "--engine", configuration.engine.rawValue]
            + configuration.extraArguments
            + (configuration.modelsDirectory.map { ["--models-dir", $0.path(percentEncoded: false)] } ?? [])
        process.currentDirectoryURL = configuration.workerDirectory
        process.environment = Self.workerEnvironment(from: ProcessInfo.processInfo.environment, token: configuration.token)
        let stdin = Pipe(), stdout = Pipe(), stderr = Pipe()
        process.standardInput = stdin
        process.standardOutput = stdout
        process.standardError = stderr

        generation += 1
        let launch = generation
        process.terminationHandler = { [weak self] finished in
            let status = finished.terminationStatus
            let signaled = finished.terminationReason == .uncaughtSignal
            Task { await self?.processExited(status: status, signaled: signaled, generation: launch) }
        }
        do {
            try process.run()
        } catch {
            throw WorkerError.launchFailed("Couldn't launch \(configuration.python.path): \(error.localizedDescription)")
        }
        self.process = process
        input = stdin.fileHandleForWriting
        ready = nil
        activeWork = nil
        failing = []
        stopRequested = false
        exitStatus = nil
        outputClosed = false
        setState(.starting)
        log.append(
            "--- worker launched: pid \(process.processIdentifier), role \(configuration.role.rawValue), engine \(configuration.engine.rawValue) ---")
        readEvents(from: stdout.fileHandleForReading, generation: launch)
        readLog(from: stderr.fileHandleForReading)

        let hello = try send(.hello)
        let info: ReadyInfo
        do {
            let reply = try await Self.result(of: hello, within: configuration.readyTimeout)
            guard case .ready(let readyInfo) = reply else { throw WorkerError.unexpectedReply("\(reply)") }
            // A worker of the other role would refuse every command this client sends it.
            if let role = readyInfo.role, role != configuration.role.rawValue {
                throw WorkerError.unexpectedReply("ready from the \(role) worker, not the \(configuration.role.rawValue) worker")
            }
            info = readyInfo
        } catch is TimedOut {
            abandon(hello.id, with: WorkerError.startTimedOut)
            log.append("[qwartz] no ready after \(configuration.readyTimeout); stopping the worker")
            await stop(grace: .seconds(2))
            throw WorkerError.startTimedOut
        } catch WorkerError.exited(let exit) {
            throw WorkerError.exited(exit)  // already gone, and reported as crashed
        } catch {
            // The caller gave up: leave it as before (`stop` can't wait for the exit in a cancelled task).
            guard !Task.isCancelled else { throw error }
            // An unreadable or wrong answer: a worker that can't say `ready` can't be used.
            log.append("[qwartz] no usable ready (\(error.localizedDescription)); stopping the worker")
            await stop(grace: .seconds(2))
            throw error
        }
        ready = info
        setState(.idle)
        return info
    }

    /// Asks the worker to shut down (it cancels running work first), then escalates to SIGTERM and SIGKILL.
    func stop(grace: Duration = .seconds(20)) async {
        guard let process else {
            if state != .stopped { setState(.stopped) }
            return
        }
        stopRequested = true
        _ = try? send(.shutdown)
        if await waitForExit(within: grace) { return }
        log.append("[qwartz] the worker didn't stop in time; sending SIGTERM")
        process.terminate()
        if await waitForExit(within: .seconds(3)) { return }
        log.append("[qwartz] sending SIGKILL")
        kill(process.processIdentifier, SIGKILL)
        _ = await waitForExit(within: .seconds(3))
    }

    /// Kills the worker at once (SIGKILL) and waits for it to exit: for a worker that didn't answer in time (the chat
    /// worker holding memory an image job needs, spec E). The app chose this exit, so the worker ends `stopped`, not
    /// `crashed`; requests still waiting end with `exited`.
    func forceStop() async {
        guard let process else { return }
        stopRequested = true
        log.append("[qwartz] sending SIGKILL")
        kill(process.processIdentifier, SIGKILL)
        _ = await waitForExit(within: .seconds(5))
    }

    /// Debugging aid: deliver a signal to the worker, e.g. SIGKILL to rehearse a crash.
    func sendSignal(_ signal: Int32) {
        if let pid { kill(pid, signal) }
    }

    /// The app's environment minus what must not reach Python: Python overrides, the dyld and XCTest
    /// variables Xcode sets for the app (run and test), which would otherwise apply to the worker too, and
    /// any inherited Hugging Face token. `token` (from Settings) comes back as `HF_TOKEN`, the only token
    /// a child sees; without it huggingface_hub uses its own token file (spec H).
    static func workerEnvironment(from environment: [String: String], token: String? = nil) -> [String: String] {
        let droppedPrefixes = ["DYLD_", "__XPC_", "XCTest", "XCInject", "PYTHON"]
        let droppedKeys: Set = ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGING_FACE_API"]
        var result = environment.filter { key, _ in
            !droppedKeys.contains(key) && !droppedPrefixes.contains { key.hasPrefix($0) }
        }
        result["PYTHONUNBUFFERED"] = "1"
        if let token, !token.isEmpty { result["HF_TOKEN"] = token }
        return result
    }

    // MARK: Requests

    /// Sends a command. Work commands (PROTOCOL.md) run one at a time: a second one throws `busy`.
    func send(_ command: WorkerCommand) throws -> WorkerJob {
        guard let input, process != nil, exitStatus == nil else { throw WorkerError.notRunning }
        if command.isWork, activeWork != nil { throw WorkerError.busy }
        lastRequestNumber += 1
        let id = String(lastRequestNumber)
        let line = try command.encodedLine(id: id)
        let (events, continuation) = AsyncThrowingStream<WorkerEvent, any Error>.makeStream()
        if command.expectsReply {
            pending[id] = continuation
        } else {
            continuation.finish()
        }
        do {
            try input.write(contentsOf: line)
        } catch {
            pending[id] = nil
            continuation.finish(throwing: WorkerError.notRunning)
            throw WorkerError.notRunning
        }
        if command.isWork {
            activeWork = id
            switch command {
            case .download, .load, .loadChat: setState(.loading)
            default: setState(.busy)
            }
        }
        return WorkerJob(id: id, events: events)
    }

    /// How long a non-work command (`models`, `stats`, …) may go unanswered. The worker answers them at once,
    /// even while work runs (PROTOCOL.md, Concurrency), so silence means it is stuck.
    static let requestTimeout: Duration = .seconds(30)

    /// Sends a command and waits for its terminal event: `requestTimeout` for a non-work command, without
    /// limit for work (a download or a generation takes as long as it takes).
    func request(_ command: WorkerCommand) async throws -> WorkerEvent {
        try await request(command, timeout: command.isWork ? nil : Self.requestTimeout)
    }

    /// Sends a command and waits at most `timeout` (nil: no limit) for its terminal event. On timeout it
    /// throws `noReply` and stops waiting. A work command that timed out stays the active work until the
    /// worker ends it or exits, because the worker is still running it.
    func request(_ command: WorkerCommand, timeout: Duration?) async throws -> WorkerEvent {
        let job = try send(command)
        guard let timeout else { return try await job.result() }
        do {
            return try await Self.result(of: job, within: timeout)
        } catch is TimedOut {
            log.append("[qwartz] no reply to \(command.name) \(job.id) within \(timeout.brief)")
            let error = WorkerError.noReply(command: command.name, within: timeout)
            abandon(job.id, with: error)
            throw error
        }
    }

    /// Cancels the running work command, if any. Its stream then ends with `cancelled`.
    func cancelActiveWork() {
        guard let activeWork else { return }
        _ = try? send(.cancel(target: activeWork))
    }

    // MARK: Process I/O

    private nonisolated func readEvents(from handle: FileHandle, generation launch: Int) {
        let chunks = pipeChunks(of: handle, name: "qwartz.worker.stdout")
        Task.detached { [weak self] in
            var lines = LineBuffer()
            for await chunk in chunks {
                for byte in chunk {
                    if let line = lines.append(byte) { await self?.received(line, generation: launch) }
                }
            }
            if let line = lines.finish() { await self?.received(line, generation: launch) }
            await self?.outputEnded(generation: launch)
        }
    }

    private nonisolated func readLog(from handle: FileHandle) {
        let chunks = pipeChunks(of: handle, name: "qwartz.worker.stderr")
        let log = log
        let notifier = notifier
        Task.detached {
            var lines = LineBuffer()
            func emit(_ data: Data) {
                let text = String(decoding: data, as: UTF8.self)
                guard !text.allSatisfy(\.isWhitespace) else { return }
                log.append(text)
                notifier.yield(.log(text))
            }
            for await chunk in chunks {
                for byte in chunk {
                    // Progress bars redraw with \r; give each redraw its own log line.
                    if let line = lines.append(byte == 0x0D ? 0x0A : byte) { emit(line) }
                }
            }
            if let line = lines.finish() { emit(line) }
        }
    }

    private func received(_ line: Data, generation launch: Int) {
        guard launch == generation, !line.isEmpty else { return }
        let decoded: EventLine
        do {
            decoded = try EventLine.decode(line)
        } catch {
            unreadable(line, error: error)
            return
        }
        guard let id = decoded.id, let continuation = pending[id] else {
            // The end of a work command whose caller stopped waiting (a timeout): the worker is free again.
            if let id = decoded.id, id == activeWork, decoded.event.isTerminal { complete(id) }
            notifier.yield(.event(decoded.event))
            return
        }
        if failing.contains(id) {
            // Work cancelled after a line the app couldn't read: its stream ends when the job does.
            if decoded.event.isTerminal {
                complete(id)
                continuation.finish(throwing: WorkerError.unreadableReply)
            }
            return
        }
        if case .error(let failure) = decoded.event {
            complete(id)
            continuation.finish(throwing: WorkerError.failed(failure))
            return
        }
        if case .unknown(let name) = decoded.event, id != activeWork {
            // A request that isn't work gets exactly one reply, so this is it (work can get events this app
            // doesn't know before its terminal one, and ignores them).
            log.append("[qwartz] unknown reply to request \(id): \(String(decoding: line.prefix(300), as: UTF8.self))")
            complete(id)
            continuation.finish(throwing: WorkerError.unexpectedReply("an unknown \"\(name)\" event"))
            return
        }
        continuation.yield(decoded.event)
        if decoded.event.isTerminal {
            complete(id)
            continuation.finish()
        }
    }

    /// A line that doesn't decode. A request it names fails with `unreadableReply` instead of waiting for a
    /// line it can't read, which would hang it, and hung work would keep every later work command `busy`.
    /// Running work whose line wasn't terminal is still going: the client cancels it and ends its stream when
    /// the worker ends the job, so the caller's next work command finds the worker free.
    private func unreadable(_ line: Data, error: any Error) {
        log.append("[qwartz] unreadable worker line: \(String(decoding: line.prefix(300), as: UTF8.self)) (\(error))")
        guard let salvage = EventLine.Salvage.of(line), let id = salvage.id else { return }
        let isActiveWork = id == activeWork
        guard let continuation = pending[id] else {
            // The end of a work command whose caller stopped waiting (a timeout): the worker is free again.
            if isActiveWork, salvage.isTerminal { complete(id) }
            return
        }
        // Cancelling work that has already ended does nothing (PROTOCOL.md, cancel), so a line taken as
        // terminal only because its event can't be named still stops the job.
        if isActiveWork, !failing.contains(id) { _ = try? send(.cancel(target: id)) }
        if isActiveWork, !salvage.isTerminal {
            failing.insert(id)
            return
        }
        complete(id)
        continuation.finish(throwing: WorkerError.unreadableReply)
    }

    /// Stops waiting for a request: its stream ends with `error`. A work command stays active (see
    /// `request(_:timeout:)`).
    private func abandon(_ id: String, with error: WorkerError) {
        pending.removeValue(forKey: id)?.finish(throwing: error)
    }

    /// Bookkeeping for a finished request. Runs before its stream ends, so a caller that sends the next
    /// job as soon as the stream ends finds the client idle (the worker guarantees the same).
    private func complete(_ id: String) {
        pending[id] = nil
        failing.remove(id)
        if id == activeWork {
            activeWork = nil
            if state == .loading || state == .busy { setState(.idle) }
        }
    }

    private func processExited(status: Int32, signaled: Bool, generation launch: Int) {
        guard launch == generation, exitStatus == nil else { return }
        exitStatus = (status, signaled)
        if outputClosed {
            finishExit()
        } else {
            // stdout closes with the process; don't wait forever if something else still holds it open.
            Task { [weak self] in
                try? await Task.sleep(for: .seconds(2))
                await self?.finishExitIfNeeded(generation: launch)
            }
        }
    }

    private func outputEnded(generation launch: Int) {
        guard launch == generation else { return }
        outputClosed = true
        if exitStatus != nil { finishExit() }
    }

    private func finishExitIfNeeded(generation launch: Int) {
        if launch == generation { finishExit() }
    }

    private func finishExit() {
        guard let (status, signaled) = exitStatus, process != nil else { return }
        let exit = WorkerExit(status: status, signaled: signaled, logTail: log.tail(40))
        let expected = stopRequested
        process = nil
        input = nil
        ready = nil
        activeWork = nil
        failing = []
        let waiting = pending
        pending = [:]
        log.append(expected ? "--- worker stopped ---" : "--- \(exit.summary) ---")
        setState(expected ? .stopped : .crashed(exit))
        for continuation in waiting.values {
            continuation.finish(throwing: WorkerError.exited(exit))
        }
    }

    private func waitForExit(within limit: Duration) async -> Bool {
        let deadline = ContinuousClock.now + limit
        while process != nil, ContinuousClock.now < deadline {
            try? await Task.sleep(for: .milliseconds(20))
        }
        return process == nil
    }

    private func setState(_ new: WorkerState) {
        guard new != state else { return }
        state = new
        notifier.yield(.state(new))
    }

    /// Thrown by `result(of:within:)`; callers turn it into the `WorkerError` that fits.
    private struct TimedOut: Error {}

    private static func result(of job: WorkerJob, within limit: Duration) async throws -> WorkerEvent {
        try await withThrowingTaskGroup(of: WorkerEvent.self) { group in
            group.addTask { try await job.result() }
            group.addTask {
                try await Task.sleep(for: limit)
                throw TimedOut()
            }
            defer { group.cancelAll() }
            guard let first = try await group.next() else { throw TimedOut() }
            return first
        }
    }
}

/// The bytes of a pipe, read with blocking `read(2)` on a thread of its own until EOF; the handle is closed then.
/// (Not `FileHandle.bytes`: its reads share one executor, so a quiet stderr can starve stdout.) Used for the
/// workers' and the hub helper's output.
func pipeChunks(of handle: FileHandle, name: String) -> AsyncStream<Data> {
    let (stream, continuation) = AsyncStream<Data>.makeStream()
    let thread = Thread {
        let descriptor = handle.fileDescriptor
        var buffer = [UInt8](repeating: 0, count: 64 * 1024)
        while true {
            let count = buffer.withUnsafeMutableBytes { read(descriptor, $0.baseAddress, $0.count) }
            if count > 0 {
                continuation.yield(Data(buffer[0..<count]))
            } else if count < 0, errno == EINTR {
                continue
            } else {
                break
            }
        }
        try? handle.close()
        continuation.finish()
    }
    thread.name = name
    thread.start()
    return stream
}

/// The worker's stderr: a rolling file (`worker.log`, then `worker.1.log`) plus the latest lines in memory.
final class WorkerLog: Sendable {
    static let tailLimit = 500
    static let maxFileBytes: UInt64 = 5 * 1024 * 1024

    let fileURL: URL?
    private let state: Mutex<State>

    private struct State {
        var tail: [String] = []
        var file: FileHandle?
        var fileBytes: UInt64 = 0
    }

    init(fileURL: URL?) {
        self.fileURL = fileURL
        var initial = State()
        if let fileURL {
            (initial.file, initial.fileBytes) = Self.open(fileURL)
        }
        state = Mutex(initial)
    }

    func append(_ line: String) {
        let stamped = "\(Self.timestamp()) \(line)"
        state.withLock { state in
            state.tail.append(line)
            if state.tail.count > Self.tailLimit { state.tail.removeFirst(state.tail.count - Self.tailLimit) }
            guard let fileURL, let file = state.file else { return }
            let data = Data((stamped + "\n").utf8)
            try? file.write(contentsOf: data)
            state.fileBytes += UInt64(data.count)
            if state.fileBytes > Self.maxFileBytes {
                try? file.close()
                let previous = fileURL.deletingPathExtension().appendingPathExtension("1.log")
                try? FileManager.default.removeItem(at: previous)
                try? FileManager.default.moveItem(at: fileURL, to: previous)
                (state.file, state.fileBytes) = Self.open(fileURL)
            }
        }
    }

    func tail(_ count: Int = WorkerLog.tailLimit) -> [String] {
        state.withLock { Array($0.tail.suffix(count)) }
    }

    private static func open(_ url: URL) -> (FileHandle?, UInt64) {
        let manager = FileManager.default
        try? manager.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        if !manager.fileExists(atPath: url.path) { manager.createFile(atPath: url.path, contents: nil) }
        guard let handle = try? FileHandle(forWritingTo: url) else { return (nil, 0) }
        let size = (try? handle.seekToEnd()) ?? 0
        return (handle, size)
    }

    private static func timestamp() -> String {
        Date.now.formatted(
            .verbatim(
                "\(year: .defaultDigits)-\(month: .twoDigits)-\(day: .twoDigits) \(hour: .twoDigits(clock: .twentyFourHour, hourCycle: .zeroBased)):\(minute: .twoDigits):\(second: .twoDigits)",
                timeZone: .current, calendar: Calendar(identifier: .gregorian)))
    }
}
