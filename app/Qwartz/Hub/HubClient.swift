import Darwin
import Foundation
import Synchronization

/// How to launch the hub helper (`python -m qwartz.hub`, docs/PROTOCOL.md, "Hub helper").
struct HubConfiguration: Sendable, Equatable {
    var workerDirectory: URL
    /// `--fake FIXTURES_DIR`: recorded answers instead of Hugging Face (tests, `QWARTZ_HUB_FIXTURES`).
    var fixtures: URL?
    /// A JSON list that replaces `hf` in installs (tests, `QWARTZ_HF_COMMAND`).
    var hfCommand: String?
    /// The token from Settings, given to the helper as `HF_TOKEN` and nowhere else. Nil leaves huggingface_hub to
    /// its own token file (`hf auth login`).
    var token: String?
    /// The environment the helper's is made from: the app's own, less what must not reach Python.
    var baseEnvironment: [String: String]

    /// The venv's interpreter, launched directly, never through a shell or `uv`.
    var python: URL { workerDirectory.appending(path: ".venv/bin/python") }

    /// The helper's environment: the workers' rules (no inherited token, no Xcode or Python overrides), the
    /// Settings token as `HF_TOKEN`, and `QWARTZ_HF_COMMAND` only from `hfCommand`.
    var environment: [String: String] {
        var environment = WorkerClient.workerEnvironment(from: baseEnvironment, token: token)
        environment["QWARTZ_HF_COMMAND"] = hfCommand.flatMap { $0.isEmpty ? nil : $0 }
        return environment
    }
}

enum HubError: Error, Equatable, LocalizedError {
    /// The helper's `error` event (PROTOCOL, "Errors (hub helper)"). `message` is written for the user.
    case failed(code: String, message: String)
    /// The helper ended without an `error` event: its exit status, or minus the signal that stopped it, and the
    /// last lines of its stderr.
    case exited(Int32, logTail: [String] = [])
    case launchFailed(String)
    /// The helper exited cleanly without the answer the command expects, as one from another version might, and
    /// the last lines of its stderr (which name any events this app doesn't know).
    case noReply(logTail: [String] = [])
    /// A line on the helper's stdout that this app can't decode: the event it names (nil when it names none) and
    /// what was wrong. The run fails once the helper has exited, unless it sent an `error` event. The line itself
    /// is in the log tail.
    case unreadableReply(event: String?, detail: String)

    /// A helper this app can't read is from another version of the worker folder.
    private static let updateAdvice = "The worker folder may not match this version of Qwartz: run `uv sync` in it."

    var errorDescription: String? {
        switch self {
        case .failed(_, let message):
            return message
        case .exited(let status, let logTail):
            let how = status < 0 ? "was stopped by signal \(-status)" : "exited with status \(status)"
            return "The hub helper \(how)\(Self.lastLine(of: logTail)). Try again."
        case .launchFailed(let why):
            return why
        case .noReply(let logTail):
            return "The hub helper finished without an answer\(Self.lastLine(of: logTail)). \(Self.updateAdvice)"
        case .unreadableReply(let event, let detail):
            let what = event.map { "the hub helper's \"\($0)\" event" } ?? "a line from the hub helper"
            return "Qwartz can't read \(what) (\(detail)). \(Self.updateAdvice)"
        }
    }

    /// " (the last line)", or nothing when the tail is blank.
    private static func lastLine(of logTail: [String]) -> String {
        logTail.last { !$0.allSatisfy(\.isWhitespace) }.map { " (\($0.prefix(300)))" } ?? ""
    }
}

/// One run of the hub helper.
struct HubRun: Sendable {
    let pid: Int32
    /// The helper's arguments after the interpreter (`-m qwartz.hub …`). Pasted text never goes here.
    let arguments: [String]
    /// The run's events, in order. The stream ends once the helper has exited: normally after exit status 0 or a
    /// `cancel()`, with `HubError.failed` after an `error` event (which it doesn't yield), with
    /// `HubError.unreadableReply` after a line it can't decode (which it skips), else with `HubError.exited`.
    let events: AsyncThrowingStream<HubEvent, any Error>
    fileprivate let control: HubRunControl

    /// Stops the run: SIGTERM to the helper's process group (an install pauses and sends `paused`), then SIGKILL
    /// after 3 s if it is still running. A helper stopped before it could answer ends the stream without an error.
    func cancel() { control.cancel() }

    /// The last lines of the helper's stderr.
    func logTail() -> [String] { control.logTail() }
}

/// Runs the hub helper, one short-lived process per call. It works whether or not the workers run.
actor HubClient {
    nonisolated let configuration: HubConfiguration

    init(configuration: HubConfiguration) {
        self.configuration = configuration
    }

    // MARK: Runs

    /// Launches `python -m qwartz.hub [--fake …] <arguments>`. stdin is always a pipe: with `input`, it is written
    /// and closed; without, it stays open until the run ends, since an install pauses on its EOF (so it does if
    /// the app quits or dies).
    func start(_ arguments: [String], input: Data? = nil) throws -> HubRun {
        let configuration = configuration
        guard FileManager.default.isExecutableFile(atPath: configuration.python.path) else {
            throw HubError.launchFailed(
                "The worker folder has no Python environment. Run `uv sync` in \(configuration.workerDirectory.path).")
        }
        signal(SIGPIPE, SIG_IGN)  // a write to a helper that has gone must fail, not kill the app

        let argv = ["-m", "qwartz.hub"]
            + (configuration.fixtures.map { ["--fake", $0.path(percentEncoded: false)] } ?? []) + arguments
        let process = Process()
        process.executableURL = configuration.python
        process.arguments = argv
        process.currentDirectoryURL = configuration.workerDirectory
        process.environment = configuration.environment
        let stdin = Pipe(), stdout = Pipe(), stderr = Pipe()
        process.standardInput = stdin
        process.standardOutput = stdout
        process.standardError = stderr

        let (events, continuation) = AsyncThrowingStream<HubEvent, any Error>.makeStream()
        let control = HubRunControl(continuation: continuation)
        process.terminationHandler = { finished in
            control.exited(status: finished.terminationStatus, signaled: finished.terminationReason == .uncaughtSignal)
        }
        do {
            try process.run()
        } catch {
            throw HubError.launchFailed("Couldn't launch \(configuration.python.path): \(error.localizedDescription)")
        }
        let writer = stdin.fileHandleForWriting
        control.launched(process, stdin: input == nil ? writer : nil)
        control.read(stdout.fileHandleForReading, stderr.fileHandleForReading)
        if let input {
            // On a thread of its own: a long text fills the pipe until the helper reads it.
            Thread.detachNewThread {
                try? writer.write(contentsOf: input)
                try? writer.close()
            }
        }
        return HubRun(pid: process.processIdentifier, arguments: argv, events: events, control: control)
    }

    /// Everything in the models folder, paused installs, the built-in image models' cache state and the chat
    /// models. No network.
    func scan(modelsDir: URL) async throws -> HubScan {
        try await answer(["scan", "--models-dir=\(modelsDir.path(percentEncoded: false))"]) { event in
            if case .scan(let scan) = event { scan } else { nil }
        }
    }

    /// Searches Hugging Face for MLX repos. `kind` is `any`, `chat` or `image`; `sort` is `downloads`, `likes`,
    /// `updated` or `trending`. `workingSetBytes` (the image worker's GPU working set) sets the fit label; without
    /// it, 0.74 × RAM. A query that may hold a token is refused before launch: it would show in `ps` and go to
    /// Hugging Face as search text (spec H). Callers send such text to `parse`, over stdin.
    func search(
        query: String, kind: String, sort: String, limit: Int, workingSetBytes: Int64? = nil
    ) async throws -> [HubResult] {
        guard !Self.mayHoldToken(query) else {
            throw HubError.launchFailed(
                "The search text looks like it holds a Hugging Face token, so Qwartz didn't send it. Remove the token and search again.")
        }
        let run = try start(
            ["search", "--query=\(query)", "--kind=\(kind)", "--sort=\(sort)", "--limit=\(limit)"]
                + Self.memoryArguments(workingSetBytes: workingSetBytes))
        var results: [HubResult] = []
        return try await answer(of: run) { event in
            switch event {
            case .result(let result):
                results.append(result)
                return nil
            case .done: return results
            default: return nil
            }
        }
    }

    /// A repo at a revision (default `main`): its commit, the files install would fetch with these patterns, the
    /// definitive classification, the folder in `modelsDir` and the exact command.
    func inspect(
        repo: String, revision: String?, include: [String], exclude: [String], modelsDir: URL,
        workingSetBytes: Int64? = nil
    ) async throws -> HubInspection {
        let arguments =
            ["inspect", "--repo=\(repo)"] + (revision.map { ["--revision=\($0)"] } ?? [])
            + Self.patternArguments(include: include, exclude: exclude)
            + ["--models-dir=\(modelsDir.path(percentEncoded: false))"]
            + Self.memoryArguments(workingSetBytes: workingSetBytes)
        return try await answer(arguments) { event in
            if case .inspection(let inspection) = event { inspection } else { nil }
        }
    }

    /// The Hugging Face account in use, and where its token comes from.
    func whoami() async throws -> HubWhoami {
        try await answer(["whoami"]) { event in
            if case .whoami(let whoami) = event { whoami } else { nil }
        }
    }

    /// A pasted repo id, link or `hf download` line. The text goes to the helper's stdin, never its argv, so a token
    /// pasted with it never shows in `ps`.
    func parse(_ text: String) async throws -> HubPasted {
        try await answer(["parse"], input: Data(text.utf8)) { event in
            if case .parsed(let pasted) = event { pasted } else { nil }
        }
    }

    /// Starts an install of `repo` at the full commit `sha` (from `inspect`) into `modelsDir`. Its events are
    /// `plan`, `progress`, then `installed` or `paused`; a resume passes only the repo, the sha and the name.
    func install(
        repo: String, sha: String, modelsDir: URL, name: String? = nil, include: [String] = [], exclude: [String] = []
    ) throws -> HubRun {
        try start(
            ["install", "--repo=\(repo)", "--revision=\(sha)", "--models-dir=\(modelsDir.path(percentEncoded: false))"]
                + (name.map { ["--name=\($0)"] } ?? []) + Self.patternArguments(include: include, exclude: exclude))
    }

    // MARK: Helpers

    /// Whether `text` may hold a Hugging Face token: a token-shaped word (`hf_` and 30 or more letters and digits,
    /// as the helper's parse reads it), a `--token` option, or an assignment to a variable huggingface_hub reads a
    /// token from (PROTOCOL, parse). Such text goes only to the helper's stdin, never to argv.
    static func mayHoldToken(_ text: String) -> Bool {
        if text.range(of: #"hf_[A-Za-z0-9]{30,}"#, options: .regularExpression) != nil { return true }
        let flagOrVariable = #"(^|\s)(--token(=|\s|$)|(HF_TOKEN|HUGGING_FACE_HUB_TOKEN|HUGGING_FACE_API)=)"#
        return text.range(of: flagOrVariable, options: [.regularExpression, .caseInsensitive]) != nil
    }

    /// Runs a command and waits for the run to end; `pick` chooses the answer among its events. Cancelling the
    /// calling task stops the helper.
    private func answer<T>(_ arguments: [String], input: Data? = nil, _ pick: (HubEvent) -> T?) async throws -> T {
        try await answer(of: start(arguments, input: input), pick)
    }

    private func answer<T>(of run: HubRun, _ pick: (HubEvent) -> T?) async throws -> T {
        try await withTaskCancellationHandler {
            var answer: T?
            for try await event in run.events {
                if answer == nil { answer = pick(event) }
            }
            try Task.checkCancellation()
            guard let answer else { throw HubError.noReply(logTail: run.logTail()) }
            return answer
        } onCancel: {
            run.cancel()
        }
    }

    /// Values go after `=`, so one that starts with a dash is never read as an option.
    private static func patternArguments(include: [String], exclude: [String]) -> [String] {
        include.map { "--include=\($0)" } + exclude.map { "--exclude=\($0)" }
    }

    /// The fit label's figures (PROTOCOL, Units): this Mac's RAM, and the GPU working set, else 0.74 × RAM.
    private static func memoryArguments(workingSetBytes: Int64?) -> [String] {
        let ram = Int64(ProcessInfo.processInfo.physicalMemory)
        let workingSet = workingSetBytes.flatMap { $0 > 0 ? $0 : nil } ?? Int64(0.74 * Double(ram))
        return ["--ram-bytes=\(ram)", "--working-set-bytes=\(workingSet)"]
    }
}

/// The shared state of one run: the process, what its output said, and how it ended. Its readers, the
/// termination handler and `cancel()` reach it from different threads, so everything is behind one lock.
private final class HubRunControl: Sendable {
    static let tailLimit = 50
    /// After the process exits, how long to wait for its pipes to close (a child could hold them open).
    static let drainLimit: Duration = .seconds(2)
    static let killDelay: Duration = .seconds(3)

    private let continuation: AsyncThrowingStream<HubEvent, any Error>.Continuation
    private let state = Mutex(State())

    private struct State {
        var process: Process?
        var pid: Int32 = 0
        var stdin: FileHandle?
        var exit: (status: Int32, signaled: Bool)?
        var openPipes = 2
        var failure: (code: String, message: String)?
        /// The first line that didn't decode.
        var unreadable: (event: String?, detail: String)?
        var cancelRequested = false
        var finished = false
        var tail: [String] = []
    }

    init(continuation: AsyncThrowingStream<HubEvent, any Error>.Continuation) {
        self.continuation = continuation
    }

    /// Keeps the process (and the open end of its stdin, for a run without input) until it exits.
    func launched(_ process: Process, stdin: FileHandle?) {
        let pid = process.processIdentifier
        let closeNow: FileHandle? = state.withLock { state in
            state.pid = pid
            guard state.exit == nil else { return stdin }  // it has already gone
            state.process = process
            state.stdin = stdin
            return nil
        }
        try? closeNow?.close()
    }

    func read(_ stdout: FileHandle, _ stderr: FileHandle) {
        let output = pipeChunks(of: stdout, name: "qwartz.hub.stdout")
        let log = pipeChunks(of: stderr, name: "qwartz.hub.stderr")
        Task.detached { [self] in
            var lines = LineBuffer()
            for await chunk in output {
                for byte in chunk {
                    if let line = lines.append(byte) { received(line) }
                }
            }
            if let line = lines.finish() { received(line) }
            pipeClosed()
        }
        Task.detached { [self] in
            var lines = LineBuffer()
            for await chunk in log {
                for byte in chunk {
                    // Progress bars redraw with \r; give each redraw its own line.
                    if let line = lines.append(byte == 0x0D ? 0x0A : byte) { logged(String(decoding: line, as: UTF8.self)) }
                }
            }
            if let line = lines.finish() { logged(String(decoding: line, as: UTF8.self)) }
            pipeClosed()
        }
    }

    private func received(_ line: Data) {
        guard !line.isEmpty else { return }
        let event: HubEvent
        do {
            event = try HubEvent.decode(line)
        } catch {
            // Skipped, so a run's other events still arrive, but remembered: the run can't end as if all were well.
            logged("[qwartz] unreadable hub helper line: \(String(decoding: line.prefix(300), as: UTF8.self)) (\(error))")
            let unreadable = (event: HubEvent.name(of: line), detail: Self.brief(error))
            state.withLock { state in
                if state.unreadable == nil { state.unreadable = unreadable }
            }
            return
        }
        switch event {
        case .error(let code, let message):
            state.withLock { $0.failure = (code, message) }
        case .unknown(let name):
            logged("[qwartz] hub helper event this app doesn't know: \(name)")
            continuation.yield(event)
        default:
            continuation.yield(event)
        }
    }

    private func logged(_ line: String) {
        guard !line.allSatisfy(\.isWhitespace) else { return }
        state.withLock { state in
            state.tail.append(line)
            if state.tail.count > Self.tailLimit { state.tail.removeFirst(state.tail.count - Self.tailLimit) }
        }
    }

    func logTail() -> [String] { state.withLock { $0.tail } }

    private func pipeClosed() {
        state.withLock { $0.openPipes -= 1 }
        finishIfEnded(waitForPipes: true)
    }

    func exited(status: Int32, signaled: Bool) {
        let (stdin, pid): (FileHandle?, Int32) = state.withLock { state in
            state.exit = (status, signaled)
            state.process = nil
            defer { state.stdin = nil }
            return (state.stdin, state.pid)
        }
        try? stdin?.close()
        if signaled { Self.stopLeftovers(of: pid) }
        finishIfEnded(waitForPipes: true)
        Task.detached { [self] in
            try? await Task.sleep(for: Self.drainLimit)
            finishIfEnded(waitForPipes: false)
        }
    }

    /// Ends the stream once the process has exited and its output has been read.
    private func finishIfEnded(waitForPipes: Bool) {
        let outcome: HubError?? = state.withLock { state in
            guard !state.finished, let exit = state.exit, !waitForPipes || state.openPipes == 0 else { return nil }
            state.finished = true
            if let failure = state.failure { return .some(.failed(code: failure.code, message: failure.message)) }
            // Whatever the exit: a skipped answer, `installed` or `paused` must not pass for a clean end or a cancel.
            if let unreadable = state.unreadable {
                return .some(.unreadableReply(event: unreadable.event, detail: unreadable.detail))
            }
            if exit.status == 0, !exit.signaled { return .some(nil) }
            // Stopped as asked before it could answer (or pause): nothing went wrong.
            if state.cancelRequested, exit.signaled { return .some(nil) }
            return .some(.exited(exit.signaled ? -exit.status : exit.status, logTail: state.tail))
        }
        switch outcome {
        case .none: return
        case .some(.none): continuation.finish()
        case .some(.some(let error)): continuation.finish(throwing: error)
        }
    }

    func cancel() {
        let pid: Int32? = state.withLock { state in
            guard state.exit == nil, state.pid > 0 else { return nil }
            state.cancelRequested = true
            return state.pid
        }
        guard let pid else { return }
        Self.signalGroup(of: pid, SIGTERM)
        Task.detached { [self] in
            try? await Task.sleep(for: Self.killDelay)
            let running: Int32? = state.withLock { $0.exit == nil ? $0.pid : nil }
            if let running { Self.signalGroup(of: running, SIGKILL) }
        }
    }

    /// A decoding error in a few words: where in the line, and what was wrong.
    private static func brief(_ error: any Error) -> String {
        func place(_ path: [any CodingKey]) -> String {
            path.reduce(into: "") { place, key in
                if let index = key.intValue {
                    place += "[\(index)]"
                } else {
                    place += (place.isEmpty ? "" : ".") + key.stringValue
                }
            }
        }
        let said: String
        switch error as? DecodingError {
        case .typeMismatch(_, let context), .valueNotFound(_, let context), .dataCorrupted(let context):
            let at = place(context.codingPath)
            said = at.isEmpty ? context.debugDescription : "\(at): \(context.debugDescription)"
        case .keyNotFound(let key, let context):
            said = "\(place(context.codingPath + [key])) is missing"
        default:
            said = String(describing: error)
        }
        return said.hasSuffix(".") ? String(said.dropLast()) : said
    }

    /// After the helper died of a signal (a crash, a SIGKILL or jetsam the app didn't send, or a cancel), one SIGTERM
    /// to its process group. A helper killed outright runs none of its own cleanup, so an install's `hf` would keep
    /// downloading in that group, unseen and holding the install lock, until Resume or Discard stopped it. The group
    /// was the helper's: its number isn't reused while a member is left, and with none left `killpg` finds no group
    /// (ESRCH, ignored). Never the app's own group. No SIGKILL follows (`hf` has no SIGTERM handler): once the group
    /// is gone, its number could be reused.
    private static func stopLeftovers(of pid: Int32) {
        guard pid > 1, pid != getpid(), pid != getpgrp() else { return }
        killpg(pid, SIGTERM)
    }

    /// The helper makes itself a process-group leader as it starts (PROTOCOL, Process group), so a signal to its
    /// group reaches `hf` too. Before that it is still in the app's group: then only the helper is signalled.
    private static func signalGroup(of pid: Int32, _ signal: Int32) {
        guard pid > 1 else { return }
        if getpgid(pid) == pid {
            killpg(pid, signal)
        } else {
            kill(pid, signal)
        }
    }
}
