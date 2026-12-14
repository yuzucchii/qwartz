import Darwin
import Foundation
import Testing

@testable import Qwartz

/// WorkerClient against a real worker process running the fake engine.
@Suite(.timeLimit(.minutes(2)))
struct WorkerClientTests {
    private func started(stepDelay: Double = 0.02, logFile: URL? = nil) async throws -> WorkerClient {
        let client = WorkerClient(configuration: TestSupport.fakeConfiguration(stepDelay: stepDelay, logFile: logFile))
        try await client.start()
        return client
    }

    /// A worker folder whose `qwartz` package is `Fixtures/stub_worker.py`, run by the venv's interpreter
    /// (standard library only). Returns the started client and the folder, its working directory.
    private func startedStub(token: String? = nil) async throws -> (WorkerClient, URL) {
        let (configuration, folder) = try stubConfiguration(token: token)
        let client = WorkerClient(configuration: configuration)
        try await client.start()
        return (client, folder)
    }

    private func stubConfiguration(token: String? = nil, arguments: [String] = []) throws -> (WorkerConfiguration, URL) {
        let folder = try TestSupport.temporaryDirectory()
        let package = folder.appending(path: "qwartz", directoryHint: .isDirectory)
        let bin = folder.appending(path: ".venv/bin", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: package, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)
        try Data().write(to: package.appending(path: "__init__.py"))
        try FileManager.default.copyItem(
            at: TestSupport.repoRoot.appending(path: "app/QwartzTests/Fixtures/stub_worker.py"),
            to: package.appending(path: "__main__.py"))
        try FileManager.default.createSymbolicLink(
            at: bin.appending(path: "python"), withDestinationURL: TestSupport.workerDirectory.appending(path: ".venv/bin/python"))
        let configuration = WorkerConfiguration(
            workerDirectory: folder, engine: .fake, extraArguments: arguments, readyTimeout: .seconds(30), token: token)
        return (configuration, folder)
    }

    /// `stub-env.json`, written by the stub at startup.
    private struct StubEnvironment: Decodable {
        var pid: Int32
        var keys: [String]
        var hfToken: String?

        enum CodingKeys: String, CodingKey {
            case pid, keys
            case hfToken = "hf_token"
        }

        init(in folder: URL) throws {
            self = try JSONDecoder().decode(Self.self, from: Data(contentsOf: folder.appending(path: "stub-env.json")))
        }
    }

    private func load(_ client: WorkerClient, _ model: String = "z-image-turbo") async throws {
        let reply = try await client.request(.load(LoadParams(model: model, lowRam: true)))
        guard case .loaded(let info) = reply else {
            Issue.record("expected loaded, got \(reply)")
            return
        }
        #expect(info.model == model)
    }

    @Test func startAnswersHelloAndStopEndsTheProcess() async throws {
        let client = try await started()
        let ready = try #require(await client.ready)
        #expect(ready.engine == "fake" && ready.protocolVersion == 1)
        #expect(await client.state == .idle)
        let pid = try #require(await client.pid)
        await client.stop()
        #expect(await client.state == .stopped)
        #expect(await client.pid == nil)
        #expect(kill(pid, 0) != 0, "the worker process is gone")
    }

    @Test func loadThenGenerateReportsEveryStep() async throws {
        let folder = try TestSupport.temporaryDirectory()
        let client = try await started()
        defer { Task { await client.stop() } }
        guard case .models(let models, _) = try await client.request(.models) else { Issue.record("no models"); return }
        #expect(models.contains { $0.key == "z-image-turbo" })
        #expect(models.contains { $0.key == "qwen-image-2.1-turbo" && $0.rgba && $0.sizeMultiple == 32 })

        try await load(client)
        let job = try await client.send(.generate(TestSupport.generate(into: folder, steps: 4)))
        #expect(await client.state == .busy)
        var steps: [Int] = []
        var done: JobDone?
        for try await event in job.events {
            switch event {
            case .progress(let progress): steps.append(progress.step)
            case .done(let finished): done = finished
            default: break
            }
        }
        #expect(steps == [1, 2, 3, 4])
        let finished = try #require(done)
        #expect(FileManager.default.fileExists(atPath: finished.path))
        #expect(finished.metadataPath.map { FileManager.default.fileExists(atPath: $0) } == true)
        #expect(await client.state == .idle)
    }

    @Test func jobsCanFollowEachOtherWithoutBusyErrors() async throws {
        let folder = try TestSupport.temporaryDirectory()
        let client = try await started(stepDelay: 0)
        defer { Task { await client.stop() } }
        try await load(client)
        for index in 0..<15 {
            let reply = try await client.request(.generate(TestSupport.generate(into: folder, name: "\(index).png", steps: 1)))
            guard case .done = reply else { Issue.record("job \(index) ended with \(reply)"); return }
        }
    }

    @Test func aSecondWorkCommandIsRefusedWhileOneRuns() async throws {
        let folder = try TestSupport.temporaryDirectory()
        let client = try await started(stepDelay: 0.05)
        defer { Task { await client.stop() } }
        try await load(client)
        let first = try await client.send(.generate(TestSupport.generate(into: folder, steps: 10)))
        await #expect(throws: WorkerError.busy) {
            try await client.send(.generate(TestSupport.generate(into: folder, name: "b.png")))
        }
        guard case .done = try await first.result() else { Issue.record("the first job didn't finish"); return }
    }

    @Test func cancelStopsBetweenStepsAndKeepsTheModel() async throws {
        let folder = try TestSupport.temporaryDirectory()
        let client = try await started(stepDelay: 0.05)
        defer { Task { await client.stop() } }
        try await load(client)
        let job = try await client.send(.generate(TestSupport.generate(into: folder, steps: 40)))
        var terminal: WorkerEvent?
        for try await event in job.events {
            if case .progress(let progress) = event, progress.step == 2 { await client.cancelActiveWork() }
            if event.isTerminal { terminal = event }
        }
        guard case .cancelled(let atStep) = terminal, let atStep else { Issue.record("expected cancelled, got \(String(describing: terminal))"); return }
        #expect((2..<40).contains(atStep))
        #expect(!FileManager.default.fileExists(atPath: folder.appending(path: "a.png").path))
        guard case .done = try await client.request(.generate(TestSupport.generate(into: folder, name: "after.png", steps: 1))) else {
            Issue.record("the model should still be loaded")
            return
        }
    }

    @Test func workerErrorsAreThrownWithTheirCode() async throws {
        let folder = try TestSupport.temporaryDirectory()
        let client = try await started()
        defer { Task { await client.stop() } }
        do {
            _ = try await client.request(.generate(TestSupport.generate(into: folder)))
            Issue.record("generate before load should fail")
        } catch WorkerError.failed(let failure) {
            #expect(failure.code == "not_loaded")
        }
        try await load(client)
        do {
            _ = try await client.request(.generate(TestSupport.generate(into: folder, width: 250)))
            Issue.record("a width off the grid should fail")
        } catch WorkerError.failed(let failure) {
            #expect(failure.code == "bad_request" && failure.message.contains("multiple of 16"))
        }
        #expect(await client.state == .idle)
    }

    @Test func aCrashFailsTheRunningJobAndTheClientCanStartAgain() async throws {
        let folder = try TestSupport.temporaryDirectory()
        let client = try await started(stepDelay: 0.05)
        try await load(client)
        let job = try await client.send(.generate(TestSupport.generate(into: folder, steps: 100)))
        do {
            for try await event in job.events {
                if case .progress = event { await client.sendSignal(SIGKILL) }
            }
            Issue.record("the job should fail when the worker dies")
        } catch WorkerError.exited(let exit) {
            #expect(exit.signaled && exit.status == SIGKILL)
            #expect(exit.summary.contains("SIGKILL"))
        }
        guard case .crashed = await client.state else { Issue.record("state should be crashed"); return }
        await #expect(throws: WorkerError.notRunning) { try await client.send(.stats) }

        // Restart: a new process with nothing loaded.
        try await client.start()
        #expect(await client.state == .idle)
        do {
            _ = try await client.request(.generate(TestSupport.generate(into: folder)))
            Issue.record("the restarted worker has no model")
        } catch WorkerError.failed(let failure) {
            #expect(failure.code == "not_loaded")
        }
        await client.stop()
    }

    @Test func notificationsCarryStatesAndUnsolicitedStats() async throws {
        let client = WorkerClient(configuration: TestSupport.fakeConfiguration())
        try await client.start()
        try await load(client)
        await client.stop()
        var states: [WorkerState] = []
        var sawStats = false
        for await note in client.notifications {
            switch note {
            case .state(let state): states.append(state)
            case .event(.stats(let stats)): sawStats = sawStats || stats.model == "z-image-turbo"
            default: break
            }
            if states.last == .stopped { break }
        }
        #expect(states == [.starting, .idle, .loading, .idle, .stopped])
        #expect(sawStats)
    }

    @Test func stderrGoesToTheRollingLog() async throws {
        let logFile = try TestSupport.temporaryDirectory().appending(path: "worker.log")
        let client = try await started(logFile: logFile)
        try await load(client)
        await client.stop()
        let text = try String(contentsOf: logFile, encoding: .utf8)
        #expect(text.contains("--- worker launched"))
        #expect(text.contains("--- worker stopped ---"))
        #expect(client.log.tail().contains { $0.contains("worker launched") })
    }

    @Test func xcodeAndPythonVariablesDontReachTheWorker() {
        let environment = WorkerClient.workerEnvironment(from: [
            "HOME": "/Users/me", "PATH": "/usr/bin", "QWARTZ_LOG_LEVEL": "DEBUG",
            "DYLD_LIBRARY_PATH": "/build", "DYLD_FRAMEWORK_PATH": "/build", "__XPC_DYLD_LIBRARY_PATH": "/build",
            "XCTestConfigurationFilePath": "/tmp/x.xctestconfiguration", "XCInjectBundleInto": "/build/Qwartz",
            "PYTHONPATH": "/elsewhere", "PYTHONHOME": "/elsewhere",
        ])
        #expect(environment == ["HOME": "/Users/me", "PATH": "/usr/bin", "QWARTZ_LOG_LEVEL": "DEBUG", "PYTHONUNBUFFERED": "1"])
    }

    @Test func workerEnvironmentStripsTokens() {
        let inherited = [
            "HOME": "/Users/me", "HF_TOKEN": "from-the-shell", "HUGGING_FACE_HUB_TOKEN": "from-the-shell",
            "HUGGING_FACE_API": "from-a-dotenv", "HF_HUB_OFFLINE": "1",
        ]
        let clean = WorkerClient.workerEnvironment(from: inherited)
        #expect(clean["HF_TOKEN"] == nil)
        #expect(clean["HUGGING_FACE_HUB_TOKEN"] == nil)
        #expect(clean["HUGGING_FACE_API"] == nil)
        #expect(clean["HOME"] == "/Users/me" && clean["HF_HUB_OFFLINE"] == "1")

        let withToken = WorkerClient.workerEnvironment(from: inherited, token: "t")
        #expect(withToken["HF_TOKEN"] == "t")
        #expect(withToken["HUGGING_FACE_HUB_TOKEN"] == nil && withToken["HUGGING_FACE_API"] == nil)
    }

    @Test func theWorkerSeesOnlyTheConfiguredToken() async throws {
        for token in ["stub-settings-token", nil] {
            let (client, folder) = try await startedStub(token: token)
            await client.stop()
            let report = try StubEnvironment(in: folder)
            #expect(report.hfToken == token)
            #expect(!report.keys.contains("HUGGING_FACE_HUB_TOKEN") && !report.keys.contains("HUGGING_FACE_API"))
            #expect(!report.keys.contains { $0.hasPrefix("DYLD_") || $0.hasPrefix("XCTest") })
        }
    }

    @Test func anUnreadableReplyFailsItsRequest() async throws {
        let (client, _) = try await startedStub()
        defer { Task { await client.stop() } }
        await #expect(throws: WorkerError.unreadableReply) { try await client.request(.models) }
        #expect(client.log.tail().contains { $0.hasPrefix("[qwartz] unreadable worker line: ") && $0.contains(#""bad""#) })

        // A work command whose terminal event can't be read must not leave the client busy.
        await #expect(throws: WorkerError.unreadableReply) {
            try await client.request(.load(LoadParams(model: "z-image-turbo", lowRam: true)))
        }
        #expect(await client.state == .idle)
        guard case .unloaded = try await client.request(.unload) else {
            Issue.record("the next work command should run")
            return
        }
    }

    @Test func anUnreadableReadyStopsTheWorker() async throws {
        let (configuration, folder) = try stubConfiguration(arguments: ["--stub-bad-ready"])
        let client = WorkerClient(configuration: configuration)
        let started = ContinuousClock.now
        await #expect(throws: WorkerError.unreadableReply) { try await client.start() }
        #expect(ContinuousClock.now - started < .seconds(10), "fails at once, not after the ready timeout")
        #expect(await client.state == .stopped)
        #expect(await client.pid == nil)
        #expect(kill(try StubEnvironment(in: folder).pid, 0) != 0, "the stub process is gone")
    }

    @Test func aWorkerOfTheOtherRoleIsRefused() async throws {
        var (configuration, folder) = try stubConfiguration()
        configuration.role = .chat  // the stub always answers as the image worker
        let client = WorkerClient(configuration: configuration)
        await #expect(throws: WorkerError.unexpectedReply("ready from the image worker, not the chat worker")) {
            try await client.start()
        }
        #expect(await client.state == .stopped && client.configuration.role == .chat)
        #expect(kill(try StubEnvironment(in: folder).pid, 0) != 0, "the stub process is gone")

        // An engine that can't run the role is refused before anything is launched.
        let mismatched = WorkerConfiguration(workerDirectory: TestSupport.workerDirectory, role: .image, engine: .mlxlm)
        #expect(mismatched.problem == "The mlxlm engine can't run the image worker.")
        await #expect(throws: WorkerError.launchFailed("The mlxlm engine can't run the image worker.")) {
            try await WorkerClient(configuration: mismatched).start()
        }
        #expect(WorkerConfiguration(workerDirectory: TestSupport.workerDirectory, role: .chat, engine: .mflux).problem != nil)
        #expect(WorkerConfiguration(workerDirectory: TestSupport.workerDirectory, role: .chat, engine: .fake).problem == nil)
    }

    @Test func nonWorkRequestsTimeOut() async throws {
        let (client, _) = try await startedStub()
        defer { Task { await client.stop() } }
        let started = ContinuousClock.now
        await #expect(throws: WorkerError.noReply(command: "stats", within: .milliseconds(300))) {
            try await client.request(.stats, timeout: .milliseconds(300))
        }
        #expect(ContinuousClock.now - started < .seconds(2))
        guard case .unloaded = try await client.request(.unload) else {
            Issue.record("the client should still work after a timeout")
            return
        }
    }

    @Test func aTimedOutWorkCommandStaysActiveUntilTheWorkerEndsIt() async throws {
        let folder = try TestSupport.temporaryDirectory()
        let (client, _) = try await startedStub()
        defer { Task { await client.stop() } }
        await #expect(throws: WorkerError.noReply(command: "generate", within: .milliseconds(200))) {
            try await client.request(.generate(TestSupport.generate(into: folder)), timeout: .milliseconds(200))
        }
        // The worker is still running it, so the client doesn't claim to be free.
        await #expect(throws: WorkerError.busy) { try await client.send(.unload) }
        // Its late `done` ends it.
        let deadline = ContinuousClock.now + .seconds(5)
        while await client.state != .idle, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(await client.state == .idle)
        guard case .unloaded = try await client.request(.unload) else {
            Issue.record("the next work command should run")
            return
        }
    }

    @Test func anUnreadableProgressLineEndsItsJobWhenTheWorkerDoes() async throws {
        let (client, _) = try await startedStub()
        defer { Task { await client.stop() } }
        let started = ContinuousClock.now
        await #expect(throws: WorkerError.unreadableReply) {
            try await client.request(.download(DownloadParams(model: "z-image-turbo")))
        }
        // The client cancelled the job, and its stream ended when the worker ended it (half a second after the
        // cancel), not at once: so the next work command finds the worker free, not `busy`.
        #expect(ContinuousClock.now - started >= .milliseconds(400))
        #expect(await client.state == .idle)
        guard case .unloaded = try await client.request(.unload) else {
            Issue.record("the next work command should run")
            return
        }
    }

    @Test func anUnreadableLateEndOfATimedOutWorkCommandFreesTheClient() async throws {
        let folder = try TestSupport.temporaryDirectory()
        let (client, _) = try await startedStub()
        defer { Task { await client.stop() } }
        let params = EditParams(
            prompt: "a red door", negativePrompt: nil, seed: 1, steps: nil, guidance: nil, references: [],
            maskPath: nil, autoMask: nil, outputPath: folder.appending(path: "a.png").path)
        await #expect(throws: WorkerError.noReply(command: "edit", within: .milliseconds(200))) {
            try await client.request(.edit(params), timeout: .milliseconds(200))
        }
        await #expect(throws: WorkerError.busy) { try await client.send(.unload) }
        // Its late `done` can't be read, but it still ends the job.
        let deadline = ContinuousClock.now + .seconds(5)
        while await client.state != .idle, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(await client.state == .idle)
        guard case .unloaded = try await client.request(.unload) else {
            Issue.record("the next work command should run")
            return
        }
    }

    @Test func anUnknownReplyToANonWorkRequestFailsIt() async throws {
        let (configuration, _) = try stubConfiguration(arguments: ["--stub-unknown-stats"])
        let client = WorkerClient(configuration: configuration)
        try await client.start()
        defer { Task { await client.stop() } }
        let started = ContinuousClock.now
        do {
            _ = try await client.request(.stats, timeout: .seconds(10))
            Issue.record("an unknown reply to stats should fail the request")
        } catch WorkerError.unexpectedReply(let what) {
            #expect(what == #"an unknown "surprise" event"#)
        }
        #expect(ContinuousClock.now - started < .seconds(5), "fails at once, not after the timeout")
    }

    @Test func replyProblemsSayWhatHappenedAndWhatToDo() {
        #expect(
            WorkerError.noReply(command: "models", within: .seconds(30)).localizedDescription
                == "The worker didn't answer models within 30 s. Restart the worker.")
        #expect(
            WorkerError.noReply(command: "stats", within: .milliseconds(1500)).localizedDescription
                == "The worker didn't answer stats within 1.5 s. Restart the worker.")
        #expect(
            WorkerError.unreadableReply.localizedDescription
                == "The worker sent a reply Qwartz can't read. Restart the worker; the worker log has the line.")
    }

    @Test func aMissingEnvironmentIsReportedBeforeLaunch() async throws {
        let empty = try TestSupport.temporaryDirectory()
        let client = WorkerClient(configuration: WorkerConfiguration(workerDirectory: empty, engine: .fake))
        do {
            try await client.start()
            Issue.record("start should fail without a venv")
        } catch WorkerError.launchFailed(let why) {
            #expect(why.contains("uv sync"))
        }
        #expect(await client.state == .stopped)
    }
}
