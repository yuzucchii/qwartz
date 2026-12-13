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
