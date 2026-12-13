import Darwin
import Foundation
import Testing

@testable import Qwartz

/// The Models screen's state against the real hub helper: recorded Hugging Face answers (`--fake`), the fake `hf`
/// for installs, a temporary models folder and an injected Trash. Never the network, real weights or the user's
/// folders.
@MainActor
@Suite(.timeLimit(.minutes(3)))
struct ModelLibraryTests {
    private static let deepSeek = "digiflow/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit"
    private typealias FakeHub = TestSupport.FakeHub

    /// What went to the "Trash", and what `check` said at that moment.
    private final class TrashLog {
        var urls: [URL] = []
        var check: () -> Bool = { true }
        var checks: [Bool] = []
    }

    private final class Counter {
        var count = 0
    }

    private func library(
        _ hub: FakeHub? = nil, models: URL? = nil, trash log: TrashLog = TrashLog()
    ) throws -> (ModelLibrary, URL) {
        let models = try models ?? TestSupport.temporaryDirectory()
        let library = ModelLibrary(settings: try TestSupport.hubSettings(models: models, hub: hub)) { url in
            log.checks.append(log.check())
            log.urls.append(url)
            try FileManager.default.removeItem(at: url)
        }
        return (library, models)
    }

    /// Selects the fake hub's repo and installs it, then waits until the install is done.
    private func installFakeRepo(_ library: ModelLibrary, name: String? = nil) async throws {
        await library.select(repo: FakeHub.repo)
        var inspection = try #require(library.selected, "inspect failed: \(library.selectionError ?? "no reason")")
        if let name { inspection.folderName = name }
        library.install(inspection)
        #expect(await TestSupport.eventually(within: .seconds(40)) { library.installs.isEmpty })
    }

    private func isRunning(_ install: ModelLibrary.Install?) -> Bool {
        if case .running = install?.state { return true }
        return false
    }

    private func doneBytes(_ install: ModelLibrary.Install?) -> Int64 {
        if case .running(let done, _, _) = install?.state { return done }
        return 0
    }

    // MARK: Search and selection

    @Test func searchFillsResultsAndHidesUnrunnable() async throws {
        let (library, _) = try library()
        library.query = "qwen"
        await library.search()
        #expect(library.searchError == nil && !library.searching)
        #expect(library.results.count == 2)
        #expect(library.results.allSatisfy { $0.classification.isRunnable }, "only what Qwartz can run")

        library.onlyRunnable = false
        #expect(library.results.count == 3)
        let gguf = try #require(library.results.first { !$0.classification.isRunnable })
        #expect(gguf.classification.reason?.contains("GGUF") == true)

        library.kind = .chat
        await library.search()
        #expect(!library.results.isEmpty && library.results.allSatisfy { $0.classification.kind == "chat" })
    }

    @Test func submitPastedHfLineSelectsRepo() async throws {
        let (library, _) = try library()
        await library.submit("hf download \(Self.deepSeek) --local-dir ~/models/x --quiet")
        let selected = try #require(library.selected, "\(library.searchError ?? library.selectionError ?? "")")
        #expect(selected.repo == Self.deepSeek && selected.sha.hasPrefix("6471ad9c"))
        #expect(library.ignoredWords == ["--local-dir ~/models/x", "--quiet"])
        #expect(library.results.isEmpty, "a pasted line selects its repo; it doesn't search")

        // A link selects its repo too.
        await library.submit("https://huggingface.co/tbhrc/phi_3_5_mini_instruct_4bit/tree/main")
        #expect(library.selected?.repo == "tbhrc/phi_3_5_mini_instruct_4bit" && library.ignoredWords.isEmpty)

        // Plain words search, and leave the selection alone.
        await library.submit("qwen")
        #expect(library.query == "qwen" && !library.results.isEmpty)
        #expect(library.selected?.repo == "tbhrc/phi_3_5_mini_instruct_4bit")

        // A line the helper refuses says why.
        await library.submit("hf download a/b --repo-type dataset")
        #expect(library.searchError?.contains("dataset") == true)
        #expect(library.selected?.repo == "tbhrc/phi_3_5_mini_instruct_4bit")
    }

    /// A token pasted with an `hf download` line reaches the helper over stdin only (spec H): not through the search
    /// a new kind runs again (ModelsView's `searchAgain`), nor in a line the paste check doesn't recognise.
    @Test func aPastedTokenNeverReachesArgv() async throws {
        let worker = try TestSupport.makeRecordingWorker()
        let library = ModelLibrary(
            settings: try TestSupport.hubSettings(models: try TestSupport.temporaryDirectory(), worker: worker.directory)
        ) { _ in }
        let secret = "QwartzArgvTestNotARealToken0123456"  // 34 letters and digits: token-shaped, not a token
        let token = "hf_\(secret)"
        library.query = "qwen"
        await library.search()
        #expect(!library.results.isEmpty, "\(library.searchError ?? "")")

        library.query = "hf download \(Self.deepSeek) --token \(token)"
        await library.submit(library.query)
        #expect(library.selected?.repo == Self.deepSeek, "\(library.searchError ?? library.selectionError ?? "")")
        #expect(library.ignoredWords == ["--token ***"])
        #expect(library.query == Self.deepSeek, "the field shows the repo, not the pasted line")
        library.kind = .chat
        await library.search()
        #expect(library.searchError == nil)

        // Lines that only a token marks as pasted: whatever reads them, the helper gets them on stdin.
        let lines = [
            "python -m huggingface_hub.cli.hf download a/b --token \(token)", "HF_TOKEN=\(token) python -m x", token,
            "\(token)/x", "qwen --token=abc",
        ]
        for line in lines {
            library.query = line
            await library.search()
            #expect(!library.query.contains("token") && !library.query.contains(secret), "cleared: \(line)")
            await library.submit(line)
            #expect(library.searchError != nil, "refused: \(line)")
        }

        let launches = worker.launches()
        #expect(launches.filter { $0.contains(" search --query=") }.count == 2, "\(launches)")
        #expect(launches.contains { $0.contains(" search --query=\(Self.deepSeek) --kind=chat") })
        #expect(launches.filter { $0.hasSuffix(" parse") }.count == 1 + 2 * lines.count)
        #expect(!launches.contains { $0.contains(secret) || $0.contains("token") }, "\(launches)")
    }

    // MARK: Installs

    @Test func installQueueRunsOneAtATime() async throws {
        let hub = try TestSupport.makeFakeHub(chunk: 16384, delay: 0.02)
        let (library, models) = try library(hub)
        await library.select(repo: FakeHub.repo)
        let first = try #require(library.selected)
        var second = first
        second.folderName = "\(FakeHub.name)-copy"
        library.install(first)
        library.install(second)
        library.install(first)  // already queued: not twice
        #expect(library.installs.map(\.name) == [FakeHub.name, second.folderName])
        #expect(library.installs.last?.state == .queued)

        var overlap = false
        var secondRan = false
        var secondStartedEarly = false
        let finished = await TestSupport.eventually(within: .seconds(60)) {
            let running = library.installs.filter { isRunning($0) }
            if running.count > 1 { overlap = true }
            if running.first?.name == second.folderName {
                secondRan = true
                if !FileManager.default.fileExists(atPath: models.appending(path: FakeHub.name).path) {
                    secondStartedEarly = true
                }
            }
            return library.installs.isEmpty
        }
        #expect(finished)
        #expect(!overlap, "never two installs at once")
        #expect(secondRan && !secondStartedEarly, "the second waited until the first was installed")
        for name in [FakeHub.name, second.folderName] {
            #expect(FileManager.default.fileExists(atPath: models.appending(path: "\(name)/\(FakeHub.shards[2])").path))
        }
    }

    @Test func installThenScanListsIt() async throws {
        let hub = try TestSupport.makeFakeHub(chunk: 65536, delay: 0.005)
        let (library, models) = try library(hub)
        let changes = Counter()
        library.onChange = { changes.count += 1 }
        await library.refresh()
        #expect(library.scan?.installed.isEmpty == true)

        try await installFakeRepo(library)
        #expect(changes.count == 1, "the image worker is told to look again")
        let item = try #require(library.scan?.installed.first { $0.name == FakeHub.name })
        #expect(item.path == models.appending(path: FakeHub.name).path)
        #expect(item.installedByQwartz && !item.symlink && item.usable && item.kind == "chat")
        #expect(item.repo == FakeHub.repo && item.sha == FakeHub.sha && item.sizeBytes == hub.total)
        #expect(library.scan?.paused.isEmpty == true)
        #expect(library.scan?.chatModels.contains { $0.custom && $0.path == item.path } == true)
    }

    @Test func removeRefusesSymlinksAndUserFolders() async throws {
        let hub = try TestSupport.makeFakeHub(chunk: 65536, delay: 0.005)
        let log = TrashLog()
        let (library, models) = try library(hub, trash: log)
        try TestSupport.makeModelFolder(in: models, name: "qwen-image-2.1-mine")
        // A Qwartz install moved elsewhere and linked back: a link is never removed, whatever it points to.
        try await installFakeRepo(library)
        let elsewhere = try TestSupport.temporaryDirectory().appending(path: FakeHub.name)
        try FileManager.default.moveItem(at: models.appending(path: FakeHub.name), to: elsewhere)
        try FileManager.default.createSymbolicLink(at: models.appending(path: "linked"), withDestinationURL: elsewhere)
        await library.refresh()

        let mine = try #require(library.scan?.installed.first { $0.name == "qwen-image-2.1-mine" })
        #expect(!mine.installedByQwartz)
        #expect(throws: (any Error).self) { try library.remove(mine) }
        let linked = try #require(library.scan?.installed.first { $0.name == "linked" })
        #expect(linked.symlink)
        #expect(throws: (any Error).self) { try library.remove(linked) }

        // The folder itself decides, not what the item claims.
        var forged = mine
        forged.installedByQwartz = true
        #expect(throws: (any Error).self) { try library.remove(forged) }
        var forgedLink = linked
        forgedLink.symlink = false
        forgedLink.installedByQwartz = true
        #expect(throws: (any Error).self) { try library.remove(forgedLink) }

        #expect(log.urls.isEmpty, "nothing went to the Trash")
        #expect(FileManager.default.fileExists(atPath: models.appending(path: "qwen-image-2.1-mine/vae/0.safetensors").path))
        #expect(FileManager.default.fileExists(atPath: elsewhere.appending(path: ".qwartz-install.json").path))
    }

    @Test func removeTrashesQwartzInstalls() async throws {
        let hub = try TestSupport.makeFakeHub(chunk: 65536, delay: 0.005)
        let log = TrashLog()
        let (library, models) = try library(hub, trash: log)
        try await installFakeRepo(library)
        let changes = Counter()
        library.onChange = { changes.count += 1 }
        let item = try #require(library.scan?.installed.first { $0.name == FakeHub.name })
        try library.remove(item)
        #expect(log.urls.map(\.path) == [models.appending(path: FakeHub.name).path])
        #expect(changes.count == 1)
        #expect(await TestSupport.eventually { library.scan?.installed.isEmpty == true }, "the list is read again")
    }

    @Test func pauseAllPausesARunningInstall() async throws {
        let hub = try TestSupport.makeFakeHub(chunk: 4096, delay: 0.03)  // about 4.5 s for the shards
        let (library, models) = try library(hub)
        await library.select(repo: FakeHub.repo)
        library.install(try #require(library.selected))
        #expect(await TestSupport.eventually { doneBytes(library.runningInstall) > 0 }, "the transfer is under way")
        await library.pauseAll()
        #expect(library.runningInstall == nil && library.installs.isEmpty)

        let staging = models.appending(path: ".installing-\(FakeHub.name)")
        #expect(FileManager.default.fileExists(atPath: staging.appending(path: ".qwartz-install.json").path))
        #expect(!TestSupport.installLockHeld(in: staging), "neither the helper nor hf is still running")
        #expect(!FileManager.default.fileExists(atPath: models.appending(path: FakeHub.name).path))

        await library.refresh()
        let paused = try #require(library.scan?.paused.first)
        #expect(paused.name == FakeHub.name && paused.repo == FakeHub.repo && paused.sha == FakeHub.sha)
        #expect(!paused.pidAlive && paused.totalBytes == hub.total)

        // Resume finishes it from the record.
        try hub.setPlan(chunk: 65536, delay: 0.005)
        await library.resume(paused)
        #expect(await TestSupport.eventually(within: .seconds(40)) { library.installs.isEmpty })
        #expect(FileManager.default.fileExists(atPath: models.appending(path: "\(FakeHub.name)/\(FakeHub.shards[2])").path))
        #expect(library.scan?.paused.isEmpty == true)
    }

    // MARK: Discard

    /// A paused install's staging folder with a record naming `pid`, as a helper writes it.
    private func stagingFolder(in models: URL, name: String, pid: Int32) throws -> URL {
        let staging = models.appending(path: ".installing-\(name)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: true)
        try Data(#"{"model_type": "llama"}"#.utf8).write(to: staging.appending(path: "config.json"))
        let record: [String: Any] = [
            "status": "installing", "repo": "qwartz-test/\(name)", "sha": FakeHub.sha, "kind": "chat", "base": "llama",
            "include": [String](), "exclude": [String](), "files": ["config.json": 23, "model.safetensors": 1000],
            "pid": pid, "started": "2026-12-13T10:00:00Z", "finished": NSNull(),
        ]
        try JSONSerialization.data(withJSONObject: record).write(to: staging.appending(path: ".qwartz-install.json"))
        return staging
    }

    /// A Python process started from the venv: `script`, then `arguments`. Its output is discarded.
    private func python(_ script: String, _ arguments: [String] = []) throws -> Process {
        let process = Process()
        process.executableURL = TestSupport.workerDirectory.appending(path: ".venv/bin/python")
        process.arguments = ["-c", script] + arguments
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        try process.run()
        return process
    }

    /// Whether `pid` has exited, reaped or not (a zombie until Foundation reaps it).
    private static func hasExited(_ pid: pid_t) -> Bool {
        var info = kinfo_proc()
        var size = MemoryLayout<kinfo_proc>.stride
        var name: [Int32] = [CTL_KERN, KERN_PROC, KERN_PROC_PID, pid]
        guard sysctl(&name, 4, &info, &size, nil, 0) == 0, size > 0 else { return true }
        return info.kp_proc.p_stat == CChar(SZOMB)
    }

    @Test func discardStopsALiveAttemptOnly() async throws {
        let log = TrashLog()
        let (library, models) = try library(trash: log)

        // A live attempt: a stand-in helper, leading its own process group, holds the lock and wrote its pid.
        let live = try stagingFolder(in: models, name: "live-one", pid: 1)
        let holder = try python(
            """
            import fcntl, os, sys, time
            os.setpgid(0, 0)
            fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o644)
            fcntl.flock(fd, fcntl.LOCK_EX)
            os.ftruncate(fd, 0)
            os.pwrite(fd, f"{os.getpid()}\\n".encode(), 0)
            time.sleep(120)
            """, [live.appending(path: ".qwartz-install.lock").path])
        defer { if holder.isRunning { kill(holder.processIdentifier, SIGKILL) } }
        let lockFile = live.appending(path: ".qwartz-install.lock")
        #expect(
            await TestSupport.eventually {
                TestSupport.installLockHeld(in: live)
                    && (try? String(contentsOf: lockFile, encoding: .utf8)) == "\(holder.processIdentifier)\n"
            })
        await library.refresh()
        let paused = try #require(library.scan?.paused.first { $0.name == "live-one" })
        #expect(paused.pidAlive)
        let holderPID = holder.processIdentifier
        log.check = { Self.hasExited(holderPID) }
        try await library.discard(paused)
        #expect(log.urls.map(\.path) == [live.path])
        #expect(log.checks == [true], "the attempt had stopped before its folder went to the Trash")
        #expect(await TestSupport.eventually { !holder.isRunning })
        #expect(holder.terminationReason == .uncaughtSignal && holder.terminationStatus == SIGTERM)

        // An attempt that ended long ago: its record and lock file name a live process that doesn't hold the lock
        // (pids are reused). It must never be signalled.
        let decoy = try python("import os, time\nos.setpgid(0, 0)\ntime.sleep(120)")
        defer { if decoy.isRunning { kill(decoy.processIdentifier, SIGKILL) } }
        let stale = try stagingFolder(in: models, name: "stale-one", pid: decoy.processIdentifier)
        try Data("\(decoy.processIdentifier)\n".utf8).write(to: stale.appending(path: ".qwartz-install.lock"))
        await library.refresh()
        let stalePaused = try #require(library.scan?.paused.first { $0.name == "stale-one" })
        #expect(!stalePaused.pidAlive)
        try await library.discard(stalePaused)
        #expect(log.urls.map(\.path) == [live.path, stale.path])
        try await Task.sleep(for: .milliseconds(300))
        #expect(decoy.isRunning, "the record's pid was never signalled")

        // Only a staging folder in the models folder is ever discarded.
        var elsewhere = stalePaused
        elsewhere.path = try TestSupport.temporaryDirectory().appending(path: ".installing-stale-one").path
        try FileManager.default.createDirectory(atPath: elsewhere.path, withIntermediateDirectories: true)
        await #expect(throws: (any Error).self) { try await library.discard(elsewhere) }
        #expect(log.urls.count == 2)
    }

    // MARK: Account

    @Test func aTokenSavedInSettingsReachesWhoami() async throws {
        let (library, _) = try library()
        await library.refreshWhoami()
        #expect(library.whoami?.source == "none" && !library.hasToken)
        try await library.saveToken("  hf_settingstoken  ")
        #expect(library.hasToken && library.settings.tokenStore.read() == "hf_settingstoken")
        #expect(library.whoami?.source == "settings" && library.whoami?.user == "fixture-user")
        try await library.saveToken(nil)
        #expect(!library.hasToken && library.whoami?.source == "none")
    }
}
