import Darwin
import Foundation
import Testing

@testable import Qwartz

/// HubClient against the real hub helper (`python -m qwartz.hub --fake …`): recorded Hugging Face answers, the fake
/// `hf` for installs, a Hugging Face home with no token file, and offline. Never the network or real weights.
@MainActor
@Suite(.timeLimit(.minutes(2)))
struct HubClientTests {
    private static let deepSeek = "digiflow/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit"

    private func client(
        fixtures: URL? = TestSupport.hubFixtures, token: String? = nil, environment: [String: String] = [:]
    ) throws -> HubClient {
        HubClient(configuration: try TestSupport.hubConfiguration(fixtures: fixtures, token: token, environment: environment))
    }

    private func events(of run: HubRun, onEvent: (HubEvent) -> Void = { _ in }) async throws -> [HubEvent] {
        var events: [HubEvent] = []
        for try await event in run.events {
            events.append(event)
            onEvent(event)
        }
        return events
    }

    private func installer(_ hub: TestSupport.FakeHub) throws -> HubClient {
        try client(fixtures: hub.fixtures, environment: hub.environment)
    }

    /// Whether some process holds the install lock in `folder` (PROTOCOL, install, "The install lock").
    private func lockHeld(in folder: URL) -> Bool {
        let descriptor = open(folder.appending(path: ".qwartz-install.lock").path, O_RDONLY)
        guard descriptor >= 0 else { return false }
        defer { close(descriptor) }
        return flock(descriptor, LOCK_SH | LOCK_NB) != 0
    }

    @Test func searchReturnsClassifiedResults() async throws {
        let results = try await client().search(query: "qwen", kind: "any", sort: "downloads", limit: 30)
        #expect(results.map(\.repo).count == 3)
        let deepSeek = try #require(results.first { $0.repo == Self.deepSeek })
        #expect(deepSeek.classification.kind == "chat")
        #expect(deepSeek.classification.builtin == "deepseek-v4-qwen3.5-9b" && deepSeek.classification.bits == 4)
        #expect(deepSeek.classification.notes == ["Vision part unused"])
        #expect(deepSeek.bytes == 5_950_061_024 && deepSeek.fit != nil && deepSeek.gated == nil)
        #expect(deepSeek.lastModified != nil && deepSeek.pipelineTag == "text-generation")
        let gguf = try #require(results.first { $0.repo.hasSuffix("-GGUF") })
        #expect(gguf.classification.kind == "unsupported" && gguf.classification.reason?.contains("GGUF") == true)
        #expect(gguf.fit == nil && gguf.bytes == nil)
        let downloads = results.compactMap(\.downloads)
        #expect(downloads == downloads.sorted(by: >), "sorted by downloads")

        let chat = try await client().search(query: "qwen", kind: "chat", sort: "downloads", limit: 30)
        #expect(chat.map(\.repo) == results.filter { $0.classification.kind == "chat" }.map(\.repo))
    }

    @Test func inspectDefaultChatModel() async throws {
        let models = try TestSupport.temporaryDirectory()
        let inspection = try await client().inspect(
            repo: Self.deepSeek, revision: nil, include: [], exclude: [], modelsDir: models)
        #expect(inspection.sha.hasPrefix("6471ad9c") && inspection.sha.count == 40)
        #expect(inspection.classification.kind == "chat" && inspection.classification.base == "qwen3_5")
        #expect(inspection.totalBytes == 5_975_599_072)
        #expect(inspection.totalBytes == inspection.files.map(\.size).reduce(0, +))
        #expect(!inspection.files.contains { $0.path.hasSuffix(".py") })
        #expect(inspection.folderName == "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit")
        #expect(inspection.license == "apache-2.0" && inspection.gated == nil && inspection.fit != nil)
        #expect(inspection.command.hasPrefix("hf download \(Self.deepSeek) --revision \(inspection.sha) "))
        #expect(inspection.command.contains(models.appending(path: inspection.folderName).path))
    }

    @Test func scanOfAnEmptyFolder() async throws {
        let scan = try await client().scan(modelsDir: try TestSupport.temporaryDirectory())
        #expect(scan.installed.isEmpty && scan.paused.isEmpty && scan.chatUnusable.isEmpty)
        let builtins = scan.chatModels.filter { !$0.custom }
        #expect(builtins.count == 2)
        #expect(builtins.map(\.key) == ["deepseek-v4-qwen3.5-9b", "phi-3.5-mini"])
        #expect(builtins.allSatisfy { !$0.installed && $0.path == nil })
        let deepSeek = try #require(builtins.first)
        #expect(deepSeek.repo == Self.deepSeek && deepSeek.revision?.hasPrefix("6471ad9c") == true)
        #expect(deepSeek.thinking && deepSeek.tools && deepSeek.role == "quality" && deepSeek.contextLimit == 32768)
        #expect(deepSeek.samplingThink?.topK == 20 && deepSeek.samplingPlain.temperature == 0.7)
        let phi = builtins[1]
        #expect(phi.samplingThink == nil && phi.samplingPlain.temperature == 0 && phi.samplingPlain.topP == nil)
        #expect(scan.builtinImage.contains { $0.key == "z-image-turbo" && $0.bytes > 0 })
    }

    @Test func installRunsToInstalled() async throws {
        let hub = try TestSupport.makeFakeHub(chunk: 16384, delay: 0.02)
        let models = try TestSupport.temporaryDirectory()
        let run = try await installer(hub).install(
            repo: TestSupport.FakeHub.repo, sha: TestSupport.FakeHub.sha, modelsDir: models, name: nil, include: [],
            exclude: [])
        #expect(run.pid > 0)
        let events = try await events(of: run)

        guard case .plan(let plan) = events.first else {
            Issue.record("the first event should be the plan, not \(String(describing: events.first))")
            return
        }
        #expect(plan.repo == TestSupport.FakeHub.repo && plan.sha == TestSupport.FakeHub.sha)
        #expect(plan.name == TestSupport.FakeHub.name && plan.totalBytes == hub.total && plan.missingBytes == hub.total)
        #expect(plan.files.count == hub.files.count)
        let progress = events.compactMap { event -> (done: Int64, total: Int64)? in
            if case .progress(let done, let total, _) = event { return (done, total) }
            return nil
        }
        #expect(progress.count >= 2)
        #expect(progress.allSatisfy { $0.total == hub.total })
        #expect(progress.map(\.done) == progress.map(\.done).sorted(), "done never goes down")
        #expect(progress.last?.done == hub.total)

        let final = models.appending(path: TestSupport.FakeHub.name)
        guard case .installed(let path, let name, let bytes) = events.last else {
            Issue.record("the last event should be installed, not \(String(describing: events.last))")
            return
        }
        #expect(path == final.path && name == TestSupport.FakeHub.name && bytes == hub.total)
        for shard in TestSupport.FakeHub.shards {
            let size = try FileManager.default.attributesOfItem(atPath: final.appending(path: shard).path)[.size] as? Int
            #expect(size == TestSupport.FakeHub.shardBytes)
        }
        #expect(!FileManager.default.fileExists(atPath: models.appending(path: ".installing-\(TestSupport.FakeHub.name)").path))
    }

    @Test func cancelPausesTheInstall() async throws {
        let hub = try TestSupport.makeFakeHub(chunk: 4096, delay: 0.03)  // about 4.5 s for the shards
        let models = try TestSupport.temporaryDirectory()
        let run = try await installer(hub).install(
            repo: TestSupport.FakeHub.repo, sha: TestSupport.FakeHub.sha, modelsDir: models, name: nil, include: [],
            exclude: [])
        var cancelled = false
        let events = try await events(of: run) { event in
            if case .progress = event, !cancelled {
                cancelled = true
                run.cancel()
            }
        }
        #expect(cancelled)
        guard case .paused(let done, let total) = events.last else {
            Issue.record("the last event should be paused, not \(String(describing: events.last))")
            return
        }
        #expect(total == hub.total && done < total)
        let staging = models.appending(path: ".installing-\(TestSupport.FakeHub.name)")
        #expect(FileManager.default.fileExists(atPath: staging.appending(path: ".qwartz-install.json").path))
        #expect(!FileManager.default.fileExists(atPath: models.appending(path: TestSupport.FakeHub.name).path))
        #expect(!lockHeld(in: staging), "neither the helper nor hf is still running")
        #expect(kill(run.pid, 0) != 0, "the helper has exited")
    }

    @Test func helperErrorBecomesHubError() async throws {
        do {
            _ = try await client().inspect(
                repo: "nobody/nothing-here", revision: nil, include: [], exclude: [],
                modelsDir: try TestSupport.temporaryDirectory())
            Issue.record("inspecting an unknown repo should fail")
        } catch HubError.failed(let code, let message) {
            #expect(code == "not_found")
            #expect(message.contains("nobody/nothing-here"))
            #expect(HubError.failed(code: code, message: message).localizedDescription == message)
        }
    }

    @Test func anExitWithoutAnErrorEventIsExited() async throws {
        // A usage error: argparse exits 2 with its message on stderr, and no event.
        let run = try await client().start(["no-such-command"])
        do {
            _ = try await events(of: run)
            Issue.record("a usage error should fail the run")
        } catch HubError.exited(let status, let logTail) {
            #expect(status == 2)
            #expect(logTail.contains { $0.contains("invalid choice") })
        }
    }

    /// A helper killed mid-install without the app asking (a crash, SIGKILL, jetsam) never runs its own cleanup, so
    /// its `hf` would keep downloading in its process group, unseen and holding the install lock. The app stops it.
    @Test func aKilledInstallHelperTakesItsHfWithIt() async throws {
        let hub = try TestSupport.makeFakeHub(chunk: 4096, delay: 0.1)  // about 15 s for the shards
        let models = try TestSupport.temporaryDirectory()
        let staging = models.appending(path: ".installing-\(TestSupport.FakeHub.name)")
        let install = try await installer(hub).install(
            repo: TestSupport.FakeHub.repo, sha: TestSupport.FakeHub.sha, modelsDir: models, name: nil, include: [],
            exclude: [])
        defer {
            // A safety net if the app didn't: while the lock is held the group exists, so its number can't belong to
            // anything else.
            if lockHeld(in: staging) { killpg(install.pid, SIGKILL) }
        }
        var killed = false
        do {
            _ = try await events(of: install) { event in
                if case .progress = event, !killed {
                    killed = true
                    kill(install.pid, SIGKILL)
                }
            }
            Issue.record("a killed helper should fail the run")
        } catch HubError.exited(let status, _) {
            #expect(status == -SIGKILL)
            #expect(HubError.exited(status, logTail: []).localizedDescription.contains("signal 9"))
        }
        #expect(killed)
        #expect(await TestSupport.eventually(within: .seconds(5)) { !lockHeld(in: staging) }, "its hf stopped with it")
        #expect(FileManager.default.fileExists(atPath: staging.appending(path: ".qwartz-install.json").path), "the folder stays for Resume")
    }

    @Test func parseSendsTheTextOnStdin() async throws {
        let text = "hf download a/b --token=hf_" + String(repeating: "x", count: 34)
        let client = try client()
        let pasted = try await client.parse(text)
        #expect(pasted.repo == "a/b" && pasted.revision == nil && pasted.include.isEmpty && pasted.exclude.isEmpty)
        #expect(pasted.ignored == ["--token=***"])

        // The helper's argv holds no part of the text. (argparse would also refuse any extra word with exit 2.)
        let run = try await client.start(["parse"], input: Data(text.utf8))
        #expect(run.arguments.last == "parse")
        #expect(!run.arguments.contains { $0.contains("hf_") || $0.contains("a/b") || $0.contains("--token") })
        guard case .parsed(let again) = try await events(of: run).last else {
            Issue.record("parse should answer parsed")
            return
        }
        #expect(again == pasted)
    }

    /// A search query is argv (and goes to Hugging Face): one that may hold a token is refused before any launch.
    @Test func searchRefusesTokenTextBeforeLaunch() async throws {
        let worker = try TestSupport.makeRecordingWorker()
        var configuration = try TestSupport.hubConfiguration()
        configuration.workerDirectory = worker.directory
        let client = HubClient(configuration: configuration)
        let token = "hf_" + String(repeating: "x", count: 34)
        for query in [
            token, "hf download a/b --token \(token)", "qwen --token=abc", "qwen --token", "HF_TOKEN=abc qwen",
            "hugging_face_hub_token=abc",
        ] {
            #expect(HubClient.mayHoldToken(query), "\(query)")
            await #expect(throws: HubError.self) {
                try await client.search(query: query, kind: "any", sort: "downloads", limit: 30)
            }
        }
        #expect(worker.launches().isEmpty, "nothing was launched")
        for query in ["qwen", "token classification", "hf_tiny", "hf-internal-testing/tiny-random", "--tokenizer", "hf_" + String(repeating: "x", count: 29)] {
            #expect(!HubClient.mayHoldToken(query), "\(query)")
        }
        _ = try await client.search(query: "qwen", kind: "any", sort: "downloads", limit: 30)
        #expect(worker.launches().count == 1 && worker.launches()[0].contains(" search --query=qwen "))
    }

    @Test func tokenReachesOnlyTheHelperEnv() async throws {
        let withToken = try await client(token: "hf_test").whoami()
        #expect(withToken.source == "settings" && withToken.user == "fixture-user")

        let without = try await client(token: nil).whoami()
        #expect(without.source != "settings")
        #expect(without.source == "none" && without.user == nil, "the test's Hugging Face home has no token file")

        // A token inherited from the app's own environment never reaches the helper.
        let inherited = try await client(
            token: nil, environment: ["HF_TOKEN": "hf_inherited", "HUGGING_FACE_HUB_TOKEN": "hf_inherited"]
        ).whoami()
        #expect(inherited.source == "none")
    }

    @Test func helperEnvironmentIsTokenClean() throws {
        let configuration = HubConfiguration(
            workerDirectory: TestSupport.workerDirectory, fixtures: nil, hfCommand: #"["/bin/hf"]"#, token: "hf_settings",
            baseEnvironment: [
                "HOME": "/Users/me", "HF_TOKEN": "hf_shell", "HUGGING_FACE_HUB_TOKEN": "hf_shell",
                "HUGGING_FACE_API": "hf_dotenv", "QWARTZ_HF_COMMAND": #"["/elsewhere/hf"]"#, "DYLD_LIBRARY_PATH": "/build",
            ])
        let environment = configuration.environment
        #expect(environment["HF_TOKEN"] == "hf_settings")
        #expect(environment["HUGGING_FACE_HUB_TOKEN"] == nil && environment["HUGGING_FACE_API"] == nil)
        #expect(environment["QWARTZ_HF_COMMAND"] == #"["/bin/hf"]"#)
        #expect(environment["DYLD_LIBRARY_PATH"] == nil && environment["HOME"] == "/Users/me")

        var plain = configuration
        plain.token = nil
        plain.hfCommand = nil
        #expect(plain.environment["HF_TOKEN"] == nil && plain.environment["QWARTZ_HF_COMMAND"] == nil)
    }

    @Test func aMissingEnvironmentIsReportedBeforeLaunch() async throws {
        let client = HubClient(
            configuration: HubConfiguration(
                workerDirectory: try TestSupport.temporaryDirectory(), fixtures: nil, hfCommand: nil, token: nil,
                baseEnvironment: [:]))
        do {
            _ = try await client.start(["whoami"])
            Issue.record("start should fail without a venv")
        } catch HubError.launchFailed(let why) {
            #expect(why.contains("uv sync"))
        }
    }

    // MARK: A helper from another version

    /// A worker folder whose `qwartz.hub` is `Fixtures/stub_hub.py`, run by the venv's interpreter (standard
    /// library only). It answers in lines this app can't read, as a helper from another version might.
    private func stubClient() throws -> HubClient {
        let folder = try TestSupport.temporaryDirectory()
        let package = folder.appending(path: "qwartz", directoryHint: .isDirectory)
        let bin = folder.appending(path: ".venv/bin", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: package, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)
        try Data().write(to: package.appending(path: "__init__.py"))
        try FileManager.default.copyItem(
            at: TestSupport.repoRoot.appending(path: "app/QwartzTests/Fixtures/stub_hub.py"),
            to: package.appending(path: "hub.py"))
        try FileManager.default.createSymbolicLink(
            at: bin.appending(path: "python"), withDestinationURL: TestSupport.workerDirectory.appending(path: ".venv/bin/python"))
        return HubClient(
            configuration: HubConfiguration(
                workerDirectory: folder, fixtures: nil, hfCommand: nil, token: nil,
                baseEnvironment: ProcessInfo.processInfo.environment))
    }

    @Test func anUnreadableLineFailsTheRun() async throws {
        let client = try stubClient()
        do {
            _ = try await client.scan(modelsDir: try TestSupport.temporaryDirectory())
            Issue.record("an unreadable scan should fail")
        } catch HubError.unreadableReply(let event, let detail) {
            #expect(event == "scan")
            #expect(detail.hasPrefix("installed: "), "where in the line: \(detail)")
            let message = HubError.unreadableReply(event: event, detail: detail).localizedDescription
            #expect(message.contains("\"scan\"") && message.contains("uv sync") && !message.contains("Try again"))
        }

        // A line that isn't JSON fails the run too, even though a valid answer follows it.
        do {
            _ = try await client.search(query: "x", kind: "any", sort: "downloads", limit: 1)
            Issue.record("a search with an unreadable line should fail")
        } catch HubError.unreadableReply(let event, let detail) {
            #expect(event == nil && detail.contains("JSON"))
            #expect(HubError.unreadableReply(event: nil, detail: detail).localizedDescription.contains("a line from"))
        }

        // An install's last line can't be read: the run fails, rather than ending as a cancel would.
        let run = try await client.install(
            repo: "a/b", sha: String(repeating: "0", count: 40), modelsDir: try TestSupport.temporaryDirectory())
        var seen: [HubEvent] = []
        do {
            for try await event in run.events { seen.append(event) }
            Issue.record("an unreadable installed line should fail the run")
        } catch HubError.unreadableReply(let event, let detail) {
            #expect(event == "installed" && detail == "bytes is missing")
        }
        #expect(seen == [.progress(done: 1, total: 2, bytesPerSecond: 0)])
        #expect(run.logTail().contains { $0.hasPrefix("[qwartz] unreadable hub helper line: ") && $0.contains(#""installed""#) })

        // The helper's own error still wins: it says what went wrong.
        await #expect(throws: HubError.failed(code: "network", message: "Hugging Face couldn't be reached.")) {
            try await client.whoami()
        }
    }

    @Test func onlyEventsThisAppDoesntKnowIsNoReply() async throws {
        do {
            _ = try await stubClient().parse("a/b")
            Issue.record("parse without a parsed event should fail")
        } catch HubError.noReply(let logTail) {
            #expect(logTail.contains { $0.contains("parsed_v2") }, "the tail names the event")
            let message = HubError.noReply(logTail: logTail).localizedDescription
            #expect(message.contains("parsed_v2") && message.contains("uv sync"))
        }
    }

    // MARK: Decoding

    private func decode(_ json: String) throws -> HubEvent { try HubEvent.decode(Data(json.utf8)) }

    @Test func gatedIsAStringOrNull() throws {
        let classification = #"{"kind":"check","reason":null,"notes":[],"base":null,"bits":null,"builtin":null}"#
        let result = try decode(
            #"{"event":"result","repo":"org/gated","downloads":3,"likes":null,"last_modified":null,"library":"mlx","#
                + #""pipeline_tag":null,"gated":"manual","params":null,"bytes":null,"fit":null,"classification":"#
                + classification + "}")
        guard case .result(let hit) = result else {
            Issue.record("expected a result, got \(result)")
            return
        }
        #expect(hit.gated == "manual" && hit.downloads == 3 && hit.classification.kind == "check")

        let inspection = try decode(
            #"{"event":"inspection","repo":"org/gated","sha":"0123456789abcdef0123456789abcdef01234567","#
                + #""classification":"# + classification + #","files":[{"path":"config.json","size":12}],"#
                + #""total_bytes":12,"folder_name":"gated","fit":null,"license":null,"gated":"auto","command":"hf download org/gated"}"#)
        guard case .inspection(let inspected) = inspection else {
            Issue.record("expected an inspection, got \(inspection)")
            return
        }
        #expect(inspected.gated == "auto" && inspected.fit == nil && inspected.files == [HubFile(path: "config.json", size: 12)])
    }

    @Test func installEventsDecode() throws {
        #expect(
            try decode(#"{"event":"progress","done":104857600,"total":2152083759,"bytes_per_s":38200000.0}"#)
                == .progress(done: 104_857_600, total: 2_152_083_759, bytesPerSecond: 38_200_000))
        #expect(
            try decode(#"{"event":"installed","path":"/m/phi","name":"phi","bytes":2152083759}"#)
                == .installed(path: "/m/phi", name: "phi", bytes: 2_152_083_759))
        #expect(try decode(#"{"event":"paused","done":2387626,"total":2152083759}"#) == .paused(done: 2_387_626, total: 2_152_083_759))
        #expect(try decode(#"{"event":"done","count":4}"#) == .done(count: 4))
        #expect(
            try decode(#"{"event":"error","code":"gated","message":"Access denied."}"#)
                == .error(code: "gated", message: "Access denied."))
        #expect(try decode(#"{"event":"something_new","x":1}"#) == .unknown("something_new"))
        #expect(throws: (any Error).self) { try decode(#"{"event":"progress","done":"lots"}"#) }
    }
}
