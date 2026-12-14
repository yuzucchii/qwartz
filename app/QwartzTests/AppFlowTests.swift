import CoreGraphics
import Foundation
import Testing

@testable import Qwartz

/// The app model and job queue driving a fake worker, as the Generate screen does.
@MainActor
@Suite(.timeLimit(.minutes(2)))
struct AppFlowTests {
    /// `chatStepDelay` sets the fake chat engine's pause per word (and per load and unload); `imageStepDelay` the fake
    /// image engine's pause per step (a quarter of it per download chunk).
    private func makeApp(models: URL? = nil, chatStepDelay: Double? = nil, imageStepDelay: Double? = nil) throws -> (AppModel, URL) {
        let output = try TestSupport.temporaryDirectory()
        let modelsFolder = try models ?? TestSupport.temporaryDirectory()
        let defaults = try TestSupport.defaults()
        var environment = [
            "QWARTZ_WORKER_DIR": TestSupport.workerDirectory.path,
            "QWARTZ_ENGINE": "fake",
            "QWARTZ_NO_AUTOSTART": "1",
            "QWARTZ_LOG_FILE": output.appending(path: "worker.log").path,
            "QWARTZ_CHAT_LOG_FILE": output.appending(path: "chat-worker.log").path,
            "QWARTZ_MODELS_DIR": modelsFolder.path,
        ]
        environment["QWARTZ_FAKE_CHAT_DELAY"] = chatStepDelay.map { String($0) }
        environment["QWARTZ_FAKE_IMAGE_DELAY"] = imageStepDelay.map { String($0) }
        let settings = AppSettings(defaults: defaults, environment: environment, tokenStore: MemoryTokenStore())
        settings.outputFolderPath = output.path
        settings.lowRam = true
        return (AppModel(settings: settings), output)
    }

    private func jobs(_ app: AppModel, count: Int = 1, steps: Int? = nil) throws -> [JobQueue.Job] {
        let model = try #require(app.model("z-image-turbo"))
        app.generate.prompt = "a lighthouse at dusk"
        app.generate.batchCount = count
        app.generate.stepsOverride = steps
        app.generate.useCustomSize = true
        app.generate.customWidth = 256
        app.generate.customHeight = 256
        return app.generate.makeJobs(model: model, lowRam: app.settings.lowRam, outputFolder: app.settings.outputFolder)
    }

    @Test func customModelsFolderIsListed() async throws {
        let models = try TestSupport.temporaryDirectory()
        try TestSupport.makeModelFolder(in: models, name: "qwen-image-2.1-mine")
        try TestSupport.makeModelFolder(in: models, name: "mystery")
        let (app, _) = try makeApp(models: models)
        #expect(app.settings.customModelsFolder.path == models.path)
        await app.startWorker()
        #expect(app.model("custom:qwen-image-2.1-mine")?.isCustom == true)
        #expect(app.model("custom:qwen-image-2.1-mine")?.base == "qwen-image-2.1")
        #expect(app.unusableModels.map(\.name) == ["mystery"])
        #expect(app.ready?.modelsDir == models.path)
        await app.stopWorker()
    }

    /// Models → Download for a built-in image model: the image worker's `download` waits its turn in the queue,
    /// starting the worker if needed, and leaves nothing loaded and no image.
    @Test func aBuiltinImageDownloadRunsThroughTheQueue() async throws {
        let (app, _) = try makeApp()
        app.library.downloadBuiltinImage("z-image-turbo")
        #expect(await TestSupport.eventually { app.model("z-image-turbo")?.defaultCheckpoint?.cached == true })
        #expect(await TestSupport.eventually { !app.queue.isWorking })
        #expect(app.loaded == nil && app.queue.results.isEmpty && app.queue.message == nil)
        #expect(app.history.items().isEmpty)

        // A key the worker doesn't know says so.
        app.library.downloadBuiltinImage("no-such-model")
        #expect(await TestSupport.eventually { app.queue.message?.contains("no-such-model") == true })
        #expect(!app.queue.isWorking)
        await app.stopWorker()
    }

    @Test func anEditJobRunsThroughTheQueue() async throws {
        let (app, output) = try makeApp()
        await app.startWorker()
        let model = try #require(app.model("qwen-image-2.1-turbo"))
        let reference = output.appending(path: "reference.png")
        try TestSupport.writePNG(width: 300, height: 200, to: reference)
        let params = EditParams(
            prompt: "make it green", negativePrompt: nil, seed: 7, steps: 2, guidance: nil, references: [reference.path],
            maskPath: nil, autoMask: nil, strength: 0.6, outputResolution: 256, width: nil, height: nil,
            outputPath: output.appending(path: "edit/out.png").path)
        app.queue.enqueue([JobQueue.Job(model: model, lowRam: true, work: .edit(params))])
        #expect(await TestSupport.eventually { app.queue.results.count == 1 && !app.queue.isWorking })
        let result = try #require(app.queue.results.first)
        #expect(FileManager.default.fileExists(atPath: result.url.path))
        #expect(result.job.isEdit && result.job.prompt == "make it green" && result.job.seed == 7)
        #expect(result.width.map { $0 % 32 == 0 } == true)
        #expect(app.loaded?.key == "qwen-image-2.1-turbo")
        await app.stopWorker()
    }

    @Test func heicReferencesAndInitImagesReachTheWorkerAsPNG() async throws {
        let (app, output) = try makeApp()
        await app.startWorker()
        let converted = output.appending(path: "converted")
        app.queue.convertedFolder = converted
        let photo = output.appending(path: "IMG_0001.HEIC")
        try TestSupport.writeImage(width: 300, height: 200, to: photo, type: .heic, orientation: 6)
        let model = try #require(app.model("qwen-image-2.1-turbo"))
        let params = EditParams(
            prompt: "make it green", negativePrompt: nil, seed: 7, steps: 2, guidance: nil, references: [photo.path],
            maskPath: nil, autoMask: nil, strength: 0.6, outputResolution: 256, width: nil, height: nil,
            outputPath: output.appending(path: "edit/out.png").path)
        app.queue.enqueue([JobQueue.Job(model: model, lowRam: true, work: .edit(params))])
        #expect(await TestSupport.eventually { !app.queue.isWorking })
        #expect(app.queue.message == nil)
        let result = try #require(app.queue.results.first)
        #expect(result.job.editParams?.references == [photo.path], "History keeps the original photo")
        let size = try #require(result.width.flatMap { w in result.height.map { (w, $0) } })
        #expect(size.0 < size.1, "the photo is upright (EXIF orientation 6), so the output is portrait")

        let generate = try jobs(app, steps: 2)
        app.queue.enqueue(generate.map { job in
            var job = job
            if case .generate(var p) = job.work { p.initImage = photo.path; job.work = .generate(p) }
            return job
        })
        #expect(await TestSupport.eventually { app.queue.results.count == 2 && !app.queue.isWorking })
        #expect(app.queue.message == nil)
        #expect(try FileManager.default.contentsOfDirectory(atPath: converted.path).count == 1, "one copy, reused")
        await app.stopWorker()
    }

    @Test func editsThatDontFinishLeaveNoMask() async throws {
        let (app, output) = try makeApp()
        await app.startWorker()
        let model = try #require(app.model("qwen-image-2.1-turbo"))
        let photo = output.appending(path: "photo.png")
        try TestSupport.writePNG(width: 256, height: 256, to: photo)
        app.edit.add([photo])
        app.edit.prompt = "make it green"
        app.edit.outputResolution = 512
        app.edit.stepsOverride = 200
        app.edit.batchCount = 2
        app.edit.beginStroke(at: CGPoint(x: 0.4, y: 0.4))
        app.edit.extendStroke(to: CGPoint(x: 0.6, y: 0.6))
        let cancelled = try app.edit.makeJobs(model: model, lowRam: true, outputFolder: app.settings.outputFolder)
        let cancelledMasks = cancelled.compactMap { $0.editParams?.maskPath }
        #expect(cancelledMasks.count == 2 && cancelledMasks.allSatisfy { FileManager.default.fileExists(atPath: $0) })
        app.queue.enqueue(cancelled)
        #expect(await TestSupport.eventually { if case .step = app.queue.running?.phase { true } else { false } })
        app.queue.cancelAll()
        #expect(await TestSupport.eventually { !app.queue.isWorking })
        #expect(cancelledMasks.allSatisfy { !FileManager.default.fileExists(atPath: $0) }, "cancelled and dropped jobs")

        app.edit.stepsOverride = 2
        app.edit.batchCount = 1
        let failing = try app.edit.makeJobs(model: model, lowRam: true, outputFolder: app.settings.outputFolder)
        let failingMask = try #require(failing.first?.editParams?.maskPath)
        try FileManager.default.removeItem(at: photo)
        app.queue.enqueue(failing)
        #expect(await TestSupport.eventually { !app.queue.isWorking })
        #expect(app.queue.message != nil)
        #expect(!FileManager.default.fileExists(atPath: failingMask), "a failed job")
        await app.stopWorker()
    }

    @Test func cancellingWhileAnUnloadRunsDoesntLoad() async throws {
        let (app, _) = try makeApp()
        await app.startWorker()
        app.queue.enqueue(try jobs(app, steps: 2))
        #expect(await TestSupport.eventually { app.queue.results.count == 1 && !app.queue.isWorking })
        let unloading = Task { await app.unloadIfIdle(now: .now.addingTimeInterval(11 * 60)) }
        await Task.yield()
        app.queue.enqueue(try jobs(app, steps: 2))
        // The job waits for the unload; cancel it there.
        for _ in 0..<10_000 {
            if case .loadingModel = app.queue.running?.phase { break }
            await Task.yield()
        }
        app.queue.cancelCurrent()
        _ = await unloading.value
        #expect(await TestSupport.eventually { !app.queue.isWorking })
        #expect(app.loaded == nil, "a cancelled job doesn't load the model it was waiting for")
        #expect(app.queue.results.count == 1 && app.queue.message == nil)
        await app.stopWorker()
    }

    @Test func unloadWaitsForTheQueue() async throws {
        let (app, _) = try makeApp()
        await app.startWorker()
        app.queue.enqueue(try jobs(app, steps: 2))
        #expect(await TestSupport.eventually { app.queue.results.count == 1 && !app.queue.isWorking })
        app.queue.enqueue(try jobs(app, steps: 2))
        await app.unload()  // Unload Model while a job is queued, before it reaches the worker
        #expect(app.loaded != nil, "Unload is refused while jobs are queued or running")
        #expect(await TestSupport.eventually { app.queue.results.count == 2 && !app.queue.isWorking })
        #expect(app.queue.message == nil)
        await app.stopWorker()
    }

    @Test func aCancelledDuplicateKeepsTheFinishedImagesMask() async throws {
        let (app, output) = try makeApp()
        await app.startWorker()
        let model = try #require(app.model("qwen-image-2.1-turbo"))
        let photo = output.appending(path: "photo.png")
        try TestSupport.writePNG(width: 256, height: 256, to: photo)
        app.edit.add([photo])
        app.edit.prompt = "make it green"
        app.edit.outputResolution = 512
        app.edit.stepsOverride = 200
        app.edit.beginStroke(at: CGPoint(x: 0.5, y: 0.5))
        let job = try #require(try app.edit.makeJobs(model: model, lowRam: true, outputFolder: app.settings.outputFolder).first)
        let mask = try #require(job.editParams?.maskPath)
        // An image already finished under the same name (same second, same fixed seed) owns this mask.
        try TestSupport.writePNG(width: 32, height: 32, to: URL(filePath: job.outputPath))
        app.queue.enqueue([job])
        #expect(await TestSupport.eventually { if case .step = app.queue.running?.phase { true } else { false } })
        app.queue.cancelAll()
        #expect(await TestSupport.eventually { !app.queue.isWorking })
        #expect(FileManager.default.fileExists(atPath: mask), "the finished image's mask stays")
        await app.stopWorker()
    }

    @Test func aDuplicateQueuedInTheSameSecondGetsItsOwnName() async throws {
        let (app, _) = try makeApp()
        await app.startWorker()
        let model = try #require(app.model("z-image-turbo"))
        app.generate.prompt = "a lighthouse"
        app.generate.seedMode = .fixed
        app.generate.fixedSeed = 7
        app.generate.stepsOverride = 200
        let now = Date.now
        let first = app.generate.makeJobs(model: model, lowRam: true, outputFolder: app.settings.outputFolder, now: now)
        app.queue.enqueue(first)
        #expect(await TestSupport.eventually { if case .step = app.queue.running?.phase { true } else { false } })
        // Generate pressed again within the same second (Reuse Settings fixes the seed): the running job hasn't
        // written its file yet, so only the queue knows the name is taken.
        let second = app.generate.makeJobs(
            model: model, lowRam: true, outputFolder: app.settings.outputFolder, now: now, taken: app.queue.outputPaths)
        #expect(second.first?.outputPath != first.first?.outputPath)
        app.queue.cancelAll()
        #expect(await TestSupport.eventually { !app.queue.isWorking })
        await app.stopWorker()
    }

    @Test func useAsReferenceSwitchesToEdit() throws {
        let (app, output) = try makeApp()
        let older = output.appending(path: "older.png")
        let result = output.appending(path: "result.png")
        try TestSupport.writePNG(width: 64, height: 64, to: older)
        try TestSupport.writePNG(width: 64, height: 64, to: result)
        app.edit.add([older])
        app.edit.beginStroke(at: CGPoint(x: 0.5, y: 0.5))
        app.useAsReference(result)
        #expect(app.section == .edit)
        #expect(app.edit.references == [result, older])
        #expect(!app.edit.hasMask)
    }

    @Test func aBatchLoadsTheModelOnceAndWritesEveryImage() async throws {
        let (app, output) = try makeApp()
        await app.startWorker()
        #expect(app.workerState == .idle && app.launchProblem == nil)
        #expect(app.model("z-image-turbo")?.defaultCheckpoint?.cached == false)

        app.queue.enqueue(try jobs(app, count: 3))
        #expect(await TestSupport.eventually { app.queue.results.count == 3 && !app.queue.isWorking })
        #expect(app.queue.results.allSatisfy { $0.url.path.hasPrefix(output.path) && FileManager.default.fileExists(atPath: $0.url.path) })
        #expect(app.queue.results.allSatisfy { $0.image != nil })
        #expect(app.loaded == AppModel.LoadedModel(key: "z-image-turbo", checkpoint: "mflux-community/z-image-turbo-mflux-q4", bits: 4, lowRam: true))
        #expect(app.model("z-image-turbo")?.defaultCheckpoint?.cached == true, "the models list is refreshed after a download")
        #expect(app.queue.message == nil)
        await app.stopWorker()
        #expect(app.workerState == .stopped)
    }

    @Test func cancelStopsTheJobButKeepsTheModel() async throws {
        let (app, _) = try makeApp()
        await app.startWorker()
        app.queue.enqueue(try jobs(app, steps: 200))
        #expect(await TestSupport.eventually { if case .step = app.queue.running?.phase { true } else { false } })
        app.queue.cancelCurrent()
        #expect(await TestSupport.eventually { !app.queue.isWorking })
        #expect(app.queue.results.isEmpty && app.queue.message == nil)
        #expect(app.loaded?.key == "z-image-turbo")
        await app.stopWorker()
    }

    @Test func idleUnloadFreesTheModel() async throws {
        let (app, _) = try makeApp()
        await app.startWorker()
        app.queue.enqueue(try jobs(app, steps: 2))
        #expect(await TestSupport.eventually { app.queue.results.count == 1 && !app.queue.isWorking })
        #expect(app.loaded != nil && app.settings.idleUnloadMinutes == 10)
        #expect(await app.unloadIfIdle(now: .now.addingTimeInterval(5 * 60)) == false, "not idle long enough")
        #expect(await app.unloadIfIdle(now: .now.addingTimeInterval(11 * 60)))
        #expect(app.loaded == nil && app.statusNote?.contains("idle") == true)
        #expect(await app.unloadIfIdle(now: .now.addingTimeInterval(30 * 60)) == false, "nothing left to unload")
        app.queue.enqueue(try jobs(app, steps: 2))
        #expect(await TestSupport.eventually { app.queue.results.count == 2 && !app.queue.isWorking })
        #expect(app.loaded != nil && app.statusNote == nil, "the next job reloads and clears the note")
        await app.stopWorker()
    }

    @Test func idleUnloadRespectsNeverAndBusy() async throws {
        let (app, _) = try makeApp()
        await app.startWorker()
        app.queue.enqueue(try jobs(app, steps: 2))
        #expect(await TestSupport.eventually { !app.queue.isWorking && app.loaded != nil })
        app.settings.idleUnloadMinutes = 0
        #expect(await app.unloadIfIdle(now: .now.addingTimeInterval(3600)) == false, "0 means never")
        app.settings.idleUnloadMinutes = 10
        app.queue.enqueue(try jobs(app, count: 2, steps: 200))
        #expect(await TestSupport.eventually { if case .step = app.queue.running?.phase { true } else { false } })
        #expect(await app.unloadIfIdle(now: .now.addingTimeInterval(3600)) == false, "a job is running")
        #expect(app.loaded != nil)
        app.queue.cancelAll()
        app.queue.cancelCurrent()
        #expect(await TestSupport.eventually { !app.queue.isWorking })
        await app.stopWorker()
    }

    @Test func aJobQueuedDuringAnUnloadStillRuns() async throws {
        let (app, _) = try makeApp()
        await app.startWorker()
        app.queue.enqueue(try jobs(app, steps: 2))
        #expect(await TestSupport.eventually { app.queue.results.count == 1 && !app.queue.isWorking })
        let unloading = Task { await app.unloadIfIdle(now: .now.addingTimeInterval(11 * 60)) }
        await Task.yield()
        app.queue.enqueue(try jobs(app, steps: 2))
        _ = await unloading.value
        #expect(await TestSupport.eventually { app.queue.results.count == 2 && !app.queue.isWorking })
        #expect(app.queue.message == nil)
        await app.stopWorker()
    }

    @Test func aCrashIsReportedAndARestartRecovers() async throws {
        let (app, _) = try makeApp()
        await app.startWorker()
        app.queue.enqueue(try jobs(app, count: 2, steps: 200))
        #expect(await TestSupport.eventually { if case .step = app.queue.running?.phase { true } else { false } })
        await app.simulateCrash()
        #expect(await TestSupport.eventually { app.isCrashed && !app.queue.isWorking })
        guard case .crashed(let exit) = app.workerState else { Issue.record("not crashed"); return }
        #expect(exit.summary.contains("SIGKILL"))
        let message = try #require(app.queue.message)
        #expect(message.contains("SIGKILL") && message.contains("1 queued job was dropped"))
        #expect(app.loaded == nil && app.queue.results.isEmpty)

        await app.restartWorker()
        #expect(app.workerState == .idle && !app.isCrashed)
        #expect(app.queue.message == nil, "a fresh worker clears the note about the old one")
        app.queue.enqueue(try jobs(app, steps: 2))
        #expect(await TestSupport.eventually { app.queue.results.count == 1 && !app.queue.isWorking })
        #expect(app.loaded?.key == "z-image-turbo", "the model is loaded again after the restart")
        await app.stopWorker()
    }

    /// The image worker reads the Settings token only at launch (spec H): after Save Token or Clear Token while it
    /// runs, Settings asks for a restart, until the worker's token is the saved one again.
    @Test func aTokenChangeAsksForAWorkerRestart() async throws {
        let output = try TestSupport.temporaryDirectory()
        let settings = try TestSupport.hubSettings(
            models: try TestSupport.temporaryDirectory(),
            extra: [
                "QWARTZ_ENGINE": "fake", "QWARTZ_LOG_FILE": output.appending(path: "worker.log").path,
                "QWARTZ_CHAT_LOG_FILE": output.appending(path: "chat-worker.log").path,
            ])
        let app = AppModel(settings: settings)
        try await app.library.saveToken("hf_first")
        #expect(!app.workerTokenOutdated, "no worker runs yet")

        await app.startWorker()
        #expect(app.workerState.isRunning && app.client?.configuration.token == "hf_first")
        #expect(!app.workerTokenOutdated)
        try await app.library.saveToken("hf_second")
        #expect(app.workerTokenOutdated)
        try await app.library.saveToken("hf_first")
        #expect(!app.workerTokenOutdated, "the worker's own token again")
        try await app.library.saveToken(nil)
        #expect(app.workerTokenOutdated, "a cleared token too")

        await app.restartWorker()
        #expect(app.workerState.isRunning && app.client?.configuration.token == nil)
        #expect(!app.workerTokenOutdated)
        try await app.library.saveToken("hf_third")
        await app.stopWorker()
        #expect(!app.workerTokenOutdated, "a stopped worker starts with the saved token")
    }

    @Test func aMissingWorkerFolderIsExplained() async throws {
        let defaults = try TestSupport.defaults()
        let settings = AppSettings(defaults: defaults, environment: ["QWARTZ_WORKER_DIR": "/nonexistent/worker", "QWARTZ_NO_AUTOSTART": "1"])
        let app = AppModel(settings: settings)
        await app.startWorker()
        #expect(app.launchProblem?.contains("/nonexistent/worker") == true)
        #expect(app.workerState == .stopped && app.client == nil)
    }

    // MARK: Chat and images share one GPU (spec E)

    private static let big = TestSupport.ChatFolder.big
    private static let small = TestSupport.ChatFolder.small

    /// An app whose models folder holds the built-in chat model `chat` (fake image and chat workers).
    private func makeChatApp(
        _ chat: String = big, chatStepDelay: Double? = nil, imageStepDelay: Double? = nil
    ) throws -> (AppModel, URL, ChatModelInfo) {
        let models = try TestSupport.temporaryDirectory()
        let folder = try TestSupport.makeChatModelFolder(in: models, key: chat)
        let (app, output) = try makeApp(models: models, chatStepDelay: chatStepDelay, imageStepDelay: imageStepDelay)
        return (app, output, TestSupport.chatModel(chat, path: folder))
    }

    private func job(_ app: AppModel, model key: String, steps: Int, name: String, output: URL) throws -> JobQueue.Job {
        let model = try #require(app.model(key))
        let params = TestSupport.generate(into: output, name: name, steps: steps, width: 256, height: 256)
        return JobQueue.Job(model: model, lowRam: true, work: .generate(params))
    }

    private func stopBoth(_ app: AppModel) async {
        await app.stopChatWorker()
        await app.stopWorker()
    }

    /// "Free it" (the default): before an image job runs, the chat worker unloads its model and the app waits for
    /// `unloaded`, so the chat model is gone before the job's first step. The next message loads it again.
    @Test func imageJobUnloadsTheChatModelFirst() async throws {
        let (app, _, chat) = try makeChatApp()
        #expect(app.settings.chatMemoryRule == .free)
        await app.startWorker()
        try await app.ensureChatLoaded(chat)
        #expect(await TestSupport.eventually { app.chatWorkerState == .idle } && app.chatReady?.role == "chat")
        #expect(app.chatLoaded == AppModel.ChatLoaded(
            key: chat.key, label: chat.label, path: try #require(chat.path), bits: 4, contextLimit: 32768, residentGb: 6.1))

        app.queue.enqueue(try jobs(app, steps: 30))
        let atFirstStep = await TestSupport.eventuallyValue { () -> AppModel.ChatLoaded?? in
            if case .step = app.queue.running?.phase { return .some(app.chatLoaded) }
            return nil
        }
        #expect(try #require(atFirstStep, "the job never reached a step") == nil, "the chat model was still loaded")
        #expect(await TestSupport.eventually { app.queue.results.count == 1 && !app.queue.isWorking })
        #expect(app.queue.message == nil && app.arbiter.holder == nil)
        #expect(app.chatLoaded == nil && app.chatWorkerState.isRunning, "the chat worker stays up without its model")
        #expect(await TestSupport.eventually { app.chatStats != nil && app.chatStats?.model == nil })
        #expect(app.chatStatusNote == "Unloaded DeepSeek-V4 Qwen3.5 9B while images generate.")

        try await app.ensureChatLoaded(chat)
        #expect(app.chatLoaded?.key == chat.key && app.chatStatusNote == nil)
        await stopBoth(app)
        #expect(app.chatWorkerState == .stopped && app.chatClient == nil && app.chatLoaded == nil)
    }

    /// "Keep it when both fit": Z-Image's peak plus Phi stays within the budget, so Phi stays loaded through the job.
    /// Qwen-Image's peak (15 GB) doesn't fit beside it, so the rule frees Phi then.
    @Test func keepWhenFitsKeepsChatForZImage() async throws {
        let (app, output, chat) = try makeChatApp(Self.small)
        app.settings.chatMemoryRule = .keepWhenFits
        await app.startWorker()
        try await app.ensureChatLoaded(chat)
        app.queue.enqueue([try job(app, model: "z-image-turbo", steps: 2, name: "z.png", output: output)])
        #expect(await TestSupport.eventually { app.queue.results.count == 1 && !app.queue.isWorking })
        #expect(app.chatLoaded?.key == Self.small && app.chatStatusNote == nil, "6.6 + 3.7 GB fit in \(app.budgetGB) GB")
        #expect(app.chatStats?.model == Self.small)

        app.queue.enqueue([try job(app, model: "qwen-image-2.1-turbo", steps: 2, name: "q.png", output: output)])
        #expect(await TestSupport.eventually { app.queue.results.count == 2 && !app.queue.isWorking })
        #expect(app.chatLoaded == nil, "15 + 3.7 GB don't fit in \(app.budgetGB) GB")
        #expect(app.queue.message == nil)
        await stopBoth(app)
    }

    /// A chat holding the lease makes room for its model: Qwen-Image (10 GB resident) is unloaded even though image
    /// jobs are queued (they can't start until the chat releases the lease), and the status bar says why. Z-Image
    /// (2.3 GB) fits beside the chat model and stays.
    @Test func chatLoadUnloadsQwenWhileJobsQueued() async throws {
        let (app, output, chat) = try makeChatApp()
        await app.startWorker()
        app.queue.enqueue([try job(app, model: "z-image-turbo", steps: 2, name: "z.png", output: output)])
        #expect(await TestSupport.eventually { app.queue.results.count == 1 && !app.queue.isWorking })
        let turn = UUID()
        var lease = try await app.arbiter.acquire(.chat(turn))
        await app.prepareForChat(chat)
        #expect(app.loaded?.key == "z-image-turbo" && app.statusNote == nil, "2.3 + 6.1 GB fit in \(app.budgetGB) GB")
        lease.release()

        let qwen = try #require(app.model("qwen-image-2.1-turbo"))
        #expect(qwen.residentGb == 10)
        app.queue.enqueue([try job(app, model: qwen.key, steps: 2, name: "q1.png", output: output)])
        #expect(await TestSupport.eventually { app.queue.results.count == 2 && !app.queue.isWorking })
        #expect(app.loaded?.key == qwen.key)
        await app.prepareForChat(chat)
        #expect(app.loaded?.key == qwen.key, "only a chat holding the lease may unload the image model")

        lease = try await app.arbiter.acquire(.chat(turn))
        app.queue.enqueue(try ["q2.png", "q3.png"].map { try job(app, model: qwen.key, steps: 2, name: $0, output: output) })
        #expect(await TestSupport.eventually { if case .waitingForChat = app.queue.running?.phase { true } else { false } })
        #expect(!app.canUnload, "Unload Model is refused while jobs are queued")
        await app.prepareForChat(chat)
        #expect(app.loaded == nil)
        #expect(app.statusNote == "Unloaded \(qwen.label) to make room for \(chat.label).")
        try await app.ensureChatLoaded(chat)
        #expect(app.chatLoaded?.key == chat.key && app.queue.results.count == 2, "no image job ran meanwhile")

        // The queued jobs go on once the chat lets go: the chat model leaves first, and Qwen loads again.
        lease.release()
        #expect(await TestSupport.eventually { app.queue.results.count == 4 && !app.queue.isWorking })
        #expect(app.loaded?.key == qwen.key && app.chatLoaded == nil && app.queue.message == nil)
        await stopBoth(app)
    }

    /// A built-in download doesn't take the lease, and the image worker keeps its model loaded through it. A chat that
    /// needs Qwen-Image's memory waits for the download to end, saying so in its status line, then unloads Qwen; the
    /// download finishes normally. Stop (cancelling the chat's task) ends the wait without unloading anything.
    @Test func chatLoadWaitsForADownloadBeforeUnloadingQwen() async throws {
        let (app, output, chat) = try makeChatApp(imageStepDelay: 0.4)  // a download takes 2 s
        await app.startWorker()
        let qwen = try #require(app.model("qwen-image-2.1-turbo"))
        app.queue.enqueue([try job(app, model: qwen.key, steps: 2, name: "q.png", output: output)])
        #expect(await TestSupport.eventually { app.queue.results.count == 1 && !app.queue.isWorking })
        #expect(app.loaded?.key == qwen.key)
        var outcomes: [String: JobQueue.Outcome] = [:]
        func download(_ key: String) throws {
            let model = try #require(app.model(key))
            #expect(model.defaultCheckpoint?.cached == false)
            app.queue.enqueue([JobQueue.Job(model: model, lowRam: true, work: .download(model: model))]) { _, outcome in
                outcomes[key] = outcome
            }
        }
        let waiting = "Waiting for the download to finish, then \(qwen.label) is unloaded to make room for \(chat.label)."

        // Stop during the wait: Qwen stays, and the note goes.
        try download("z-image-turbo")
        #expect(await TestSupport.eventually { app.workerState == .loading })
        let lease = try await app.arbiter.acquire(.chat(UUID()))
        let stopped = Task { await app.prepareForChat(chat) }
        #expect(await TestSupport.eventually { app.chatStatusNote == waiting })
        stopped.cancel()
        _ = await stopped.value
        #expect(app.loaded?.key == qwen.key && app.chatStatusNote == nil && app.statusNote == nil)
        #expect(await TestSupport.eventually { outcomes["z-image-turbo"] != nil && !app.queue.isWorking })

        // The wait runs to the end of the download, then Qwen is unloaded.
        try download("qwen-image-2.1")
        #expect(await TestSupport.eventually { app.workerState == .loading })
        let prepare = Task { await app.prepareForChat(chat) }
        #expect(await TestSupport.eventually { app.chatStatusNote == waiting })
        #expect(app.loaded?.key == qwen.key, "Qwen stays loaded while the download runs")
        _ = await prepare.value
        #expect(app.loaded == nil && app.chatStatusNote == nil)
        #expect(app.statusNote == "Unloaded \(qwen.label) to make room for \(chat.label).")
        #expect(await TestSupport.eventually { outcomes.count == 2 })
        for (key, outcome) in outcomes {
            guard case .finished = outcome else { Issue.record("\(key): \(outcome)"); continue }
        }
        #expect(app.queue.message == nil)
        try await app.ensureChatLoaded(chat)
        #expect(app.chatLoaded?.key == chat.key)
        lease.release()
        await stopBoth(app)
    }

    /// While an image job deals with the chat worker it says so, not "Starting the worker…": a kept chat model's reply
    /// still ending shows "Waiting for the chat reply to finish…", and freeing the chat model has its own phase.
    @Test func imageJobSaysWhatItWaitsForOnTheChat() async throws {
        let (app, output, chat) = try makeChatApp(Self.small, chatStepDelay: 0.5)
        app.settings.chatMemoryRule = .keepWhenFits
        await app.startWorker()
        try await app.ensureChatLoaded(chat)
        // A reply sent outside the lease (one still ending after Stop) keeps the chat worker busy, 0.5 s a word.
        let client = try #require(app.chatClient)
        let reply = try await client.send(
            .chat(ChatParams(
                model: chat.key, messages: [ChatMessagePayload(role: .user, content: "tell me a long story")], tools: nil,
                think: false, sampling: nil, maxTokens: 512, contextLimit: 4096, cacheKey: nil)))
        app.queue.enqueue([try job(app, model: "z-image-turbo", steps: 2, name: "z.png", output: output)])
        #expect(await TestSupport.eventually { if case .waitingForChat = app.queue.running?.phase { true } else { false } })
        #expect(await TestSupport.eventually { app.queue.results.count == 1 && !app.queue.isWorking })
        #expect(app.chatLoaded?.key == Self.small, "kept: Z-Image's peak and Phi fit")
        for try await _ in reply.events {}

        app.settings.chatMemoryRule = .free
        app.queue.enqueue([try job(app, model: "z-image-turbo", steps: 2, name: "z2.png", output: output)])
        #expect(await TestSupport.eventually { if case .freeingChatMemory = app.queue.running?.phase { true } else { false } })
        #expect(await TestSupport.eventually { app.queue.results.count == 2 && !app.queue.isWorking })
        #expect(app.chatLoaded == nil && app.queue.message == nil)
        await stopBoth(app)
    }

    /// The memory rule compares to a hundredth of a GB. Z-Image's 6.6 GB peak plus the big chat model's 6.1 GB fills
    /// the 12.7 GB budget exactly and fits; so does 2.4 + 10.3, whose floating-point sum lands a hair above 12.7.
    @Test func memoryFitsToAHundredthOfAGB() {
        #expect(AppModel.fits(6.6, 6.1, in: 12.7))
        #expect(AppModel.fits(2.3, 6.1, in: 12.7), "Z-Image resident beside the big chat model")
        let (small, large) = (2.4, 10.3)
        #expect(small + large > 12.7, "the floating-point sum")
        #expect(AppModel.fits(small, large, in: 12.7))
        #expect(!AppModel.fits(15, 6.1, in: 12.7), "Qwen-Image's peak beside the big chat model")
        #expect(!AppModel.fits(10, 6.1, in: 12.7), "Qwen-Image resident beside it")
        #expect(!AppModel.fits(6.6, 6.2, in: 12.7))
    }

    /// A chat worker that can't answer `unload` (here a reply sent outside the lease keeps it busy, 5 s a word) is
    /// killed when the time limit passes, and the image job runs anyway. The next message starts it again.
    @Test func unloadTimeoutKillsChatWorkerAndJobRuns() async throws {
        let (app, output, chat) = try makeChatApp(chatStepDelay: 5)
        await app.startWorker()
        try await app.ensureChatLoaded(chat)
        app.chatUnloadTimeout = .milliseconds(500)
        let client = try #require(app.chatClient)
        let pid = try #require(await client.pid)
        let reply = try await client.send(
            .chat(ChatParams(
                model: chat.key, messages: [ChatMessagePayload(role: .user, content: "tell me a long story")], tools: nil,
                think: false, sampling: nil, maxTokens: 512, contextLimit: 4096, cacheKey: nil)))

        let started = ContinuousClock.now
        app.queue.enqueue(try jobs(app, steps: 2))
        #expect(await TestSupport.eventually { app.queue.results.count == 1 && !app.queue.isWorking })
        #expect(ContinuousClock.now - started < .seconds(5), "the job waited for the chat worker's 5 s word")
        #expect(app.queue.message == nil)
        #expect(app.chatWorkerState == .stopped && app.chatClient == nil && app.chatLoaded == nil)
        #expect(app.chatStatusNote?.contains("stopped") == true)
        #expect(kill(pid, 0) != 0, "the chat worker process is gone")
        await #expect(throws: WorkerError.self) { for try await _ in reply.events {} }
        let log = try String(contentsOf: output.appending(path: "chat-worker.log"), encoding: .utf8)
        #expect(log.contains("SIGKILL"))

        _ = try await app.ensureChatWorker()
        #expect(app.chatWorkerState.isRunning && app.chatLoaded == nil, "the next message starts it again")
        await stopBoth(app)
    }

    /// A message sent during a batch runs right after the current image, not after the whole queue; the next job
    /// waits for the reply ("Waiting for the chat reply to finish"), then the batch goes on.
    @Test func aChatDuringABatchRunsAfterTheCurrentJob() async throws {
        let (app, _) = try makeApp()
        await app.startWorker()
        app.queue.enqueue(try jobs(app, count: 3, steps: 20))
        #expect(await TestSupport.eventually { if case .step = app.queue.running?.phase { true } else { false } })
        let lease = try await app.arbiter.acquire(.chat(UUID()))
        #expect(app.queue.results.count == 1, "granted when the running job ended")
        #expect(await TestSupport.eventually { if case .waitingForChat = app.queue.running?.phase { true } else { false } })
        #expect(app.queue.results.count == 1 && app.queue.pending.count == 1)
        lease.release()
        #expect(await TestSupport.eventually { app.queue.results.count == 3 && !app.queue.isWorking })
        #expect(app.queue.message == nil)
        await app.stopWorker()
    }

    /// Chat-owned jobs report each outcome once, go to History but not to Generate's results, and are cancelled by
    /// owner without touching the user's jobs. Stopping the worker drops what is queued.
    @Test func chatOwnedJobsReportOutcomesAndStayOutOfResults() async throws {
        let (app, output) = try makeApp()
        await app.startWorker()
        let owner = JobQueue.Owner.chat(UUID())
        func owned(_ jobs: [JobQueue.Job]) -> [JobQueue.Job] {
            jobs.map { job in
                var job = job
                job.owner = owner
                return job
            }
        }
        var outcomes: [UUID: [JobQueue.Outcome]] = [:]
        let record = { (id: UUID, outcome: JobQueue.Outcome) in outcomes[id, default: []].append(outcome) }

        let made = owned(try jobs(app, count: 2, steps: 2))
        app.queue.enqueue(made, completion: record)
        #expect(await TestSupport.eventually { !app.queue.isWorking })
        #expect(app.queue.results.isEmpty && app.queue.selectedResultID == nil, "Generate's strip is the user's")
        #expect(app.history.items().count == 2)
        for job in made {
            guard case .finished(_, let url) = outcomes[job.id]?.first else { Issue.record("\(outcomes[job.id] ?? [])"); continue }
            #expect(outcomes[job.id]?.count == 1 && url.path == job.outputPath && FileManager.default.fileExists(atPath: url.path))
        }

        // Cancel by owner: the running and queued chat jobs end, the user's job runs.
        let running = owned(try jobs(app, steps: 200))
        let queued = owned([try job(app, model: "z-image-turbo", steps: 2, name: "queued.png", output: output)])
        app.queue.enqueue(running + queued, completion: record)
        app.queue.enqueue(try jobs(app, steps: 2))
        #expect(await TestSupport.eventually { if case .step = app.queue.running?.phase { true } else { false } })
        app.queue.cancel(owner: owner)
        #expect(await TestSupport.eventually { !app.queue.isWorking })
        #expect(outcomes[running[0].id] == [.cancelled] && outcomes[queued[0].id] == [.cancelled])
        #expect(app.queue.results.count == 1 && app.queue.message == nil, "the user's job ran")

        // Stopping the worker drops the queued jobs, chat-owned ones included.
        let long = owned(try jobs(app, steps: 200))
        let dropped = owned([try job(app, model: "z-image-turbo", steps: 2, name: "dropped.png", output: output)])
        app.queue.enqueue(long + dropped, completion: record)
        #expect(await TestSupport.eventually { if case .step = app.queue.running?.phase { true } else { false } })
        await app.stopWorker()
        #expect(await TestSupport.eventually { !app.queue.isWorking && outcomes[long[0].id] != nil })
        #expect(outcomes[dropped[0].id] == [.dropped])
        #expect(outcomes[long[0].id]?.count == 1)
        #expect(outcomes.count == 6 && outcomes.values.allSatisfy { $0.count == 1 }, "one outcome per job")
    }

    /// Idle unload frees each worker's model on its own clock: image jobs don't keep the chat model loaded, and the
    /// chat's use doesn't keep the image model loaded. Never while a chat holds the lease, and never when set to 0.
    @Test func chatIdleUnloadHasItsOwnClock() async throws {
        let (app, output, chat) = try makeChatApp(Self.small)
        app.settings.chatMemoryRule = .keepWhenFits  // Phi stays loaded through a Z-Image job
        try await app.ensureChatLoaded(chat)
        #expect(app.chatWorkerState.isRunning && app.workerState == .stopped, "the chat worker starts on its own")
        let chatUsed = app.chatLastActivity
        #expect(await app.unloadChatIfIdle(now: chatUsed.addingTimeInterval(5 * 60)) == false, "not idle long enough")
        let lease = try await app.arbiter.acquire(.chat(UUID()))
        #expect(await app.unloadChatIfIdle(now: chatUsed.addingTimeInterval(60 * 60)) == false, "a chat holds the lease")
        lease.release()
        app.settings.idleUnloadMinutes = 0
        #expect(await app.unloadChatIfIdle(now: chatUsed.addingTimeInterval(60 * 60)) == false, "0 means never")
        app.settings.idleUnloadMinutes = 10

        // An image job after the chat's last use leaves the chat's clock alone, and so does one 8 minutes later.
        await app.startWorker()
        app.queue.enqueue([try job(app, model: "z-image-turbo", steps: 2, name: "z.png", output: output)])
        #expect(await TestSupport.eventually { app.queue.results.count == 1 && !app.queue.isWorking })
        #expect(app.loaded?.key == "z-image-turbo" && app.chatLoaded?.key == Self.small)
        #expect(app.lastActivity > chatUsed && app.chatLastActivity == chatUsed)
        app.noteActivity(chatUsed.addingTimeInterval(8 * 60))
        #expect(app.chatLastActivity == chatUsed)
        let later = chatUsed.addingTimeInterval(11 * 60)
        #expect(await app.unloadIfIdle(now: later) == false, "the image model was used 3 minutes before")
        #expect(await app.unloadChatIfIdle(now: later), "the chat model 11 minutes before")
        #expect(app.chatLoaded == nil && app.chatWorkerState.isRunning, "the worker stays up without its model")
        #expect(app.chatStatusNote == "Unloaded Phi-3.5 mini after 10 minutes idle to free memory.")
        #expect(app.loaded?.key == "z-image-turbo" && app.statusNote == nil)
        #expect(await app.unloadChatIfIdle(now: later.addingTimeInterval(30 * 60)) == false, "nothing left to unload")

        // The chat's use leaves the image model's clock alone.
        let imageUsed = app.lastActivity
        try await app.ensureChatLoaded(chat)
        #expect(app.chatLoaded?.key == Self.small && app.chatStatusNote == nil)
        app.noteChatActivity(imageUsed.addingTimeInterval(8 * 60))
        #expect(app.lastActivity == imageUsed)
        let after = imageUsed.addingTimeInterval(11 * 60)
        #expect(await app.unloadChatIfIdle(now: after) == false, "the chat model was used 3 minutes before")
        #expect(await app.unloadIfIdle(now: after), "the image model 11 minutes before")
        #expect(app.loaded == nil && app.chatLoaded?.key == Self.small)
        await stopBoth(app)
    }

    /// A chat worker crash leaves the image worker and its queue alone.
    @Test func aChatWorkerCrashLeavesTheImageQueueAlone() async throws {
        let (app, _, chat) = try makeChatApp()
        await app.startWorker()
        try await app.ensureChatLoaded(chat)
        app.queue.enqueue(try jobs(app, count: 2, steps: 20))
        #expect(await TestSupport.eventually { if case .step = app.queue.running?.phase { true } else { false } })
        let client = try #require(app.chatClient)
        await client.sendSignal(SIGKILL)
        #expect(await TestSupport.eventually { if case .crashed = app.chatWorkerState { true } else { false } })
        #expect(app.chatLoaded == nil)
        #expect(await TestSupport.eventually { app.queue.results.count == 2 && !app.queue.isWorking })
        #expect(app.queue.message == nil && app.workerState == .idle && !app.isCrashed)
        do {
            _ = try await app.ensureChatWorker()
            Issue.record("a crashed chat worker waits for a restart")
        } catch WorkerError.exited(let exit) {
            #expect(exit.signaled && exit.status == SIGKILL)
        }
        await app.restartChatWorker()
        #expect(app.chatWorkerState.isRunning)
        await stopBoth(app)
    }

    // MARK: Overlapping restarts

    /// The pids of live workers of `role` that this test launched: those whose arguments name its models folder.
    private func livePIDs(role: String, app: AppModel) throws -> Set<Int32> {
        let ps = Process()
        ps.executableURL = URL(filePath: "/bin/ps")
        ps.arguments = ["-axww", "-o", "pid=,args="]
        let pipe = Pipe()
        ps.standardOutput = pipe
        try ps.run()
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        ps.waitUntilExit()
        let folder = app.settings.customModelsFolder.path(percentEncoded: false)
        let lines = String(decoding: data, as: UTF8.self).split(separator: "\n")
        return Set(lines.compactMap { line -> Int32? in
            guard line.contains("--role \(role)"), line.contains(folder) else { return nil }
            return Int32(line.trimmingCharacters(in: .whitespaces).prefix { $0.isNumber })
        })
    }

    /// Two Restart Chat Worker clicks at once (or one during the turn's own restart), then a stop during a restart:
    /// the worker the app holds is the only one left running, never one started and then forgotten.
    @Test func overlappingChatRestartsLeaveOneWorker() async throws {
        let (app, _, _) = try makeChatApp()
        await app.startChatWorker()
        let first = try #require(await app.chatClient?.pid)

        let one = Task { await app.restartChatWorker() }
        let two = Task { await app.restartChatWorker() }
        await one.value
        await two.value
        #expect(app.chatClient != nil && app.chatWorkerState == .idle, "\(app.chatWorkerState)")
        let pid = try #require(await app.chatClient?.pid)
        #expect(pid != first && kill(first, 0) != 0)
        #expect(try livePIDs(role: "chat", app: app) == [pid], "one worker, the one the app holds")

        let restarting = Task { await app.restartChatWorker() }
        let stopping = Task { await app.stopChatWorker() }
        await restarting.value
        await stopping.value
        let held = await app.chatClient?.pid
        #expect(try livePIDs(role: "chat", app: app) == Set([held].compactMap { $0 }), "nothing runs that the app forgot")
        #expect((held != nil) == app.chatWorkerState.isRunning, "\(app.chatWorkerState)")
        await stopBoth(app)
        #expect(try livePIDs(role: "chat", app: app).isEmpty)
    }

    /// The same for the image worker: Restart Image Worker twice at once, then a stop during a restart.
    @Test func overlappingImageRestartsLeaveOneWorker() async throws {
        let (app, _) = try makeApp()
        await app.startWorker()
        let first = try #require(await app.client?.pid)

        let one = Task { await app.restartWorker() }
        let two = Task { await app.restartWorker() }
        await one.value
        await two.value
        #expect(app.client != nil && app.workerState == .idle, "\(app.workerState)")
        let pid = try #require(await app.client?.pid)
        #expect(pid != first && kill(first, 0) != 0)
        #expect(try livePIDs(role: "image", app: app) == [pid], "one worker, the one the app holds")
        #expect(app.model("z-image-turbo") != nil, "the new worker's models are listed")

        let restarting = Task { await app.restartWorker() }
        let stopping = Task { await app.stopWorker() }
        await restarting.value
        await stopping.value
        let held = await app.client?.pid
        #expect(try livePIDs(role: "image", app: app) == Set([held].compactMap { $0 }), "nothing runs that the app forgot")
        #expect((held != nil) == app.workerState.isRunning, "\(app.workerState)")
        await app.stopWorker()
        #expect(try livePIDs(role: "image", app: app).isEmpty)
    }
}
