import CoreGraphics
import Foundation
import Testing

@testable import Qwartz

/// The app model and job queue driving a fake worker, as the Generate screen does.
@MainActor
@Suite(.timeLimit(.minutes(2)))
struct AppFlowTests {
    private func makeApp(models: URL? = nil) throws -> (AppModel, URL) {
        let output = try TestSupport.temporaryDirectory()
        let modelsFolder = try models ?? TestSupport.temporaryDirectory()
        let defaults = try TestSupport.defaults()
        let settings = AppSettings(
            defaults: defaults,
            environment: [
                "QWARTZ_WORKER_DIR": TestSupport.workerDirectory.path,
                "QWARTZ_ENGINE": "fake",
                "QWARTZ_NO_AUTOSTART": "1",
                "QWARTZ_LOG_FILE": output.appending(path: "worker.log").path,
                "QWARTZ_MODELS_DIR": modelsFolder.path,
            ],
            tokenStore: MemoryTokenStore())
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
            extra: ["QWARTZ_ENGINE": "fake", "QWARTZ_LOG_FILE": output.appending(path: "worker.log").path])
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
}
