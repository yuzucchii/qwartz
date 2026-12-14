import AppKit
import SwiftUI
import Testing

@testable import Qwartz

/// Renders each screen in a hosting view so view code actually runs (no worker, no clicks). This catches
/// crashes and runaway layouts in bodies; it doesn't check how anything looks.
@MainActor
struct ViewSmokeTests {
    @discardableResult
    private func render(_ app: AppModel) -> NSView {
        render(ContentView(), app: app, size: NSSize(width: 1200, height: 800))
    }

    @discardableResult
    private func render(_ view: some View, app: AppModel, size: NSSize) -> NSView {
        let host = NSHostingView(rootView: view.environment(app))
        host.frame = NSRect(origin: .zero, size: size)
        host.layoutSubtreeIfNeeded()
        host.display()
        return host
    }

    /// The texts an accessibility client finds in `view`, and the labels of its buttons.
    private func texts(in view: NSView) -> [String] { TestSupport.accessibleElements(in: view).map(\.text) }

    private func buttons(in view: NSView) -> [String] {
        TestSupport.accessibleElements(in: view).filter(\.isButton).map(\.text)
    }

    private func makeApp() throws -> AppModel {
        let defaults = try TestSupport.defaults()
        let settings = AppSettings(
            defaults: defaults,
            environment: ["QWARTZ_NO_AUTOSTART": "1", "QWARTZ_MODELS_DIR": "/nonexistent/models"],
            tokenStore: MemoryTokenStore())
        // History imports from the output folder when it appears: never the real ~/Pictures/Qwartz.
        settings.outputFolderPath = try TestSupport.temporaryDirectory().path
        return AppModel(settings: settings)
    }

    @Test func everySectionRenders() throws {
        let app = try makeApp()
        for section in AppSection.allCases {
            app.section = section
            render(app)
        }
    }

    /// The Models screen with nothing in it, then with results, a selection, installed folders (Qwartz's, the
    /// user's and a link), a paused install and one running.
    @Test func modelsRendersEmptyAndPopulated() async throws {
        let empty = try makeApp()
        empty.section = .models
        render(empty)

        let hub = try TestSupport.makeFakeHub(chunk: 65536, delay: 0.005)
        let models = try TestSupport.temporaryDirectory()
        let app = AppModel(settings: try TestSupport.hubSettings(models: models, hub: hub))
        app.settings.outputFolderPath = try TestSupport.temporaryDirectory().path
        let library = app.library
        try TestSupport.makeModelFolder(in: models, name: "qwen-image-2.1-mine")
        try FileManager.default.createSymbolicLink(
            at: models.appending(path: "linked"), withDestinationURL: TestSupport.makeModelFolder(
                in: try TestSupport.temporaryDirectory(), name: "z-image-turbo-elsewhere"))
        await library.select(repo: TestSupport.FakeHub.repo)
        library.install(try #require(library.selected))
        #expect(await TestSupport.eventually(within: .seconds(40)) { library.installs.isEmpty })
        library.query = "qwen"
        library.onlyRunnable = false
        await library.search()
        await library.select(repo: "digiflow/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit")
        #expect(library.results.count == 3 && library.selected != nil)
        #expect((library.scan?.installed.count ?? 0) >= 3)
        app.section = .models
        render(app)

        // An install under way, and one paused behind it.
        try hub.setPlan(chunk: 4096, delay: 0.03)
        await library.select(repo: TestSupport.FakeHub.repo)
        var copy = try #require(library.selected)
        copy.folderName = "\(TestSupport.FakeHub.name)-copy"
        library.install(copy)
        #expect(await TestSupport.eventually {
            if case .running(let done, _, _) = library.runningInstall?.state { return done > 0 }
            return false
        })
        await library.refresh()
        render(app)
        await library.pauseAll()
        await library.refresh()
        #expect(library.scan?.paused.count == 1)
        render(app)
    }

    @Test func settingsRenders() throws {
        let app = try makeApp()
        let host = NSHostingView(rootView: SettingsView().environment(app))
        host.frame = NSRect(x: 0, y: 0, width: 540, height: 900)
        host.layoutSubtreeIfNeeded()
        host.display()
    }

    @Test func historyRendersItsRows() async throws {
        let app = try makeApp()
        let folder = try TestSupport.temporaryDirectory()
        let image = folder.appending(path: "gen.png")
        try TestSupport.writePNG(width: 64, height: 64, to: image)
        try JSONSerialization.data(withJSONObject: ["prompt": "a fox", "seed": 1]).write(to: folder.appending(path: "gen.metadata.json"))
        app.settings.outputFolderPath = folder.path
        app.section = .history
        render(app)
        #expect(await TestSupport.eventually { app.history.items().count == 1 })
    }

    /// Tests run inside the app, which must not open its own window over the user's work.
    @Test func theTestHostShowsNoWindow() {
        let shown = NSApp.windows.filter { window in
            window.isVisible && NSScreen.screens.contains { $0.frame.intersects(window.frame) }
        }
        #expect(shown.isEmpty, "on a display: \(shown.map { "\($0.title) \($0.frame)" })")
    }

    @Test func moveToTrashAsksFirst() async throws {
        let app = try makeApp()
        let image = try TestSupport.temporaryDirectory().appending(path: "gen.png")
        try TestSupport.writePNG(width: 64, height: 64, to: image)
        try JSONSerialization.data(withJSONObject: ["prompt": "a fox", "seed": 1])
            .write(to: image.deletingPathExtension().appendingPathExtension("metadata.json"))
        app.settings.outputFolderPath = image.deletingLastPathComponent().path
        app.section = .history
        // An off-screen window: a confirmation dialog presents as a sheet on it.
        let window = TestSupport.OffscreenWindow(size: NSSize(width: 1200, height: 800))
        window.contentView = NSHostingView(rootView: ContentView().environment(app))
        window.orderFrontRegardless()
        defer { window.close() }
        #expect(await TestSupport.eventually { app.history.items().count == 1 })
        app.requestTrash(app.history.items()[0])
        #expect(await TestSupport.eventually(within: .seconds(5)) { window.attachedSheet != nil })
        TestSupport.expectOffscreen(window)
        app.cancelTrash()
        #expect(await TestSupport.eventually(within: .seconds(5)) { window.attachedSheet == nil })
        #expect(app.history.items().count == 1)
    }

    @Test func editRendersWithAReferenceAndAMask() throws {
        let app = try makeApp()
        let folder = try TestSupport.temporaryDirectory()
        let image = folder.appending(path: "photo.png")
        try TestSupport.writePNG(width: 300, height: 200, to: image)
        app.useAsReference(image)
        app.edit.beginStroke(at: CGPoint(x: 0.2, y: 0.2))
        app.edit.extendStroke(to: CGPoint(x: 0.8, y: 0.8))
        app.edit.tool = .eraser
        app.edit.beginStroke(at: CGPoint(x: 0.5, y: 0.5))
        render(app)
        #expect(app.section == .edit)
    }

    // MARK: Chat (Task 16)

    private static let big = TestSupport.ChatFolder.big
    private static let small = TestSupport.ChatFolder.small

    /// With no chat model installed, the Chat screen offers the two defaults, each with its own Install button.
    @Test func chatOffersBothDefaultsWhenNoneIsInstalled() async throws {
        let (app, _) = try await TestSupport.chatApp(chatModels: [])
        #expect(app.library.scan?.chatModels.count == 2 && app.chat.chatModels.isEmpty, "\(app.library.scanError ?? "")")
        app.section = .chat
        let host = render(app)
        let labels = buttons(in: host)
        #expect(labels.contains { $0.hasPrefix("Install DeepSeek-V4 Qwen3.5 9B (") }, "buttons: \(labels)")
        #expect(labels.contains { $0.hasPrefix("Install Phi-3.5 mini (") }, "buttons: \(labels)")
        #expect(!labels.contains("Send"), "nothing to chat with yet")
    }

    /// Saved chats stay readable after every chat model is removed: the transcript shows, and the install offer takes
    /// the composer's place.
    @Test func aSavedChatStaysReadableWithNoChatModel() async throws {
        let (app, _) = try await TestSupport.chatApp(chatModels: [])
        #expect(app.chat.chatModels.isEmpty, "\(app.library.scanError ?? "")")
        let chat = app.chat.newChat(modelKey: Self.big)
        let turn = UUID()
        app.chat.store.append(ChatMessage(role: .user, text: "what is a lighthouse for", turnID: turn), to: chat)
        app.chat.store.append(ChatMessage(role: .assistant, text: "It guides ships at night.", turnID: turn), to: chat)
        app.chat.store.save()

        app.section = .chat
        let host = render(app)
        let shown = texts(in: host)
        #expect(shown.contains("what is a lighthouse for"), "texts: \(shown)")
        #expect(shown.contains { $0.contains("It guides ships at night.") }, "the reply")
        let labels = buttons(in: host)
        #expect(labels.contains { $0.hasPrefix("Install DeepSeek-V4 Qwen3.5 9B (") }, "buttons: \(labels)")
        #expect(labels.contains { $0.hasPrefix("Install Phi-3.5 mini (") }, "buttons: \(labels)")
        #expect(!labels.contains("Send"), "nothing to answer with")
    }

    /// A saved chat: a reply with its reasoning folded under "Thought for N s", Markdown with a code block, an image
    /// card with its picture and details, and a reply that failed, with Retry.
    @Test func chatRendersReasoningAnImageCardAndAnError() async throws {
        let (app, output) = try await TestSupport.chatApp()
        let chat = app.chat.newChat(modelKey: Self.big)
        let store = app.chat.store
        let turn = UUID()
        store.append(ChatMessage(role: .user, text: "draw a lighthouse at dusk", turnID: turn), to: chat)
        let calling = ChatMessage(role: .assistant, text: "Sure, **one** lighthouse:\n```swift\nlet beam = 1\n```", turnID: turn)
        calling.reasoning = "The user wants a lighthouse."
        calling.reasoningSeconds = 3.2
        calling.toolCalls = [ToolCallPayload(id: "call_1", name: "generate_image", arguments: ["prompt": "a lighthouse at dusk"])]
        store.append(calling, to: chat)
        let image = output.appending(path: "lighthouse.png")
        try TestSupport.writePNG(width: 64, height: 64, to: image)
        let tool = ChatMessage(
            role: .tool,
            text: ImageTool.resultText(
                model: "z-image-turbo", images: [.init(file: "lighthouse.png", width: 1024, height: 1024, seed: 4821)],
                seconds: 6.1),
            turnID: turn)
        tool.toolCallID = "call_1"
        tool.imagePaths = [image.path]
        store.append(tool, to: chat)
        store.append(ChatMessage(role: .assistant, text: "Here it is.", turnID: turn), to: chat)
        let next = UUID()
        store.append(ChatMessage(role: .user, text: "and another", turnID: next), to: chat)
        let failed = ChatMessage(role: .assistant, text: "", turnID: next)
        failed.error = "The chat worker stopped twice while answering this message. Restart it, then Retry."
        store.append(failed, to: chat)
        store.save()

        app.section = .chat
        let host = render(app)
        let shown = texts(in: host)
        #expect(shown.contains("Thought for 3 s"), "texts: \(shown)")
        #expect(shown.contains { $0.contains("let beam = 1") }, "the code block")
        #expect(shown.contains { $0.contains("a lighthouse at dusk") && $0.hasPrefix("Made an image") }, "the card's title")
        #expect(shown.contains { $0.contains("seed 4821") }, "the card's details")
        #expect(shown.contains { $0.contains("stopped twice") }, "the error")
        let labels = buttons(in: host)
        #expect(labels.contains("Retry") && labels.contains("Send"), "buttons: \(labels)")
        #expect(labels.contains("New Chat"))
    }

    /// While a reply streams, Send becomes Stop, and the screen keeps rendering as the text grows. While the chat's
    /// image is made, its card shows the job's progress.
    @Test func chatRendersAnActiveTurn() async throws {
        let (app, _) = try await TestSupport.chatApp(chatDelay: 0.1, imageDelay: 0.1)
        let chat = app.chat.newChat(modelKey: Self.big)
        app.section = .chat
        let sending = Task { await app.chat.send("tell me a long story about the sea and the lighthouse keeper", in: chat) }
        #expect(await TestSupport.eventually { chat.transcript.last?.kind == .assistant && app.chat.turn != nil })
        let host = render(app)
        let labels = buttons(in: host)
        #expect(labels.contains("Stop") && !labels.contains("Send"), "buttons: \(labels)")
        render(app)
        app.chat.stop(chat)
        await sending.value
        #expect(buttons(in: render(app)).contains("Send"))

        // The chat's image, while it runs.
        app.library.downloadBuiltinImage(app.settings.chatImageModel)
        #expect(await TestSupport.eventually {
            app.model(app.settings.chatImageModel)?.defaultCheckpoint?.cached == true && !app.queue.isWorking
        })
        let drawing = Task { await app.chat.send("draw a lighthouse", in: chat) }
        #expect(await TestSupport.eventually {
            if case .step = app.queue.running?.phase, app.queue.running?.job.owner == .chat(chat.id) { return true }
            return false
        })
        let shown = texts(in: render(app))
        #expect(shown.contains("Making an image: draw a lighthouse"), "texts: \(shown)")
        #expect(shown.contains { $0.hasPrefix("Step ") }, "the job's progress")
        app.chat.stop(chat)
        await drawing.value
        render(app)
        await app.stopChatWorker()
        await app.stopWorker()
    }

    /// Settings → Chat: which image model the chat's images use, and what happens to the chat model's memory.
    @Test func settingsRendersTheChatSection() throws {
        let app = try makeApp()
        let host = render(SettingsView(), app: app, size: NSSize(width: 540, height: 1800))
        let shown = texts(in: host)
        #expect(shown.contains("Images from chat use"), "texts: \(shown)")
        #expect(shown.contains("Chat model memory during image jobs"))
    }

    /// The status bar shows both workers, each with its state, its model and its memory.
    @Test func statusBarShowsBothWorkers() async throws {
        let (app, _) = try await TestSupport.chatApp()
        let idle = texts(in: render(StatusBar(), app: app, size: NSSize(width: 1200, height: 30)))
        #expect(idle.contains("Image") && idle.contains("Chat"), "texts: \(idle)")

        await app.startWorker()
        try await app.ensureChatLoaded(TestSupport.chatModel(Self.big))
        #expect(await TestSupport.eventually { app.chatWorkerState == .idle && app.workerState == .idle })
        let shown = texts(in: render(StatusBar(), app: app, size: NSSize(width: 1400, height: 30)))
        #expect(shown.contains("Chat") && shown.contains("Image"), "texts: \(shown)")
        #expect(shown.contains { $0.contains("DeepSeek-V4 Qwen3.5 9B") }, "the chat model")
        await app.stopChatWorker()
        await app.stopWorker()
    }

    /// A chat worker crash shows in the banner with its own log and restart, apart from the image worker's.
    @Test func bannerShowsAChatWorkerCrash() async throws {
        let (app, _) = try await TestSupport.chatApp()
        await app.startChatWorker()
        await app.chatClient?.sendSignal(SIGKILL)
        #expect(await TestSupport.eventually { app.isChatCrashed })
        let labels = buttons(in: render(WorkerBanner(), app: app, size: NSSize(width: 1200, height: 200)))
        #expect(labels.contains("Show Chat Log") && labels.contains("Restart Chat Worker"), "buttons: \(labels)")
        #expect(!labels.contains("Restart Image Worker"), "the image worker is fine")
        let log = texts(in: render(WorkerLogView(role: .chat), app: app, size: NSSize(width: 800, height: 500)))
        #expect(!app.chatLogTail.isEmpty && log.contains { app.chatLogTail.contains($0) }, "the chat worker's log")
        await app.restartChatWorkerByUser()
        #expect(app.chatWorkerState.isRunning && !app.isChatCrashed)
        await app.stopChatWorker()
    }

    /// The Chat screen's text: fenced code blocks apart from the prose (even while a fence is still streaming), inline
    /// Markdown with the line breaks kept, and token counts.
    @Test func chatTextBlocksAndCounts() {
        #expect(ChatText.blocks("Here:\n```swift\nlet x = 1\n```\nDone **now**.") == [
            .prose("Here:"), .code("let x = 1", language: "swift"), .prose("Done **now**."),
        ])
        #expect(ChatText.blocks("Look:\n```\nopen") == [.prose("Look:"), .code("open", language: nil)], "a fence still streaming")
        #expect(ChatText.blocks("") == [])
        #expect(String(ChatText.attributed("a **b** `c`").characters) == "a b c")
        #expect(String(ChatText.attributed("one\ntwo").characters) == "one\ntwo", "line breaks kept")
        #expect(ChatText.tokens(950) == "950" && ChatText.tokens(4096) == "4k" && ChatText.tokens(32768) == "32k")
        #expect(ChatText.tokens(1300).hasPrefix("1") && ChatText.tokens(1300).hasSuffix("3k"))
    }

    /// A reply is the model's text, not to be trusted: a link could open any app, file or Shortcut (`file:`,
    /// `shortcuts:`) behind words that hide where it goes. Links stay plain text; the other inline styles stay.
    @Test func chatTextRendersNoLinks() {
        let text = ChatText.attributed(
            "[your image](file:///System/Applications/Utilities/Terminal.app) <shortcuts://run-shortcut?name=A> www.example.com [web](https://example.com) **b**")
        #expect(text.runs.allSatisfy { $0.link == nil }, "\(text)")
        #expect(String(text.characters).contains("your image") && String(text.characters).contains("www.example.com"))
        #expect(text.runs.contains { $0.inlinePresentationIntent == .stronglyEmphasized }, "bold stays")
    }

    /// The models folder can't be read (here the worker folder is missing, so the hub helper can't run): a saved chat
    /// still opens with its transcript, and the scan's problem, with Try Again, takes the composer's place.
    @Test func aSavedChatShowsWhenTheModelsScanFails() async throws {
        let models = try TestSupport.temporaryDirectory()
        let missing = try TestSupport.temporaryDirectory().appending(path: "no-worker", directoryHint: .isDirectory)
        let settings = try TestSupport.hubSettings(models: models, worker: missing)
        settings.outputFolderPath = try TestSupport.temporaryDirectory().path
        let app = AppModel(settings: settings)
        await app.library.refresh()
        #expect(app.library.scan == nil && app.library.scanError != nil)
        let chat = app.chat.newChat(modelKey: Self.big)
        let turn = UUID()
        app.chat.store.append(ChatMessage(role: .user, text: "what is a lighthouse for", turnID: turn), to: chat)
        app.chat.store.append(ChatMessage(role: .assistant, text: "It guides ships at night.", turnID: turn), to: chat)
        app.chat.store.save()

        app.section = .chat
        let host = render(app)
        let shown = texts(in: host)
        #expect(shown.contains("what is a lighthouse for"), "texts: \(shown)")
        #expect(shown.contains { $0.contains("It guides ships at night.") }, "the reply")
        #expect(shown.contains { $0.contains("couldn't read the models folder") }, "the problem")
        let labels = buttons(in: host)
        #expect(labels.contains("Try Again") && !labels.contains("Send"), "buttons: \(labels)")
    }
}
