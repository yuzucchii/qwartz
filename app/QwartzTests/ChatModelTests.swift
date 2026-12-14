import Darwin
import Foundation
import Testing

@testable import Qwartz

/// The agent loop (spec F) against real fake workers: the chat worker runs the fake chat engine and the image worker
/// the fake image engine (docs/PROTOCOL.md, "Fake chat engine"), the hub helper scans a temporary models folder that
/// holds stand-ins for both built-in chat models, and chats live in an in-memory store. No weights, no network.
@MainActor
@Suite(.timeLimit(.minutes(2)))
struct ChatModelTests {
    private static let big = TestSupport.ChatFolder.big
    private static let small = TestSupport.ChatFolder.small

    /// An app whose models folder holds both built-in chat models, with the hub helper's scan read. `chatDelay` is the
    /// fake chat engine's pause per word, `imageDelay` the fake image engine's per step (Z-Image's 9 steps by default).
    private func makeApp(chatDelay: Double = 0.005, imageDelay: Double = 0.01) async throws -> (AppModel, URL) {
        let models = try TestSupport.temporaryDirectory()
        try TestSupport.makeChatModelFolder(in: models, key: Self.big)
        try TestSupport.makeChatModelFolder(in: models, key: Self.small)
        let output = try TestSupport.temporaryDirectory()
        let settings = try TestSupport.hubSettings(
            models: models,
            extra: [
                "QWARTZ_ENGINE": "fake",
                "QWARTZ_LOG_FILE": output.appending(path: "worker.log").path,
                "QWARTZ_CHAT_LOG_FILE": output.appending(path: "chat-worker.log").path,
                "QWARTZ_FAKE_CHAT_DELAY": String(chatDelay),
                "QWARTZ_FAKE_IMAGE_DELAY": String(imageDelay),
            ])
        settings.outputFolderPath = output.appending(path: "images").path
        settings.lowRam = true
        let app = AppModel(settings: settings)
        await app.library.refresh()
        #expect(app.chat.chatModels.map(\.key) == [Self.big, Self.small], "\(app.library.scanError ?? "")")
        return (app, output)
    }

    /// The fake image worker downloads nothing until asked: Models → Download for the chat's image model.
    private func downloadImageModel(_ app: AppModel) async {
        app.library.downloadBuiltinImage(app.settings.chatImageModel)
        #expect(await TestSupport.eventually {
            app.model(app.settings.chatImageModel)?.defaultCheckpoint?.cached == true && !app.queue.isWorking
        })
    }

    private func stopBoth(_ app: AppModel) async {
        await app.stopChatWorker()
        await app.stopWorker()
    }

    private func roles(_ chat: ChatThread) -> [ChatRole?] { chat.transcript.map(\.kind) }

    /// A tool-call id of the shape Mistral's templates take: 9 ASCII letters or digits (PROTOCOL.md, `tool_call`).
    private static func isCallID(_ id: String?) -> Bool {
        guard let id else { return false }
        return id.wholeMatch(of: /[A-Za-z0-9]{9}/) != nil
    }

    private func lastReply(_ chat: ChatThread) -> ChatMessage? {
        chat.transcript.last { $0.kind == .assistant }
    }

    /// Whether the chat's latest reply has streamed something yet.
    private func replyStreaming(_ chat: ChatThread) -> Bool {
        guard let last = chat.transcript.last, last.kind == .assistant else { return false }
        return !last.text.isEmpty || !(last.reasoning ?? "").isEmpty
    }

    // MARK: Turns

    /// A plain message: the reasoning and the answer stream into one reply, the chat is saved, the stats are kept,
    /// and the GPU lease is free again.
    @Test func plainTurnStreamsAndSaves() async throws {
        let (app, _) = try await makeApp()
        let chat = app.chat.newChat(modelKey: nil)
        #expect(chat.modelKey == Self.big && chat.think && chat.imageTool)
        #expect(chat.systemPrompt == ChatModel.defaultSystemPrompt && app.chat.selectedID == chat.id)

        await app.chat.send("hello there", in: chat)
        #expect(app.chat.turn == nil && app.arbiter.holder == nil)
        #expect(roles(chat) == [.user, .assistant])
        let reply = try #require(lastReply(chat))
        #expect(reply.text == "You said: hello there" && reply.reasoning == "Thinking about it.")
        #expect(reply.error == nil && reply.reasoningSeconds != nil)
        #expect(reply.stats?.finishReason == "stop" && app.chat.lastStats?.finishReason == "stop")
        #expect(chat.title == "hello there")
        #expect(app.chatLoaded?.key == Self.big)

        // Saved: a fresh context on the same store reads it back.
        let saved = try #require(app.chat.store.threads(in: .init(app.chat.store.container)).first)
        #expect(saved.id == chat.id && saved.transcript.map(\.text) == ["hello there", "You said: hello there"])
        #expect(saved.transcript.map(\.order) == [0, 1])

        // A second message carries the whole transcript; the answer follows the last user message.
        await app.chat.send("and again", in: chat)
        #expect(roles(chat) == [.user, .assistant, .user, .assistant])
        #expect(lastReply(chat)?.text == "You said: and again")
        await stopBoth(app)
    }

    /// "draw …": a tool call becomes an image job owned by the chat, which goes to History (source "chat") but not to
    /// Generate's results, and a continuation that answers from the tool result.
    @Test func drawRequestMakesAnImageThenAnswers() async throws {
        let (app, _) = try await makeApp()
        await downloadImageModel(app)
        let chat = app.chat.newChat(modelKey: Self.big)
        await app.chat.send("draw a lighthouse at dusk", in: chat)

        #expect(roles(chat) == [.user, .assistant, .tool, .assistant])
        let transcript = chat.transcript
        let call = try #require(transcript[1].toolCalls.first, "the tool card's call")
        #expect(call.name == "generate_image" && call.arguments["prompt"] == "draw a lighthouse at dusk")
        let tool = transcript[2]
        #expect(tool.toolCallID == call.id && tool.imagePaths.count == 1)
        let image = try #require(tool.imagePaths.first)
        #expect(FileManager.default.fileExists(atPath: image) && image.hasPrefix(app.settings.outputFolder.path))
        let result = try #require(JSONValue.parse(tool.text))
        #expect(result.objectValue?["ok"] == true && result.objectValue?["model"] == "z-image-turbo")
        let made = try #require(result.objectValue?["images"]?.arrayValue?.first?.objectValue)
        #expect(made["file"] == .string(URL(filePath: image).lastPathComponent))
        #expect(made["width"] == 1024 && made["height"] == 1024 && made["seed"] != nil)
        #expect(tool.text.hasPrefix(#"{"ok":true,"model":"z-image-turbo","images":[{"file":"#), "compact, in order")

        let answer = try #require(transcript.last)
        #expect(answer.text.hasPrefix("Here is what I made") && answer.error == nil)
        #expect(transcript[1].turnID == transcript[0].turnID && answer.turnID == transcript[0].turnID)

        let rows = app.history.items()
        #expect(rows.count == 1 && rows.first?.source == "chat" && rows.first?.imagePath == image)
        #expect(app.queue.results.isEmpty && app.queue.selectedResultID == nil, "Generate's strip is the user's")
        #expect(app.queue.message == nil && app.arbiter.holder == nil && app.chat.turn == nil)

        // The continuation sent the call and its result back, with the reasoning of this tool loop.
        let sent = ChatModel.payload(for: TestSupport.chatModel(Self.big), thread: chat)
        #expect(sent.map(\.role) == [.system, .user, .assistant, .tool, .assistant])
        #expect(sent[2].toolCalls == [call] && sent[2].reasoningContent == "Thinking about it.")
        #expect(sent[3].toolCallId == call.id && sent[3].content == tool.text)
        await stopBoth(app)
    }

    /// At most 4 tool calls per user message: a fifth is answered with the limit text and makes nothing. A call that
    /// couldn't be read counts too.
    @Test func fourCallLimit() async throws {
        let (app, _) = try await makeApp()
        let chat = app.chat.newChat(modelKey: Self.big)
        let turn = UUID()
        let store = app.chat.store
        store.append(ChatMessage(role: .user, text: "draw five lighthouses", turnID: turn), to: chat)
        for index in 1...3 {
            let reply = ChatMessage(role: .assistant, text: "", turnID: turn)
            reply.toolCalls = [ToolCallPayload(id: "call_\(index)", name: "generate_image", arguments: ["prompt": .string("lighthouse \(index)")])]
            store.append(reply, to: chat)
            let tool = ChatMessage(role: .tool, text: #"{"ok":true}"#, turnID: turn)
            tool.toolCallID = "call_\(index)"
            store.append(tool, to: chat)
        }
        #expect(ChatModel.toolCallsUsed(in: chat) == 3)

        // The fourth: one the model couldn't write. It is answered and counted.
        #expect(await app.chat.answer(.unreadable(id: "Ab3De5Gh7", raw: "<tool_call>oops", reason: "No function provided."), in: chat, turnID: turn))
        #expect(chat.transcript.last?.text == ChatModel.unreadableText("No function provided."))
        #expect(chat.transcript.last?.toolCallID == "Ab3De5Gh7")
        #expect(ChatModel.toolCallsUsed(in: chat) == 4)

        // The fifth: the limit, and no job.
        let fifth = ToolCallPayload(id: "call_5", name: "generate_image", arguments: ["prompt": "a fifth lighthouse"])
        #expect(await app.chat.answer(.call(fifth), in: chat, turnID: turn))
        let limit = try #require(chat.transcript.last)
        #expect(limit.kind == .tool && limit.toolCallID == "call_5" && limit.text == ChatModel.limitText)
        #expect(limit.text == "Limit reached: at most 4 images per message. Tell the user what you made.")
        #expect(!app.queue.isWorking && app.history.items().isEmpty && app.workerState == .stopped, "nothing ran")

        // A new user message starts a new budget.
        store.append(ChatMessage(role: .user, text: "one more", turnID: UUID()), to: chat)
        #expect(ChatModel.toolCallsUsed(in: chat) == 0)
        await stopBoth(app)
    }

    /// A model that keeps calling after the limit ("nonstop" in the fake): two calls are refused, then the turn ends
    /// with an error on the reply, for Retry.
    @Test func callsAfterTheLimitEndTheTurn() async throws {
        let (app, _) = try await makeApp()
        let chat = app.chat.newChat(modelKey: Self.big)
        await app.chat.send("nonstop: draw a cat", in: chat)
        var expected: [ChatRole?] = [.user]
        for _ in 1...6 { expected += [.assistant, .tool] }
        expected.append(.assistant)
        #expect(roles(chat) == expected)
        let results = chat.transcript.filter { $0.kind == .tool }.map(\.text)
        #expect(results.prefix(4).allSatisfy { $0.contains("isn't downloaded yet") }, "four calls answered")
        #expect(Array(results.suffix(2)) == [ChatModel.limitText, ChatModel.limitText])
        let last = try #require(chat.transcript.last)
        #expect(last.error == ChatModel.keptCallingText && last.toolCalls.isEmpty)
        #expect(app.chat.turn == nil && app.arbiter.holder == nil)
        #expect(ChatModel.payload(for: TestSupport.chatModel(Self.big), thread: chat).last?.role == .tool, "the error isn't sent")
        await stopBoth(app)
    }

    /// The worker numbers tool calls per session (`call_1`, …), and a chat outlives sessions: a call whose id the
    /// chat already holds gets a new one, of the shape Mistral's templates take, and its result carries that one too.
    @Test func toolCallIDsStayUniqueAcrossWorkerSessions() async throws {
        let (app, _) = try await makeApp()
        let chat = app.chat.newChat(modelKey: Self.big)
        await app.chat.send("draw a cat", in: chat)
        await app.restartChatWorker()  // a new session counts from call_1 again
        await app.chat.send("draw a dog", in: chat)
        #expect(roles(chat) == [.user, .assistant, .tool, .assistant, .user, .assistant, .tool, .assistant])
        let transcript = chat.transcript
        let first = try #require(transcript[1].toolCalls.first)
        let second = try #require(transcript[5].toolCalls.first)
        #expect(first.id == "call_1" && second.id != first.id && Self.isCallID(second.id))
        #expect(transcript[2].toolCallID == first.id && transcript[6].toolCallID == second.id)
        #expect(transcript[7].error == nil)
        await stopBoth(app)
    }

    /// "badcall": the reply ends with a tool call that didn't parse; the tool result explains it, nothing runs, and the
    /// continuation answers from that result. The reply holds a placeholder call the result answers, so the result
    /// follows a call (Mistral's templates count a reply without calls as a turn).
    @Test func badcallBecomesToolResult() async throws {
        let (app, _) = try await makeApp()
        let chat = app.chat.newChat(modelKey: Self.big)
        await app.chat.send("badcall: draw a cat", in: chat)
        #expect(roles(chat) == [.user, .assistant, .tool, .assistant])
        let transcript = chat.transcript
        let tool = transcript[2]
        let placeholder = try #require(transcript[1].toolCalls.first)
        #expect(transcript[1].toolCalls.count == 1 && placeholder.id == tool.toolCallID)
        #expect(placeholder.name == ImageTool.name && placeholder.arguments.isEmpty)
        #expect(ChatModel.resultsPairedWithCalls(transcript) == [tool.id], "the result shows in the call's card")
        #expect(tool.text == "Couldn't read that tool call (No function provided.). Call generate_image again with a prompt.")
        #expect(tool.toolCallID?.isEmpty == false && tool.imagePaths.isEmpty)
        #expect(transcript[3].text.hasPrefix("Here is what I made: Couldn't read that tool call"))
        #expect(transcript[3].error == nil)
        #expect(app.history.items().isEmpty && !app.queue.isWorking && app.queue.message == nil)
        await stopBoth(app)
    }

    /// Every id the app makes (an unreadable call's, and a clash's replacement) is 9 random letters or digits that no
    /// message of the chat holds: Mistral's templates refuse any other id, in the call and in its result.
    @Test func appMadeCallIDsHaveTheWorkersShape() async throws {
        let (app, _) = try await makeApp()
        let chat = app.chat.newChat(modelKey: Self.big)
        await app.chat.send("badcall: draw a cat", in: chat)
        await app.chat.send("badcall: draw a dog", in: chat)
        let tools = chat.transcript.filter { $0.kind == .tool }
        #expect(tools.count == 2 && tools.allSatisfy { Self.isCallID($0.toolCallID) })
        #expect(Set(tools.compactMap(\.toolCallID)).count == 2, "unique within the chat")
        for message in ChatModel.payload(for: TestSupport.chatModel(Self.big), thread: chat) {
            if message.role == .tool { #expect(Self.isCallID(message.toolCallId)) }
            #expect((message.toolCalls ?? []).allSatisfy { Self.isCallID($0.id) })
        }

        // A clash gets a fresh id of that shape; an id the chat doesn't hold stays as the worker gave it.
        let reply = ChatMessage(role: .assistant, text: "", turnID: nil)
        reply.toolCalls = [ToolCallPayload(id: "call_1", name: ImageTool.name, arguments: ["prompt": "a cat"])]
        app.chat.store.append(reply, to: chat)
        let fresh = ChatModel.uniqueCallID("call_1", in: chat)
        let held = Set(chat.transcript.flatMap { $0.toolCalls.map(\.id) + [$0.toolCallID].compactMap { $0 } })
        #expect(Self.isCallID(fresh) && !held.contains(fresh))
        #expect(ChatModel.uniqueCallID("Ab3Cd4Ef5", in: chat) == "Ab3Cd4Ef5")
        await stopBoth(app)
    }

    /// Two user messages never go in a row: some templates (Mistral's, Gemma's) refuse it. Where no reply goes between
    /// them (it failed, so it isn't sent, or it never came) an empty assistant turn does; tool messages and replies
    /// with calls don't count as turns, as in Mistral's check. The earlier turns go as they did, for the prompt cache.
    @Test func payloadAlternatesAfterFailedOrMissingReplies() throws {
        let store = ChatStore.inMemory()
        func chat(_ build: (ChatThread) -> Void) -> ChatThread {
            let chat = ChatThread(modelKey: Self.big, think: false, imageTool: true, systemPrompt: ChatModel.defaultSystemPrompt)
            store.insert(chat)
            build(chat)
            return chat
        }
        func user(_ text: String, in chat: ChatThread) { store.append(ChatMessage(role: .user, text: text, turnID: nil), to: chat) }
        let failed = chat { chat in
            user("a", in: chat)
            let reply = ChatMessage(role: .assistant, text: "partial", turnID: nil)
            reply.error = "The reply reached its length limit."
            store.append(reply, to: chat)
            user("b", in: chat)
        }
        let missing = chat { chat in
            user("a", in: chat)
            user("b", in: chat)
        }
        let afterImages = chat { chat in
            user("draw", in: chat)
            let calling = ChatMessage(role: .assistant, text: "", turnID: nil)
            calling.toolCalls = [ToolCallPayload(id: "Ab3De5Gh7", name: ImageTool.name, arguments: ["prompt": "a cat"])]
            store.append(calling, to: chat)
            let tool = ChatMessage(role: .tool, text: ImageTool.failureText("The user stopped this before the image was made."), turnID: nil)
            tool.toolCallID = "Ab3De5Gh7"
            store.append(tool, to: chat)
            user("next", in: chat)
        }
        let answered = chat { chat in
            user("a", in: chat)
            store.append(ChatMessage(role: .assistant, text: "fine", turnID: nil), to: chat)
            user("b", in: chat)
        }
        var plain = TestSupport.chatModel(Self.big)
        plain.tools = false
        for model in [TestSupport.chatModel(Self.big), plain, TestSupport.chatModel(Self.small)] {
            for thread in [failed, missing, afterImages, answered] {
                let sent = ChatModel.payload(for: model, thread: thread)
                let turns = sent.filter { $0.role == .user || ($0.role == .assistant && ($0.toolCalls ?? []).isEmpty) }
                let pairs = zip(turns, turns.dropFirst())
                #expect(!pairs.contains { $0.role == .user && $1.role == .user }, "\(model.key): \(sent.map(\.role))")
            }
            for thread in [failed, missing] {
                let sent = ChatModel.payload(for: model, thread: thread)
                #expect(sent.map(\.role) == [.system, .user, .assistant, .user])
                #expect(sent[1].content == "a" && sent[2].content == "" && sent[3].content == "b")
            }
            #expect(ChatModel.payload(for: model, thread: answered).map(\.content).suffix(3) == ["a", "fine", "b"], "nothing added")
        }
        let sent = ChatModel.payload(for: TestSupport.chatModel(Self.big), thread: afterImages)
        #expect(sent.map(\.role) == [.system, .user, .assistant, .tool, .assistant, .user])
        #expect(sent[4].content == "" && sent[4].toolCalls == nil)
    }

    // MARK: Stop

    /// Stop ends a streaming reply at once (the lease is free before the worker has finished), keeps what came, and
    /// the next message still goes through. During the images it cancels the chat's jobs, running or queued behind
    /// the user's, leaves the user's jobs alone, and doesn't continue.
    @Test func stopCancelsReplyAndQueuedImages() async throws {
        let (app, output) = try await makeApp(chatDelay: 0.1, imageDelay: 0.05)
        let chat = app.chat.newChat(modelKey: Self.big)

        // A reply.
        let sending = Task { await app.chat.send("tell me a long story about the sea and the lighthouse keeper", in: chat) }
        #expect(await TestSupport.eventually { replyStreaming(chat) })
        app.chat.stop(chat)
        await sending.value
        #expect(app.chat.turn == nil && app.arbiter.holder == nil)
        let stopped = try #require(lastReply(chat))
        #expect(stopped.error == nil && !(stopped.text + (stopped.reasoning ?? "")).isEmpty)
        #expect(!stopped.text.hasSuffix("keeper"), "the reply stopped early")
        await app.chat.send("hello", in: chat)
        #expect(lastReply(chat)?.text == "You said: hello" && lastReply(chat)?.error == nil)

        // A chat image queued behind the user's: user job 1 runs while the chat waits for the GPU, user job 2 is
        // queued behind the chat, and the chat's image behind user job 2.
        await downloadImageModel(app)
        let model = try #require(app.model("z-image-turbo"))
        func userJob(_ name: String, steps: Int) -> JobQueue.Job {
            JobQueue.Job(model: model, lowRam: true, work: .generate(TestSupport.generate(into: output, name: name, steps: steps)))
        }
        app.queue.enqueue([userJob("u1.png", steps: 20)])
        #expect(await TestSupport.eventually { if case .step = app.queue.running?.phase { true } else { false } })
        let drawing = Task { await app.chat.send("draw a lighthouse", in: chat) }
        #expect(await TestSupport.eventually { app.chat.turn?.phase == .waitingForGPU })
        app.queue.enqueue([userJob("u2.png", steps: 40)])
        #expect(await TestSupport.eventually { app.chat.turn?.phase == .waitingForImage })
        #expect(app.queue.pending.contains { $0.owner == .chat(chat.id) })
        app.chat.stop(chat)
        await drawing.value
        #expect(app.chat.turn == nil)
        #expect(!app.queue.pending.contains { $0.owner == .chat(chat.id) })
        let tool = try #require(chat.transcript.last)
        #expect(tool.kind == .tool && tool.imagePaths.isEmpty && tool.text.contains(#""ok":false"#), "no continuation")
        #expect(await TestSupport.eventually { app.queue.results.count == 2 && !app.queue.isWorking }, "both user jobs ran")
        #expect(app.history.items().allSatisfy { $0.source == nil })

        // A chat image running.
        let running = Task { await app.chat.send("draw another lighthouse", in: chat) }
        #expect(await TestSupport.eventually {
            if case .step = app.queue.running?.phase, app.queue.running?.job.owner == .chat(chat.id) { return true }
            return false
        })
        app.chat.stop(chat)
        await running.value
        #expect(await TestSupport.eventually { !app.queue.isWorking })
        #expect(chat.transcript.last?.kind == .tool && app.history.items().allSatisfy { $0.source == nil })
        #expect(app.queue.message == nil && app.arbiter.holder == nil)
        await stopBoth(app)
    }

    /// Stop between a call's images: the ones already made stay in the tool result and its card, the rest are
    /// counted as stopped, and the turn doesn't continue.
    @Test func stopAfterOneOfTwoImagesKeepsTheFinishedOne() async throws {
        let (app, _) = try await makeApp(imageDelay: 0.2)
        await downloadImageModel(app)
        let chat = app.chat.newChat(modelKey: Self.big)
        let sending = Task { await app.chat.send("draw twice a lighthouse", in: chat) }
        #expect(await TestSupport.eventually {
            guard app.history.items().count == 1, let running = app.queue.running else { return false }
            if case .step = running.phase { return running.job.owner == .chat(chat.id) }
            return false
        }, "the first image made, the second running")
        app.chat.stop(chat)
        await sending.value
        #expect(roles(chat) == [.user, .assistant, .tool], "no continuation")
        let tool = try #require(chat.transcript.last)
        #expect(tool.imagePaths.count == 1 && tool.imagePaths == app.history.items().map(\.imagePath))
        let result = try #require(ImageTool.ToolResult(text: tool.text))
        #expect(result.ok && result.images.count == 1)
        #expect(result.error == "1 of 2 images failed: The user stopped this before the image was made.")
        #expect(app.chat.turn == nil && app.arbiter.holder == nil)
        await stopBoth(app)
    }

    /// Deleting a chat while it answers stops the turn; the chat goes once the turn has ended.
    @Test func deletingARunningChatStopsItFirst() async throws {
        let (app, _) = try await makeApp(chatDelay: 0.1)
        let kept = app.chat.newChat(modelKey: Self.big)
        let chat = app.chat.newChat(modelKey: Self.big)
        let sending = Task { await app.chat.send("tell me a long story about the sea", in: chat) }
        #expect(await TestSupport.eventually { replyStreaming(chat) })
        app.chat.delete(chat)
        #expect(app.chat.chats.map(\.id) == [kept.id] && app.chat.selectedID == kept.id)
        await sending.value
        #expect(app.chat.turn == nil && app.arbiter.holder == nil)
        #expect(app.chat.store.threads().map(\.id) == [kept.id])
        await stopBoth(app)
    }

    // MARK: Crashes

    /// A chat worker crash restarts it once per user message, and the reply starts over; a second crash in the same
    /// message stops with the error, the worker left crashed for the banner. The next message restarts it again.
    @Test func chatWorkerCrashRestartsOnceThenBanners() async throws {
        let (app, _) = try await makeApp(chatDelay: 0.1)
        let chat = app.chat.newChat(modelKey: Self.big)

        let first = Task { await app.chat.send("tell me about lighthouses on the coast at night", in: chat) }
        #expect(await TestSupport.eventually { replyStreaming(chat) })
        let pid = try #require(await app.chatClient?.pid)
        await app.chatClient?.sendSignal(SIGKILL)
        await first.value
        #expect(roles(chat) == [.user, .assistant], "the partial reply gave way to the new one")
        #expect(lastReply(chat)?.text == "You said: tell me about lighthouses on the coast at night")
        #expect(lastReply(chat)?.error == nil && app.chatWorkerState.isRunning)
        #expect(await app.chatClient?.pid != pid)

        let second = Task { await app.chat.send("and about the keepers", in: chat) }
        #expect(await TestSupport.eventually { replyStreaming(chat) && lastReply(chat)?.turnID != chat.transcript[1].turnID })
        let firstPID = try #require(await app.chatClient?.pid)
        await app.chatClient?.sendSignal(SIGKILL)
        // Restarted once: a new worker streams the reply again (the partial one went before the restart).
        var secondPID: Int32?
        let deadline = ContinuousClock.now + .seconds(15)
        while secondPID == nil, ContinuousClock.now < deadline {
            if replyStreaming(chat), let pid = await app.chatClient?.pid, pid != firstPID { secondPID = pid }
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(secondPID != nil, "restarted once")
        await app.chatClient?.sendSignal(SIGKILL)
        await second.value
        #expect(await TestSupport.eventually { app.isChatCrashed }, "the banner's state")
        let failed = try #require(lastReply(chat))
        #expect(failed.error?.contains("SIGKILL") == true)
        #expect(app.chat.turn == nil && app.arbiter.holder == nil)

        await app.chat.send("are you back?", in: chat)
        #expect(lastReply(chat)?.text == "You said: are you back?" && lastReply(chat)?.error == nil)
        #expect(app.chatWorkerState.isRunning && !app.isChatCrashed)
        await stopBoth(app)
    }

    /// Stop while the chat worker restarts after a crash: the restart still runs to `ready` (a start cut short would
    /// leave the new worker starting for good), so the next message answers.
    @Test func stopDuringCrashRestartLeavesAWorkingWorker() async throws {
        let (app, _) = try await makeApp(chatDelay: 0.1)
        app.chatUnloadTimeout = .milliseconds(500)
        let chat = app.chat.newChat(modelKey: Self.big)
        let sending = Task { await app.chat.send("tell me about lighthouses on the coast at night", in: chat) }
        #expect(await TestSupport.eventually { replyStreaming(chat) })
        let crashed = try #require(app.chatClient)
        await crashed.sendSignal(SIGKILL)
        // The restart's new worker, before it has said ready.
        var starting = false
        let deadline = ContinuousClock.now + .seconds(10)
        while !starting, ContinuousClock.now < deadline {
            if let client = app.chatClient, client !== crashed, await client.state == .starting {
                starting = true
            } else {
                try await Task.sleep(for: .milliseconds(1))
            }
        }
        try #require(starting)
        app.chat.stop(chat)
        await sending.value
        #expect(app.chat.turn == nil && app.arbiter.holder == nil)
        #expect(roles(chat) == [.user], "the crashed reply went, and Stop didn't continue")
        #expect(await TestSupport.eventually { app.chatWorkerState == .idle }, "the new worker said ready")

        await app.chat.send("are you back?", in: chat)
        #expect(lastReply(chat)?.text == "You said: are you back?" && lastReply(chat)?.error == nil)
        await stopBoth(app)
    }

    /// A chat worker crash in the middle of a reply never touches the image queue: the user's batch, waiting for the
    /// reply's lease, carries on, and the chat restarts and answers.
    @Test func chatWorkerCrashLeavesImageQueueIntact() async throws {
        let (app, output) = try await makeApp(chatDelay: 0.1, imageDelay: 0.02)
        await downloadImageModel(app)
        let model = try #require(app.model("z-image-turbo"))
        let chat = app.chat.newChat(modelKey: Self.big)
        app.queue.enqueue((1...3).map { index in
            JobQueue.Job(model: model, lowRam: true, work: .generate(TestSupport.generate(into: output, name: "b\(index).png", steps: 10)))
        })
        #expect(await TestSupport.eventually { if case .step = app.queue.running?.phase { true } else { false } })
        let sending = Task { await app.chat.send("tell me about the night sea and its lighthouses", in: chat) }
        #expect(await TestSupport.eventually { replyStreaming(chat) })
        #expect(app.arbiter.holder?.isChat == true && app.queue.isWorking)
        await app.chatClient?.sendSignal(SIGKILL)
        await sending.value
        #expect(await TestSupport.eventually { app.queue.results.count == 3 && !app.queue.isWorking })
        #expect(app.queue.message == nil && app.workerState == .idle && !app.isCrashed)
        #expect(lastReply(chat)?.text == "You said: tell me about the night sea and its lighthouses")
        await stopBoth(app)
    }

    // MARK: Context

    /// A prompt over the context cap: the oldest messages are left out in one chunk (a note marks where), keeping the
    /// last user message, and the request is sent once more.
    @Test func contextFullDropsOldTurnsAndRetries() async throws {
        let (app, _) = try await makeApp()
        let chat = app.chat.newChat(modelKey: Self.big)
        chat.contextLimit = 256  // the worker's smallest cap; the fake counts words
        let store = app.chat.store
        let old = UUID()
        store.append(ChatMessage(role: .user, text: Array(repeating: "alpha", count: 150).joined(separator: " "), turnID: old), to: chat)
        store.append(ChatMessage(role: .assistant, text: Array(repeating: "beta", count: 150).joined(separator: " "), turnID: old), to: chat)

        await app.chat.send("hello", in: chat)
        #expect(roles(chat) == [.user, .assistant, .note, .user, .assistant])
        let transcript = chat.transcript
        #expect(transcript[2].text == "Older messages were left out to fit.")
        #expect(transcript.last?.text == "You said: hello" && transcript.last?.error == nil)
        let sent = ChatModel.payload(for: TestSupport.chatModel(Self.big), thread: chat)
        #expect(sent.map(\.role) == [.system, .user, .assistant] && sent[1].content == "hello", "the old turns stay out")
        let systemWords = ChatModel.defaultSystemPrompt.split(whereSeparator: \.isWhitespace).count
        #expect(app.chat.lastStats?.promptTokens == systemWords + 1)

        // Too long even alone: the error says so, after one retry.
        await app.chat.send(Array(repeating: "gamma", count: 300).joined(separator: " "), in: chat)
        let failed = try #require(chat.transcript.last)
        #expect(failed.kind == .assistant && failed.error?.contains("longer than the model's context") == true)
        await stopBoth(app)
    }

    // MARK: Downloads

    /// The chat's image model isn't downloaded: the tool result says so and nothing downloads. The card offers the
    /// download, which goes through the queue like Models → Download.
    @Test func notDownloadedImageModelAsksInsteadOfDownloading() async throws {
        let (app, _) = try await makeApp()
        let chat = app.chat.newChat(modelKey: Self.big)
        await app.chat.send("draw a lighthouse", in: chat)
        #expect(roles(chat) == [.user, .assistant, .tool, .assistant])
        let tool = chat.transcript[2]
        #expect(tool.text == #"{"ok":false,"error":"Z-Image Turbo isn't downloaded yet. Ask the user to download it (5.9 GB)."}"#)
        #expect(tool.downloadModel == "z-image-turbo" && tool.imagePaths.isEmpty)
        #expect(chat.transcript[3].text.hasPrefix("Here is what I made: {\"ok\":false"))
        #expect(app.model("z-image-turbo")?.defaultCheckpoint?.cached == false, "nothing downloaded")
        #expect(app.history.items().isEmpty && !app.queue.isWorking && app.queue.results.isEmpty)

        let offer = try #require(app.chat.downloadOffer(for: tool))
        #expect(offer.key == "z-image-turbo")
        app.chat.download(offer)
        #expect(await TestSupport.eventually { app.model("z-image-turbo")?.defaultCheckpoint?.cached == true && !app.queue.isWorking })
        #expect(app.chat.downloadOffer(for: tool) == nil, "downloaded now")
        await stopBoth(app)
    }

    // MARK: Transcripts

    /// Phi can't take tool turns: each call and its result become one line in the assistant's text, reasoning goes,
    /// and the replies of one turn merge. The system prompt without the tool takes the default's place.
    @Test func phiTranscriptFoldsToolTurns() throws {
        let store = ChatStore.inMemory()
        let chat = ChatThread(modelKey: Self.small, think: true, imageTool: true, systemPrompt: ChatModel.defaultSystemPrompt)
        store.insert(chat)
        let turn = UUID()
        store.append(ChatMessage(role: .user, text: "draw two cats", turnID: turn), to: chat)
        let calling = ChatMessage(role: .assistant, text: "Making them.", turnID: turn)
        calling.reasoning = "The user wants cats."
        calling.toolCalls = [ToolCallPayload(id: "call_1", name: "generate_image", arguments: ["prompt": "two cats on a sofa"])]
        store.append(calling, to: chat)
        let tool = ChatMessage(
            role: .tool, text: #"{"ok":true,"model":"z-image-turbo","images":[{"file":"a.png","width":1024,"height":1024,"seed":1},{"file":"b.png","width":1024,"height":1024,"seed":2}],"seconds":6.1}"#,
            turnID: turn)
        tool.toolCallID = "call_1"
        store.append(tool, to: chat)
        store.append(ChatMessage(role: .assistant, text: "Here they are.", turnID: turn), to: chat)
        let failing = ChatMessage(role: .assistant, text: "", turnID: turn)
        failing.toolCalls = [ToolCallPayload(id: "call_2", name: "generate_image", arguments: ["prompt": "a dog"])]
        store.append(failing, to: chat)
        let refused = ChatMessage(role: .tool, text: ImageTool.failureText("Z-Image Turbo isn't downloaded yet."), turnID: turn)
        refused.toolCallID = "call_2"
        store.append(refused, to: chat)
        store.append(ChatMessage(role: .user, text: "thanks", turnID: UUID()), to: chat)

        let phi = TestSupport.chatModel(Self.small)
        let sent = ChatModel.payload(for: phi, thread: chat)
        #expect(sent.map(\.role) == [.system, .user, .assistant, .user])
        #expect(sent[0].content == ChatModel.plainSystemPrompt, "Phi gets no tools, so the default prompt doesn't name one")
        #expect(sent[2].content == "Making them.\nMade 2 images: two cats on a sofa (a.png, b.png)\n\nHere they are.\n\nCouldn't make an image: a dog (Z-Image Turbo isn't downloaded yet.)")
        #expect(sent.allSatisfy { $0.toolCalls == nil && $0.toolCallId == nil && $0.reasoningContent == nil })

        // An edited system prompt is the user's: it goes as written, and an empty one not at all.
        chat.systemPrompt = "Be brief."
        #expect(ChatModel.payload(for: phi, thread: chat).first?.content == "Be brief.")
        chat.systemPrompt = "  "
        #expect(ChatModel.payload(for: phi, thread: chat).first?.role == .user)

        // The big model takes the same transcript as it is.
        chat.systemPrompt = ChatModel.defaultSystemPrompt
        let full = ChatModel.payload(for: TestSupport.chatModel(Self.big), thread: chat)
        #expect(full.map(\.role) == [.system, .user, .assistant, .tool, .assistant, .assistant, .tool, .user])
        #expect(full[0].content == ChatModel.defaultSystemPrompt)
    }

    /// Ids repeat in chats saved before they were made unique (each worker session counts from `call_1`): each folded
    /// line takes the result that follows its own call.
    @Test func phiFoldPairsRepeatedCallIDsWithTheirOwnResults() throws {
        let store = ChatStore.inMemory()
        let chat = ChatThread(modelKey: Self.small, think: true, imageTool: true, systemPrompt: ChatModel.defaultSystemPrompt)
        store.insert(chat)
        func turn(_ ask: String, prompt: String, result: String) {
            let id = UUID()
            store.append(ChatMessage(role: .user, text: ask, turnID: id), to: chat)
            let calling = ChatMessage(role: .assistant, text: "", turnID: id)
            calling.toolCalls = [ToolCallPayload(id: "call_1", name: "generate_image", arguments: ["prompt": .string(prompt)])]
            store.append(calling, to: chat)
            let tool = ChatMessage(role: .tool, text: result, turnID: id)
            tool.toolCallID = "call_1"
            store.append(tool, to: chat)
            store.append(ChatMessage(role: .assistant, text: "Done.", turnID: id), to: chat)
        }
        turn("draw a cat", prompt: "a cat", result: ImageTool.failureText("It broke."))
        turn(
            "draw a dog", prompt: "a dog",
            result: ImageTool.resultText(
                model: "z-image-turbo", images: [.init(file: "dog.png", width: 1024, height: 1024, seed: 1)], seconds: 6))
        let sent = ChatModel.payload(for: TestSupport.chatModel(Self.small), thread: chat)
        #expect(sent.map(\.role) == [.system, .user, .assistant, .user, .assistant])
        #expect(sent[2].content == "Couldn't make an image: a cat (It broke.)\n\nDone.")
        #expect(sent[4].content == "Made an image: a dog (dog.png)\n\nDone.")
    }

    /// Reasoning goes back only for the replies after the last user message (the current tool loop), and only to a
    /// model that thinks.
    @Test func reasoningOnlyForCurrentToolLoop() throws {
        let store = ChatStore.inMemory()
        let chat = ChatThread(modelKey: Self.big, think: true, imageTool: true, systemPrompt: ChatModel.defaultSystemPrompt)
        store.insert(chat)
        let first = UUID(), second = UUID()
        store.append(ChatMessage(role: .user, text: "hi", turnID: first), to: chat)
        let earlier = ChatMessage(role: .assistant, text: "Hello!", turnID: first)
        earlier.reasoning = "A greeting."
        store.append(earlier, to: chat)
        store.append(ChatMessage(role: .user, text: "draw a cat", turnID: second), to: chat)
        let calling = ChatMessage(role: .assistant, text: "", turnID: second)
        calling.reasoning = "The user wants a cat."
        calling.toolCalls = [ToolCallPayload(id: "call_7", name: "generate_image", arguments: ["prompt": "a cat"])]
        store.append(calling, to: chat)
        let tool = ChatMessage(role: .tool, text: #"{"ok":true}"#, turnID: second)
        tool.toolCallID = "call_7"
        store.append(tool, to: chat)

        let sent = ChatModel.payload(for: TestSupport.chatModel(Self.big), thread: chat)
        #expect(sent.map(\.role) == [.system, .user, .assistant, .user, .assistant, .tool])
        #expect(sent[2].content == "Hello!" && sent[2].reasoningContent == nil, "an earlier turn's reasoning stays out")
        #expect(sent[4].reasoningContent == "The user wants a cat." && sent[4].content == "")
        #expect(sent[4].toolCalls?.first?.id == "call_7" && sent[5].toolCallId == "call_7")

        var plain = TestSupport.chatModel(Self.big)
        plain.thinking = false
        #expect(ChatModel.payload(for: plain, thread: chat).allSatisfy { $0.reasoningContent == nil })
    }

    // MARK: The tool

    @Test func imageToolArgumentsBecomeJobs() throws {
        let folder = try TestSupport.temporaryDirectory()
        let model = TestSupport.model(sizeMultiple: 16)
        let owner = JobQueue.Owner.chat(UUID())
        func jobs(_ arguments: [String: JSONValue]) -> Swift.Result<[JobQueue.Job], ImageTool.ToolArgumentError> {
            ImageTool.jobs(arguments: arguments, model: model, lowRam: true, outputFolder: folder, taken: [], owner: owner)
        }

        let one = try jobs(["prompt": "a lighthouse"]).get()
        #expect(one.count == 1 && one[0].owner == owner && one[0].lowRam)
        let params = try #require(one[0].generateParams)
        #expect(params.width == 1024 && params.height == 1024 && params.steps == nil && params.guidance == nil)
        #expect(params.prompt == "a lighthouse" && params.initImage == nil && params.outputPath.hasPrefix(folder.path))

        let four = try jobs(["prompt": "a lighthouse", "width": 1000, "height": "770", "seed": 42, "count": 9]).get()
        #expect(four.count == 4, "count is clamped to 4")
        #expect(four.compactMap(\.generateParams).map(\.seed) == [42, 43, 44, 45])
        #expect(four.allSatisfy { $0.generateParams?.width == 1008 && $0.generateParams?.height == 768 }, "snapped to 16")
        #expect(Set(four.map(\.outputPath)).count == 4, "each its own file")
        #expect(try jobs(["prompt": "x", "count": 0]).get().count == 1)
        #expect(try jobs(["prompt": "x", "width": 99999]).get().first?.generateParams?.width == 2048, "clamped")

        func refusal(_ arguments: [String: JSONValue]) -> String? {
            if case .failure(let error) = jobs(arguments) { return error.message }
            return nil
        }
        #expect(refusal([:]) == "prompt is missing")
        #expect(refusal(["prompt": "  "]) == "prompt is empty")
        #expect(refusal(["prompt": 3]) == "prompt must be text")
        #expect(refusal(["prompt": "x", "width": "wide"]) == "width must be a number")
        #expect(refusal(["prompt": "x", "seed": 1.5]) == "seed must be a whole number")
        #expect(refusal(["prompt": "x", "seed": -1]) == "seed must be between 0 and 4294967295")
        #expect(refusal(["prompt": "x", "count": true]) == "count must be a number")

        #expect(ImageTool.schema.jsonText == """
            {"type":"function","function":{"name":"generate_image","description":"Make an image on the user's Mac with the local image model. Returns the saved file names.","parameters":{"type":"object","properties":{"prompt":{"type":"string","description":"A vivid, detailed description of the image."},"width":{"type":"integer","description":"Width in pixels (default 1024)."},"height":{"type":"integer","description":"Height in pixels (default 1024)."},"seed":{"type":"integer","description":"A seed to repeat a result."},"count":{"type":"integer","description":"How many images, 1 to 4 (default 1)."}},"required":["prompt"]}}}
            """)
        #expect(ImageTool.resultText(
            model: "z-image-turbo", images: [.init(file: "a.png", width: 1024, height: 768, seed: 7)], seconds: 6.14)
            == #"{"ok":true,"model":"z-image-turbo","images":[{"file":"a.png","width":1024,"height":768,"seed":7}],"seconds":6.1}"#)
        #expect(ImageTool.failureText("It broke.") == #"{"ok":false,"error":"It broke."}"#)
    }

    /// The tool result reads back for the image card: the images, the time and the error, or nothing for text that
    /// isn't a result (the limit text).
    @Test func toolResultsReadBackForTheCard() throws {
        let made = ImageTool.Made(file: "a.png", width: 1024, height: 768, seed: 7)
        let text = ImageTool.resultText(model: "z-image-turbo", images: [made], seconds: 6.14, failures: ["It broke."])
        let parsed = try #require(ImageTool.ToolResult(text: text))
        #expect(parsed.ok && parsed.images == [made] && parsed.seconds == 6.1 && parsed.model == "z-image-turbo")
        #expect(parsed.error == "1 of 2 images failed: It broke.")
        let failed = try #require(ImageTool.ToolResult(text: ImageTool.failureText("Z-Image Turbo isn't downloaded yet.")))
        #expect(!failed.ok && failed.error == "Z-Image Turbo isn't downloaded yet." && failed.images.isEmpty)
        #expect(ImageTool.ToolResult(text: ChatModel.limitText) == nil)
    }

    // MARK: The Worker menu, the banner and quitting (Task 16)

    /// Unload Chat Model: only with a model loaded and no reply under way. The worker keeps running.
    @Test func unloadChatModelOnlyWhenIdle() async throws {
        let (app, _) = try await makeApp(chatDelay: 0.1)
        #expect(!app.canUnloadChat)
        let chat = app.chat.newChat(modelKey: Self.big)
        let sending = Task { await app.chat.send("tell me a long story about the sea and the keeper", in: chat) }
        #expect(await TestSupport.eventually { replyStreaming(chat) })
        #expect(app.chatLoaded != nil && !app.canUnloadChat, "not while it answers")
        await app.unloadChatModel()
        #expect(app.chatLoaded != nil && app.chat.turn != nil, "the reply carries on")
        await sending.value
        #expect(await TestSupport.eventually { app.chatWorkerState == .idle })
        #expect(app.canUnloadChat)
        await app.unloadChatModel()
        #expect(app.chatLoaded == nil && app.chatWorkerState.isRunning && !app.canUnloadChat)
        #expect(lastReply(chat)?.error == nil)
        await stopBoth(app)
    }

    /// Restart Chat Worker (banner, menu) during a reply: the turn stops (it doesn't restart the worker as well, and no
    /// error is shown), and a new worker answers the next message.
    @Test func restartChatWorkerByUserStopsTheTurnFirst() async throws {
        let (app, _) = try await makeApp(chatDelay: 0.1)
        let chat = app.chat.newChat(modelKey: Self.big)
        let sending = Task { await app.chat.send("tell me a long story about the sea and the keeper", in: chat) }
        #expect(await TestSupport.eventually { replyStreaming(chat) })
        let pid = try #require(await app.chatClient?.pid)
        await app.restartChatWorkerByUser()
        await sending.value
        #expect(app.chat.turn == nil && app.arbiter.holder == nil)
        #expect(lastReply(chat)?.error == nil, "stopped by the user, not failed")
        #expect(app.chatWorkerState.isRunning && !app.isChatCrashed)
        let newPID = try #require(await app.chatClient?.pid)
        #expect(newPID != pid && kill(pid, 0) != 0, "one new worker, the old one gone")
        await app.chat.send("hello", in: chat)
        #expect(lastReply(chat)?.text == "You said: hello")
        await stopBoth(app)
    }

    /// Restart Chat Worker while the chat's images are made: the turn isn't using the chat worker, so it keeps its
    /// images and answers on the new worker.
    @Test func restartingTheChatWorkerDuringTheChatsImagesKeepsThem() async throws {
        let (app, _) = try await makeApp(imageDelay: 0.2)
        await downloadImageModel(app)
        let chat = app.chat.newChat(modelKey: Self.big)
        let sending = Task { await app.chat.send("draw a cat", in: chat) }
        #expect(await TestSupport.eventually {
            if case .step = app.queue.running?.phase, app.queue.running?.job.owner == .chat(chat.id) { return true }
            return false
        })
        let pid = try #require(await app.chatClient?.pid)
        await app.restartChatWorkerByUser()
        await sending.value
        #expect(roles(chat) == [.user, .assistant, .tool, .assistant])
        #expect(chat.transcript[2].imagePaths.count == 1)
        #expect(lastReply(chat)?.error == nil && lastReply(chat)?.text.hasPrefix("Here is what I made") == true)
        let newPID = try #require(await app.chatClient?.pid)
        #expect(newPID != pid && kill(pid, 0) != 0, "a new worker answered")
        await stopBoth(app)
    }

    /// A message sent while the chat worker is still starting (the Chat screen starts it when it opens) waits for its
    /// `ready`, rather than failing after the short wait for a worker still busy with an earlier reply.
    @Test func messageSentWhileTheChatWorkerStartsWaitsForReady() async throws {
        let (app, _) = try await makeApp()
        app.chatUnloadTimeout = .milliseconds(20)
        let chat = app.chat.newChat(modelKey: Self.big)
        let starting = Task { await app.startChatWorker() }
        #expect(await TestSupport.eventually(within: .seconds(10)) { app.chatWorkerState == .starting })
        await app.chat.send("hello", in: chat)
        await starting.value
        #expect(lastReply(chat)?.error == nil)
        #expect(lastReply(chat)?.text == "You said: hello")
        await stopBoth(app)
    }

    /// A message sent while an unload is cut short (the worker doesn't answer in time, so it is killed) streams on the
    /// worker that then loads its model, not on the killed one: no crash restart, no third worker.
    @Test func messageDuringAKilledUnloadStreamsOnTheWorkerThatLoaded() async throws {
        let (app, _) = try await makeApp(chatDelay: 0.5)  // the fake's unload takes one step
        let chat = app.chat.newChat(modelKey: Self.big)
        chat.think = false
        await app.chat.send("hi", in: chat)
        #expect(lastReply(chat)?.error == nil)
        #expect(await TestSupport.eventually { app.chatWorkerState == .idle && app.canUnloadChat })
        app.chatUnloadTimeout = .milliseconds(100)
        let first = try #require(app.chatClient)
        let unloading = Task { await app.unloadChatModel() }
        #expect(await TestSupport.eventually { app.chatWorkerState == .busy }, "the unload runs")
        app.chatUnloadTimeout = .seconds(5)
        let sending = Task { await app.chat.send("again", in: chat) }
        #expect(await TestSupport.eventually { app.chatClient != nil && app.chatClient !== first })
        let second = try #require(app.chatClient)
        await sending.value
        await unloading.value
        #expect(app.chatClient === second, "the worker that loaded the model answered")
        #expect(lastReply(chat)?.text == "You said: again" && lastReply(chat)?.error == nil)
        await stopBoth(app)
    }

    /// Settings' Restart Workers to Apply: the worker folder and the engine are both workers', so a running chat worker
    /// restarts too. A stopped one stays stopped.
    @Test func restartWorkersToApplyRestartsTheChatWorkerToo() async throws {
        let (app, _) = try await makeApp()
        await app.startWorker()
        await app.restartWorkersToApply()
        #expect(app.workerState.isRunning && app.chatClient == nil && app.chatWorkerState == .stopped)

        await app.startChatWorker()
        let imagePID = try #require(await app.client?.pid)
        let chatPID = try #require(await app.chatClient?.pid)
        await app.restartWorkersToApply()
        let newImagePID = try #require(await app.client?.pid)
        let newChatPID = try #require(await app.chatClient?.pid)
        #expect(newImagePID != imagePID && newChatPID != chatPID)
        #expect(kill(imagePID, 0) != 0 && kill(chatPID, 0) != 0, "the old workers are gone")
        #expect(app.chatWorkerState.isRunning && !app.isChatCrashed)
        await stopBoth(app)
    }

    /// New Chat takes the latest chat's model only while it is installed; otherwise the first installed one.
    /// Saved chats keep the prompt they were made with, so one made with an earlier default would keep calling the
    /// tool unasked (RECON §17). Opening the chats moves those to today's default; an edited prompt stays as written.
    @Test func savedChatsWithAnEarlierDefaultPromptGetTheCurrentOne() throws {
        let store = ChatStore.inMemory()
        let made = Date(timeIntervalSince1970: 1_800_000_000)
        let earlier = try #require(ChatModel.earlierDefaultSystemPrompts.first)
        #expect(earlier != ChatModel.defaultSystemPrompt)
        let old = ChatThread(modelKey: Self.big, think: true, imageTool: true, systemPrompt: earlier, created: made)
        let edited = ChatThread(modelKey: Self.big, think: true, imageTool: true, systemPrompt: "Talk like a pirate.", created: made)
        store.insert(old)
        store.insert(edited)
        store.save()

        let chat = ChatModel(store: store)
        #expect(chat.chats.count == 2)
        #expect(old.systemPrompt == ChatModel.defaultSystemPrompt && edited.systemPrompt == "Talk like a pirate.")
        let saved = try #require(store.threads().first { $0.id == old.id })
        #expect(saved.systemPrompt == ChatModel.defaultSystemPrompt)
        #expect(saved.updated == made, "the chat list (sorted by updated) keeps its order")

        // The default rule still applies to it: without a tool the plain prompt goes instead.
        let payload = ChatModel.payload(for: TestSupport.chatModel(Self.small), thread: old)
        #expect(payload.first?.content == ChatModel.plainSystemPrompt)
    }

    @Test func newChatSkipsALatestModelThatIsNoLongerInstalled() async throws {
        let (app, _) = try await makeApp()
        app.chat.newChat(modelKey: Self.big)
        let builtin = try #require(TestSupport.ChatFolder.builtins[Self.big])
        try FileManager.default.removeItem(at: app.settings.customModelsFolder.appending(path: builtin.folder))
        await app.library.refresh()
        #expect(app.chat.chatModels.map(\.key) == [Self.small])
        #expect(app.chat.newChat(modelKey: nil).modelKey == Self.small)
        #expect(app.chat.newChat(modelKey: Self.big).modelKey == Self.big, "a model asked for by name stays")
    }

    /// A chat model that doesn't fit beside the loaded image model unloads it first, and the chat's status line says
    /// so for the rest of the turn (the turn's note), as the status bar does (spec E).
    @Test func makingRoomForTheChatModelShowsInTheChat() async throws {
        let (app, output) = try await makeApp(chatDelay: 0.05)
        await app.startWorker()
        let qwen = try #require(app.model("qwen-image-2.1-turbo"))
        let params = TestSupport.generate(into: output, name: "q.png", steps: 2, width: 256, height: 256)
        app.queue.enqueue([JobQueue.Job(model: qwen, lowRam: true, work: .generate(params))])
        #expect(await TestSupport.eventually { app.queue.results.count == 1 && !app.queue.isWorking })
        #expect(app.loaded?.key == qwen.key)

        let chat = app.chat.newChat(modelKey: Self.big)
        let label = try #require(app.chat.chatModels.first { $0.key == Self.big }?.label)
        let sending = Task { await app.chat.send("tell me a story about the sea and the keeper", in: chat) }
        #expect(await TestSupport.eventually { replyStreaming(chat) })
        #expect(app.chat.turn?.note == "Unloaded \(qwen.label) to make room for \(label).")
        #expect(app.statusNote == app.chat.turn?.note, "the status bar says so too")
        await sending.value
        #expect(app.chat.turn == nil && app.loaded == nil)

        // Nothing to make room for: no note.
        let next = Task { await app.chat.send("hello again", in: chat) }
        #expect(await TestSupport.eventually { app.chat.turn != nil })
        #expect(app.chat.turn?.note == nil)
        await next.value
        await stopBoth(app)
    }

    /// The composer's rules are `send`'s: an empty message, another chat answering and a deleted chat each say why,
    /// and `send` does nothing then.
    @Test func sendProblemFollowsTheRulesOfSend() async throws {
        let (app, _) = try await makeApp(chatDelay: 0.1)
        let chat = app.chat.newChat(modelKey: Self.big)
        let other = app.chat.newChat(modelKey: Self.big)
        #expect(app.chat.sendProblem(" \n ", in: chat) == "Write a message first.")
        #expect(app.chat.sendProblem("hello", in: chat) == nil)

        let sending = Task { await app.chat.send("tell me a long story about the sea and the keeper", in: chat) }
        #expect(await TestSupport.eventually { app.chat.turn != nil })
        #expect(app.chat.sendProblem("hello", in: other) == "Another chat is answering. Wait for it, or stop it.")
        await app.chat.send("hello", in: other)
        #expect(other.transcript.isEmpty, "nothing sent while another chat answers")
        app.chat.stop(chat)
        await sending.value

        app.chat.delete(other)
        #expect(app.chat.sendProblem("hello", in: other) == "This chat was deleted.")
        await stopBoth(app)
    }

    /// A reply's calls pair with the tool messages right after it, by id (ids can repeat across replies in chats saved
    /// before `uniqueCallID`): the transcript shows those results in their cards, and the request carries the same.
    @Test func resultsPairWithTheCallsRightBeforeThem() async throws {
        let (app, _) = try await makeApp()
        let chat = app.chat.newChat(modelKey: Self.big)
        let store = app.chat.store
        func reply(_ id: String) -> ChatMessage {
            let message = ChatMessage(role: .assistant, text: "", turnID: nil)
            message.toolCalls = [ToolCallPayload(id: id, name: ImageTool.name, arguments: ["prompt": "a lighthouse"])]
            return message
        }
        func result(_ id: String?, _ text: String) -> ChatMessage {
            let message = ChatMessage(role: .tool, text: text, turnID: nil)
            message.toolCallID = id
            return message
        }
        let messages = [
            ChatMessage(role: .user, text: "draw", turnID: nil), reply("call_1"), result("call_1", "first"),
            ChatMessage(role: .user, text: "again", turnID: nil), reply("call_1"), result("call_1", "second"),
            result("unreadable_1", "couldn't read it"),
        ]
        for message in messages { store.append(message, to: chat) }
        let transcript = chat.transcript
        #expect(ChatModel.results(after: 1, in: transcript).map(\.text) == ["first"])
        #expect(ChatModel.results(after: 4, in: transcript).map(\.text) == ["second", "couldn't read it"])
        let call = try #require(transcript[4].toolCalls.first)
        #expect(ChatModel.result(of: call, in: ChatModel.results(after: 4, in: transcript))?.text == "second")
        let paired = ChatModel.resultsPairedWithCalls(transcript)
        #expect(paired == [transcript[2].id, transcript[5].id], "the unreadable call's result shows on its own")
    }

    /// Quitting: the chat's turn stops (no restart, no error), then both workers stop and their processes are gone.
    @Test func quittingStopsTheTurnAndBothWorkers() async throws {
        let (app, _) = try await makeApp(chatDelay: 0.1)
        await app.startWorker()
        let chat = app.chat.newChat(modelKey: Self.big)
        let sending = Task { await app.chat.send("tell me a long story about the sea and the keeper", in: chat) }
        #expect(await TestSupport.eventually { replyStreaming(chat) })
        let chatPID = try #require(await app.chatClient?.pid)
        let imagePID = try #require(await app.client?.pid)
        await app.stopWorkers()
        await sending.value
        #expect(app.client == nil && app.chatClient == nil)
        #expect(app.workerState == .stopped && app.chatWorkerState == .stopped)
        #expect(app.chat.turn == nil && lastReply(chat)?.error == nil, "stopped, so no restart and no error")
        #expect(kill(chatPID, 0) != 0 && kill(imagePID, 0) != 0, "both processes are gone")
    }
}
