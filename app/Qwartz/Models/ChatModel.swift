import Foundation
import Observation

/// The Chat screen's state and the agent loop (spec F). A turn answers one user message:
///
/// 1. it takes the GPU lease for one `chat` request (`ComputeArbiter`), after any image job running now;
/// 2. it makes room (`AppModel.prepareForChat`), starts the chat worker if needed and loads the chat's model;
/// 3. it sends the whole transcript and streams the reply into an assistant message;
/// 4. it lets go of the lease as soon as the reply ends;
/// 5. if the reply ended with a tool call, it answers it, by making images through the shared `JobQueue` (behind the
///    user's jobs) or with the reason it can't, then goes back to 1 for the model to answer.
///
/// A chat worker crash restarts the worker once per turn; a prompt over the context cap leaves the oldest messages out
/// once; a model that keeps calling after the limit is refused twice, then the turn ends with an error. Stop ends the
/// reply (the lease goes at once), cancels the chat's image jobs and doesn't continue. One turn runs at a time.
@MainActor
@Observable
final class ChatModel {
    /// The turn under way.
    struct TurnState: Equatable {
        enum Phase: Equatable {
            /// An image job holds the GPU; the reply goes next.
            case waitingForGPU
            case startingWorker
            case loadingModel
            /// Reading the prompt, in tokens (only the part the prompt cache doesn't hold).
            case prefill(done: Int, total: Int)
            case thinking
            case answering
            /// The chat's images are being made.
            case makingImages(done: Int, total: Int)
            /// The chat's images wait behind the user's jobs.
            case waitingForImage
        }

        var chatID: UUID
        var phase: Phase
        var startedAt: Date
        /// What the turn did to make room, for the chat's status line: the image model it unloaded (spec E).
        var note: String?
    }

    /// The tool call a reply ended with (PROTOCOL.md: `tool_call`, `tool_call_error`).
    enum ToolRequest: Equatable, Sendable {
        case call(ToolCallPayload)
        /// A call the worker couldn't parse: the id of the placeholder call the reply holds for it, the model's text
        /// from the start marker on, and why.
        case unreadable(id: String, raw: String, reason: String)
    }

    /// Tool calls allowed per user message (spec F, Limits).
    static let maxToolCalls = 4
    /// The built-in chat model new chats use when none was used before.
    static let defaultModelKey = "deepseek-v4-qwen3.5-9b"

    /// The prompt new chats start with (editable per chat). RECON §17's evals measured it: the tool only when the user
    /// asks for an image, kept short because every chat prefills it.
    static let defaultSystemPrompt =
        "You are running locally in Qwartz, an image-generation app on the user's Mac. Use generate_image only when the user asks you to make an image, and give it a vivid, detailed prompt (subject, setting, lighting, style, composition); answer everything else in text. After the tool returns, describe what you made from its result; you can't see the image itself."
    /// Earlier defaults, latest first. A chat keeps its prompt, so `init` moves a chat still on one of these to today's.
    static let earlierDefaultSystemPrompts = [
        "You are running locally in Qwartz, an image-generation app on the user's Mac. You can make images with the generate_image tool: write a vivid, detailed prompt (subject, setting, lighting, style, composition). After the tool returns, describe what you made from its result; you can't see the image itself. Answer other questions directly.",
    ]
    /// What goes in the default prompt's place when the request has no tool (Phi, or the Image tool switched off):
    /// the default names a tool the model doesn't have. A prompt the user edited goes as written.
    static let plainSystemPrompt =
        "You are running locally in Qwartz, an image-generation app on the user's Mac. Answer the user's questions directly."
    static let leftOutNote = "Older messages were left out to fit."
    static let limitText = "Limit reached: at most 4 images per message. Tell the user what you made."
    /// Calls refused for the limit before the turn ends: a model that keeps calling would otherwise never stop.
    static let maxRefusals = 2
    static let keptCallingText =
        "The model kept asking for images after the limit of 4 per message, so Qwartz stopped it. Retry, or send a new message."
    /// Why an image the user stopped isn't in the tool result.
    static let stoppedImageText = "The user stopped this before the image was made."
    static func unreadableText(_ reason: String) -> String {
        "Couldn't read that tool call (\(reason)). Call generate_image again with a prompt."
    }

    @ObservationIgnored weak var app: AppModel?
    let store: ChatStore

    private(set) var chats: [ChatThread] = []
    var selectedID: UUID?
    private(set) var turn: TurnState?
    /// The figures of the last reply that ended.
    private(set) var lastStats: ChatDone?

    @ObservationIgnored private var active: Run?
    /// Chats deleted while their turn ran.
    @ObservationIgnored private var deleting: Set<UUID> = []

    /// One turn in progress: its task (cancelled by Stop), the chat worker it is talking to, and what it has used up.
    @MainActor
    private final class Run {
        let chatID: UUID
        let turnID: UUID
        var task: Task<Void, Never>?
        var stopped = false
        /// The chat worker while it loads or replies for this turn: Stop cancels that work.
        var client: WorkerClient?
        /// From taking the GPU lease for a reply to the reply's end: the turn is using the chat worker (or making room
        /// for it, starting it, loading its model).
        var replying = false
        /// The reply being streamed, once something has come.
        var reply: ChatMessage?
        /// The one automatic restart after a chat worker crash (spec F).
        var restarted = false
        /// The one retry after `context_full`.
        var leftOut = false
        /// Calls answered with the limit text in this run (`maxRefusals`).
        var refusals = 0

        init(chatID: UUID, turnID: UUID) {
            self.chatID = chatID
            self.turnID = turnID
        }
    }

    /// The app connects itself (`app`) after making this, as it does with `JobQueue`.
    init(store: ChatStore) {
        self.store = store
        chats = store.threads()
        let onEarlierDefault = chats.filter { Self.earlierDefaultSystemPrompts.contains($0.systemPrompt) }
        for chat in onEarlierDefault { chat.systemPrompt = Self.defaultSystemPrompt }
        if !onEarlierDefault.isEmpty { store.save() }
        selectedID = chats.first?.id
    }

    var selected: ChatThread? { chats.first { $0.id == selectedID } }

    /// The installed chat models, from the Models screen's scan of the models folder.
    var chatModels: [ChatModelInfo] { app?.library.scan?.chatModels.filter(\.installed) ?? [] }

    /// Any chat model the scan knows, installed or not.
    private func knownModel(_ key: String) -> ChatModelInfo? {
        app?.library.scan?.chatModels.first { $0.key == key }
    }

    func isRunning(_ chat: ChatThread) -> Bool { turn?.chatID == chat.id }

    // MARK: Chats

    /// A new chat with `modelKey`, else the model of the latest chat while it is installed, else the first installed
    /// one. Thinking and the image tool start on for a model that has them.
    @discardableResult
    func newChat(modelKey: String?) -> ChatThread {
        let installed = chatModels
        let latest = chats.first.map(\.modelKey).flatMap { key in installed.contains { $0.key == key } ? key : nil }
        let key = modelKey ?? latest ?? installed.first?.key ?? Self.defaultModelKey
        let model = installed.first { $0.key == key } ?? knownModel(key)
        let chat = ChatThread(
            modelKey: key, think: model?.thinking ?? true, imageTool: model?.tools ?? true,
            systemPrompt: Self.defaultSystemPrompt)
        store.insert(chat)
        store.save()
        chats.insert(chat, at: 0)
        selectedID = chat.id
        return chat
    }

    /// The chat answers with another model from its next message. The transcript is converted for it when sent.
    func switchModel(_ chat: ChatThread, to key: String) {
        guard !isRunning(chat), chat.modelKey != key else { return }
        chat.modelKey = key
        store.save()
    }

    /// Deletes the chat. One whose turn is running is stopped and goes when the turn has ended, so the turn never
    /// touches a deleted chat.
    func delete(_ chat: ChatThread) {
        chats.removeAll { $0.id == chat.id }
        if selectedID == chat.id { selectedID = chats.first?.id }
        if isRunning(chat) {
            deleting.insert(chat.id)
            stop(chat)
        } else {
            store.delete(chat)
        }
    }

    private func reloadChats() {
        chats = store.threads().filter { !deleting.contains($0.id) }
    }

    // MARK: Turns

    /// Why `draft` can't be sent in `chat` now, written for the user; nil when it can. `send` holds to the same rules.
    func sendProblem(_ draft: String, in chat: ChatThread) -> String? {
        if draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { return "Write a message first." }
        if turn != nil { return "Another chat is answering. Wait for it, or stop it." }
        if !chat.isLive || deleting.contains(chat.id) { return "This chat was deleted." }
        return nil
    }

    /// Sends a message and runs the turn to its end. Nothing happens while another turn runs.
    func send(_ text: String, in chat: ChatThread) async {
        guard sendProblem(text, in: chat) == nil else { return }
        let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let turnID = UUID()
        store.append(ChatMessage(role: .user, text: text, turnID: turnID), to: chat)
        if chat.title == ChatThread.untitled { chat.title = Self.title(from: text) }
        store.save()
        await runTurn(in: chat, turnID: turnID)
    }

    /// Runs the last message's turn again: after a reply that failed (which goes), or one that never came. Images
    /// already made stay, and so does the tool budget they used.
    func retry(_ chat: ChatThread) async {
        guard turn == nil, chat.isLive, let last = chat.transcript.last else { return }
        switch last.kind {
        case .assistant where last.error != nil:
            store.delete(last)
        case .user, .tool:
            break
        default:
            return
        }
        guard let user = chat.transcript.last(where: { $0.kind == .user }) else { return }
        await runTurn(in: chat, turnID: user.turnID ?? UUID())
    }

    /// Ends the chat's turn: the reply stops and lets go of the GPU at once, the chat's image jobs are cancelled, and
    /// the model isn't asked to continue.
    func stop(_ chat: ChatThread) {
        stop(chatID: chat.id)
    }

    /// Stops the turn under way, in whichever chat (quitting, Restart Chat Worker): it ends as Stop ends it, so it
    /// doesn't restart the chat worker or continue meanwhile.
    func stopTurn() {
        if let run = active { stop(chatID: run.chatID) }
    }

    /// Whether the turn under way is using the chat worker now (from taking the GPU lease for a reply to the reply's
    /// end), so a restart would cut it off. While it waits for the GPU or makes its images it isn't: it meets the new
    /// worker when it next needs one (`AppModel.ensureChatWorker` joins a restart).
    var isUsingChatWorker: Bool {
        guard let run = active else { return false }
        return run.replying && !run.stopped
    }

    private func stop(chatID: UUID) {
        guard let run = active, run.chatID == chatID, !run.stopped else { return }
        run.stopped = true
        run.task?.cancel()
        app?.queue.cancel(owner: .chat(chatID))
        if let client = run.client {
            Task { await client.cancelActiveWork() }
        }
    }

    private func runTurn(in chat: ChatThread, turnID: UUID) async {
        let run = Run(chatID: chat.id, turnID: turnID)
        active = run
        turn = TurnState(chatID: chat.id, phase: .waitingForGPU, startedAt: .now)
        let task = Task { [weak self] () -> Void in
            await self?.agentLoop(chat, run: run)
        }
        run.task = task
        await task.value
        if active === run { active = nil }
        turn = nil
        if deleting.remove(chat.id) != nil {
            store.delete(chat)
        } else if chat.isLive {
            chat.updated = .now
            store.save()
        }
        reloadChats()
    }

    private func setPhase(_ phase: TurnState.Phase) {
        turn?.phase = phase
    }

    /// How one `chat` request ended.
    private enum Generation {
        /// The reply ended; with the tool call it ended with, if any.
        case done([ToolRequest])
        case stopped
        /// A problem to show on the reply, written for the user.
        case failed(String)
        /// The chat worker exited, or was found gone.
        case crashed(String)
        case contextFull(WorkerFailure)
    }

    private func agentLoop(_ chat: ChatThread, run: Run) async {
        while !run.stopped, chat.isLive {
            guard let model = await chatModel(for: chat) else {
                let label = knownModel(chat.modelKey)?.label ?? chat.modelKey
                showError("\(label) isn't installed. Install it on the Models screen, or choose another model for this chat.", in: chat, run: run)
                return
            }
            switch await generate(chat, model: model, run: run) {
            case .stopped:
                return
            case .failed(let message):
                showError(message, in: chat, run: run)
                return
            case .crashed(let summary):
                if let reply = run.reply {
                    store.delete(reply)  // it starts over
                    run.reply = nil
                }
                // Stopped: no restart. The next message restarts the crashed worker.
                guard !run.stopped, let app else { return }
                guard !run.restarted else {
                    showError(
                        "\(summary) The chat worker stopped twice while answering this message. Restart it, then Retry.",
                        in: chat, run: run)
                    return
                }
                run.restarted = true
                // In a task of its own, like the other worker calls: Stop cancels the turn's task, and a start cut
                // short would leave the new worker starting for good.
                await Task { @MainActor in await app.restartChatWorker() }.value
            case .contextFull(let failure):
                if let reply = run.reply, reply.text.isEmpty, (reply.reasoning ?? "").isEmpty, reply.toolCalls.isEmpty {
                    store.delete(reply)
                    run.reply = nil
                }
                guard !run.leftOut, let tokens = failure.promptTokens, let limit = failure.limit,
                    leaveOutOlderMessages(in: chat, promptTokens: tokens, limit: limit)
                else {
                    showError(
                        "\(failure.message) Start a new chat, or raise the context limit in the chat's settings.", in: chat,
                        run: run)
                    return
                }
                run.leftOut = true
            case .done(let requests):
                run.reply = nil
                guard !requests.isEmpty else { return }
                for request in requests {
                    if Self.toolCallsUsed(in: chat) >= Self.maxToolCalls { run.refusals += 1 }
                    guard await answer(request, in: chat, turnID: run.turnID) else { return }
                }
                // Tools stay in the request after the limit (spec F), so a model may keep calling: end it here.
                guard run.refusals < Self.maxRefusals else {
                    showError(Self.keptCallingText, in: chat, run: run)
                    return
                }
            }
        }
    }

    /// The chat's model, reading the models folder again if the scan doesn't know it yet.
    private func chatModel(for chat: ChatThread) async -> ChatModelInfo? {
        if let model = chatModels.first(where: { $0.key == chat.modelKey }) { return model }
        await app?.library.refresh()
        return chatModels.first { $0.key == chat.modelKey }
    }

    /// One `chat` request, holding the GPU lease from before the model loads until the reply ends.
    private func generate(_ chat: ChatThread, model: ChatModelInfo, run: Run) async -> Generation {
        guard let app else { return .stopped }
        setPhase(.waitingForGPU)
        let lease: ComputeArbiter.Lease
        do {
            lease = try await app.arbiter.acquire(.chat(run.turnID))
        } catch {
            return .stopped
        }
        run.replying = true
        defer {
            run.client = nil
            run.replying = false
            lease.release()
        }
        if let note = await app.prepareForChat(model) { turn?.note = note }
        guard !run.stopped else { return .stopped }
        do {
            // Starting the worker and loading run to their end even when Stop comes meanwhile (a start can't be cut
            // short cleanly; Stop cancels a load in the worker).
            if app.chatWorkerState == .starting || !app.chatWorkerState.isRunning { setPhase(.startingWorker) }
            let client = try await Self.shielded { try await app.ensureChatWorker() }
            guard !run.stopped else { return .stopped }
            // A reply cancelled by an earlier Stop may still be ending. Stop meanwhile cancels it and ends the wait.
            run.client = client
            let settled = await app.settleChatWorker()
            guard !run.stopped else { return .stopped }
            guard settled else {
                return .failed("The chat worker is still busy with an earlier reply. Restart it, then Retry.")
            }
            if app.chatLoaded?.key != model.key { setPhase(.loadingModel) }
            // The worker that holds the model now: a new one if the first went meanwhile (an unload that didn't
            // answer in time kills it), and the reply goes to that one.
            let loaded = try await Self.shielded { try await app.ensureChatLoaded(model) }
            run.client = loaded
            guard !run.stopped else { return .stopped }
            return try await stream(chat, model: model, client: loaded, run: run)
        } catch {
            return generation(for: error, run: run)
        }
    }

    /// Runs `work` in a task of its own, so that cancelling the turn's task doesn't cut it short.
    private static func shielded<T: Sendable>(_ work: @escaping @MainActor () async throws -> T) async throws -> T {
        try await Task { @MainActor in try await work() }.value
    }

    private func generation(for error: any Error, run: Run) -> Generation {
        if run.stopped { return .stopped }
        switch error {
        case is JobCancelled, is CancellationError:
            return .stopped
        case WorkerError.exited(let exit):
            return .crashed(exit.summary.replacingOccurrences(of: "The worker", with: "The chat worker"))
        case WorkerError.notRunning:
            return .crashed("The chat worker isn't running.")
        case WorkerError.failed(let failure) where failure.code == "context_full":
            return .contextFull(failure)
        default:
            return .failed(error.localizedDescription)
        }
    }

    /// Sends the transcript and streams the reply into the chat.
    private func stream(_ chat: ChatThread, model: ChatModelInfo, client: WorkerClient, run: Run) async throws -> Generation {
        guard let app else { return .stopped }
        let tools = model.tools && chat.imageTool
        let think = model.thinking && chat.think
        // The chat's settings, as typed: kept within the worker's ranges (temperature ≥ 0, top_p 0 … 1).
        let temperature = chat.temperature.flatMap { $0.isFinite ? max($0, 0) : nil }
        let topP = chat.topP.flatMap { $0.isFinite ? min(max($0, 0), 1) : nil }
        let sampling = temperature == nil && topP == nil ? nil : ChatSampling(temperature: temperature, topP: topP)
        let maxTokens = min(max(chat.maxTokens ?? model.maxTokens, 1), 32768)
        let contextLimit = min(max(chat.contextLimit ?? app.chatLoaded?.contextLimit ?? model.contextLimit, 256), 131_072)
        let params = ChatParams(
            model: model.key, messages: Self.payload(for: model, thread: chat), tools: tools ? [ImageTool.schema] : nil,
            think: think, sampling: sampling, maxTokens: maxTokens, contextLimit: contextLimit,
            cacheKey: "\(chat.id.uuidString):\(model.key)")
        app.noteChatActivity()
        let job = try await client.send(.chat(params))
        var done: ChatDone?
        var requests: [ToolRequest] = []
        var reasoningStarted: Date?
        func reply() -> ChatMessage {
            if let reply = run.reply { return reply }
            let message = ChatMessage(role: .assistant, text: "", turnID: run.turnID)
            store.append(message, to: chat)
            run.reply = message
            return message
        }
        for try await event in job.events {
            switch event {
            case .promptProgress(let done, let total):
                setPhase(.prefill(done: done, total: total))
            case .chatDelta("reasoning", let text):
                let message = reply()
                message.reasoning = (message.reasoning ?? "") + text
                reasoningStarted = reasoningStarted ?? .now
                setPhase(.thinking)
            case .chatDelta(_, let text):
                let message = reply()
                if let reasoningStarted, message.reasoningSeconds == nil {
                    message.reasoningSeconds = Date.now.timeIntervalSince(reasoningStarted)
                }
                message.text += text
                setPhase(.answering)
            case .toolCall(let callID, let name, let arguments):
                let call = ToolCallPayload(id: Self.uniqueCallID(callID, in: chat), name: name, arguments: arguments)
                reply().toolCalls.append(call)
                requests.append(.call(call))
            case .toolCallError(let raw, let reason):
                // A placeholder call for its result to answer: the result then follows a call, as templates expect
                // (PROTOCOL.md, `tool_call_error`).
                let call = ToolCallPayload(id: Self.freshCallID(in: chat), name: ImageTool.name, arguments: [:])
                reply().toolCalls.append(call)
                requests.append(.unreadable(id: call.id, raw: raw, reason: reason))
            case .chatDone(let finished):
                done = finished
            default:
                break
            }
        }
        // Stop cancels this task, which ends the stream early; the worker still ends the reply on its own.
        guard let done else {
            return run.stopped ? .stopped : .failed("The chat worker ended the reply without finishing it. Retry.")
        }
        lastStats = done
        app.noteChatActivity()
        let message = run.reply ?? (done.finishReason == "cancelled" ? nil : reply())
        if let message {
            message.stats = done
            if let reasoningStarted, message.reasoningSeconds == nil {
                message.reasoningSeconds = Date.now.timeIntervalSince(reasoningStarted)
            }
        }
        store.save()
        switch done.finishReason {
        case "cancelled":
            return run.stopped ? .stopped : .failed("The reply was cancelled before it finished. Retry.")
        case "length":
            return .failed(
                "The reply reached its length limit (\(maxTokens) tokens) and was cut off. Retry, or raise the reply limit in the chat's settings.")
        case "tool_calls":
            return .done(requests)
        default:
            return .done([])
        }
    }

    /// Puts `message` on the turn's reply (a new one if none came), for Retry.
    private func showError(_ message: String, in chat: ChatThread, run: Run) {
        guard chat.isLive else { return }
        let reply = run.reply ?? ChatMessage(role: .assistant, text: "", turnID: run.turnID)
        if run.reply == nil { store.append(reply, to: chat) }
        reply.error = message
        run.reply = nil
        store.save()
    }

    // MARK: Tools

    /// The id a call is kept under. The worker's ids are unique only within its session (the fake engine's count from
    /// `call_1` in each), and a chat outlives sessions (a relaunch, a crash restart): an id the chat already holds is
    /// replaced by a fresh one, so each result pairs with its own call. The tool message and the next request carry
    /// the same id.
    static func uniqueCallID(_ id: String, in chat: ChatThread) -> String {
        callIDs(in: chat).contains(id) ? freshCallID(in: chat) : id
    }

    /// A new tool-call id for `chat`: 9 random ASCII letters or digits that none of its messages holds. That is the
    /// shape of the mlx-lm engine's ids (PROTOCOL.md, `tool_call`), because Mistral's templates refuse any other id,
    /// in a call and in its result.
    static func freshCallID(in chat: ChatThread) -> String {
        let taken = callIDs(in: chat)
        while true {
            let id = String((0..<9).map { _ in callIDCharacters[Int.random(in: 0..<callIDCharacters.count)] })
            if !taken.contains(id) { return id }
        }
    }

    private static let callIDCharacters = Array("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")

    /// The tool-call ids `chat` holds: its replies' calls and its results'.
    private static func callIDs(in chat: ChatThread) -> Set<String> {
        Set(chat.transcript.flatMap { $0.toolCalls.map(\.id) + [$0.toolCallID].compactMap { $0 } })
    }

    /// How many tool calls the last user message has used: the tool results after it. Images already made stay
    /// counted through a Retry.
    static func toolCallsUsed(in chat: ChatThread) -> Int {
        let transcript = chat.transcript
        let start = transcript.lastIndex { $0.kind == .user }.map { $0 + 1 } ?? 0
        return transcript[start...].filter { $0.kind == .tool }.count
    }

    /// Answers one tool call with a tool message (step 5): the limit text once 4 calls were made for this user message,
    /// the reason for a call that couldn't be read, or the images made. False when the turn was stopped meanwhile.
    func answer(_ request: ToolRequest, in chat: ChatThread, turnID: UUID) async -> Bool {
        let used = Self.toolCallsUsed(in: chat)
        let result = ChatMessage(role: .tool, text: "", turnID: turnID)
        switch request {
        case .call(let call): result.toolCallID = call.id
        case .unreadable(let id, _, _): result.toolCallID = id
        }
        store.append(result, to: chat)
        defer { store.save() }
        guard used < Self.maxToolCalls else {
            result.text = Self.limitText
            return true
        }
        switch request {
        case .unreadable(_, _, let reason):
            result.text = Self.unreadableText(reason)
            return true
        case .call(let call) where call.name != ImageTool.name:
            result.text = ImageTool.failureText("There is no tool named \(call.name). Use \(ImageTool.name).")
            return true
        case .call(let call):
            return await makeImages(call, result: result, chat: chat)
        }
    }

    /// The images of one `generate_image` call, with the image model from Settings → Chat. A model that isn't
    /// downloaded is never downloaded here: the result says so, and the card offers the download.
    private func makeImages(_ call: ToolCallPayload, result: ChatMessage, chat: ChatThread) async -> Bool {
        guard let app, active?.stopped != true else { return stoppedResult(result) }
        let key = app.settings.chatImageModel
        do {
            _ = try await Self.shielded { try await app.ensureWorker() }
        } catch {
            result.text = ImageTool.failureText("The image worker isn't running: \(error.localizedDescription)")
            return true
        }
        guard active?.stopped != true else { return stoppedResult(result) }
        guard let model = app.model(key) else {
            result.text = ImageTool.failureText("The image model \(key) isn't available. The user can choose another in Settings.")
            return true
        }
        if app.needsDownload(model) {
            let size = ImageTool.sizeText(model.defaultCheckpoint?.bytes ?? 0)
            result.text = ImageTool.failureText("\(model.label) isn't downloaded yet. Ask the user to download it (\(size)).")
            result.downloadModel = model.key
            return true
        }
        let made = ImageTool.jobs(
            arguments: call.arguments, model: model, lowRam: app.settings.lowRam, outputFolder: app.settings.outputFolder,
            taken: app.queue.outputPaths, owner: .chat(chat.id))
        let jobs: [JobQueue.Job]
        switch made {
        case .failure(let error):
            result.text = ImageTool.failureText(error.message)
            return true
        case .success(let made):
            jobs = made
        }
        guard active?.stopped != true else { return stoppedResult(result) }
        let started = Date.now
        let outcomes = await run(jobs, on: app.queue)
        // Stop cancels the images still to come; those already made stay in the result, and the turn ends.
        let stopped = active?.stopped == true

        var images: [ImageTool.Made] = []
        var paths: [String] = []
        var failures: [String] = []
        var seconds = 0.0
        for job in jobs {
            switch outcomes[job.id] {
            case .finished(_, let url)?:
                let row = app.history.item(at: url.path)
                let params = job.generateParams
                images.append(
                    ImageTool.Made(
                        file: url.lastPathComponent, width: row?.width ?? params?.width, height: row?.height ?? params?.height,
                        seed: job.seed))
                paths.append(url.path)
                seconds += row?.seconds ?? 0
            case .failed(let message)?:
                failures.append(message)
            case .cancelled?:
                failures.append(stopped ? Self.stoppedImageText : "The image was cancelled.")
            case .dropped?, nil:
                failures.append("The image worker stopped before the image was made.")
            }
        }
        if seconds == 0 { seconds = Date.now.timeIntervalSince(started) }
        result.imagePaths = paths
        result.text = ImageTool.resultText(model: model.key, images: images, seconds: seconds, failures: failures)
        return !stopped
    }

    /// A tool result for a turn the user stopped before its images were queued: the transcript keeps every call
    /// answered.
    private func stoppedResult(_ result: ChatMessage) -> Bool {
        result.text = ImageTool.failureText(Self.stoppedImageText)
        return false
    }

    /// Queues the jobs behind the user's and waits until each has ended (Stop cancels them, which ends the wait).
    /// The turn's phase follows them meanwhile.
    private func run(_ jobs: [JobQueue.Job], on queue: JobQueue) async -> [UUID: JobQueue.Outcome] {
        let ids = Set(jobs.map(\.id))
        let waiting = Waiting()
        let watcher = Task { [weak self] in
            while !Task.isCancelled {
                self?.followImages(ids, done: waiting.outcomes.count, on: queue)
                try? await Task.sleep(for: .milliseconds(100))
            }
        }
        defer { watcher.cancel() }
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            waiting.continuation = continuation
            queue.enqueue(jobs) { [weak self] id, outcome in
                waiting.outcomes[id] = outcome
                self?.followImages(ids, done: waiting.outcomes.count, on: queue)
                if waiting.outcomes.count == ids.count {
                    waiting.continuation?.resume()
                    waiting.continuation = nil
                }
            }
            followImages(ids, done: 0, on: queue)
        }
        return waiting.outcomes
    }

    /// The jobs' outcomes so far, and the wait for the last one.
    @MainActor
    private final class Waiting {
        var outcomes: [UUID: JobQueue.Outcome] = [:]
        var continuation: CheckedContinuation<Void, Never>?
    }

    private func followImages(_ ids: Set<UUID>, done: Int, on queue: JobQueue) {
        guard done < ids.count else { return }
        let ours = queue.running.map { ids.contains($0.job.id) } ?? false
        setPhase(ours || done > 0 ? .makingImages(done: done, total: ids.count) : .waitingForImage)
    }

    /// The image model a tool message's card offers to download: the one it was refused for, while it still isn't
    /// downloaded (and isn't downloading).
    func downloadOffer(for message: ChatMessage) -> ModelInfo? {
        guard let app, let key = message.downloadModel, let model = app.model(key), app.needsDownload(model),
            !app.queue.isDownloading(key)
        else { return nil }
        return model
    }

    /// The card's Download, after the user said yes: the image worker's `download`, through the queue.
    func download(_ model: ModelInfo) {
        app?.library.downloadBuiltinImage(model.key)
    }

    // MARK: Context

    /// After `context_full`: leaves out the oldest messages still sent, in one chunk of about
    /// `1 - 0.75 * limit / promptTokens` of their text, so the prompt comes to about 75% of the cap. The last user
    /// message and what follows it stay, the kept part starts with a user message, and a note marks the place. False
    /// when nothing can go.
    func leaveOutOlderMessages(in chat: ChatThread, promptTokens: Int, limit: Int) -> Bool {
        let transcript = chat.transcript
        let start = transcript.lastIndex { $0.kind == .note }.map { $0 + 1 } ?? 0
        guard promptTokens > 0, let lastUser = transcript.lastIndex(where: { $0.kind == .user }), lastUser > start else {
            return false
        }
        let total = transcript[start...].reduce(0) { $0 + $1.text.count }
        let target = Double(total) * max(0, 1 - 0.75 * Double(limit) / Double(promptTokens))
        var cut = start
        var dropped = 0
        while cut < lastUser, Double(dropped) < target || dropped == 0 {
            dropped += transcript[cut].text.count
            cut += 1
        }
        // Keep whole turns: a tool result never goes without its call.
        while cut < lastUser, transcript[cut].kind != .user { cut += 1 }
        guard cut > start else { return false }
        store.insert(ChatMessage(role: .note, text: Self.leftOutNote, turnID: nil), before: transcript[cut], in: chat)
        store.save()
        return true
    }

    // MARK: The transcript sent

    /// The messages a `chat` request carries for `model` (spec D, "Messages"):
    /// - the system prompt first, when it isn't empty;
    /// - only what follows the last "left out" note;
    /// - reasoning only for the replies after the last user message (the current tool loop), to a model that thinks;
    /// - a reply that failed only when it holds a tool call (its result follows it);
    /// - an empty reply between two user messages that have none between them (it failed or never came): templates
    ///   that check that roles alternate (Mistral's, Gemma's) refuse two user turns in a row. As in Mistral's check,
    ///   tool messages and replies with calls don't count as turns;
    /// - for a model without tool calling (Phi), each call and its result folded into the reply's text as
    ///   "Made an image: <prompt> (<file>)", and the replies of a turn merged into one.
    static func payload(for model: ChatModelInfo, thread: ChatThread) -> [ChatMessagePayload] {
        let transcript = thread.transcript
        let start = transcript.lastIndex { $0.kind == .note }.map { $0 + 1 } ?? 0
        let sent = transcript[start...].filter { message in
            switch message.kind {
            case .user, .tool: true
            case .assistant: message.error == nil || !message.toolCalls.isEmpty
            case .note, nil: false
            }
        }
        let lastUser = sent.lastIndex { $0.kind == .user } ?? -1

        var payload: [ChatMessagePayload] = []
        let system = thread.systemPrompt == defaultSystemPrompt && !(model.tools && thread.imageTool)
            ? plainSystemPrompt : thread.systemPrompt
        if !system.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            payload.append(ChatMessagePayload(role: .system, content: system))
        }
        // The last user or assistant turn sent, as a template that checks alternation counts them.
        var lastTurn: ChatMessagePayload.Role?
        for (index, message) in sent.enumerated() {
            switch message.kind {
            case .user:
                if lastTurn == .user { payload.append(ChatMessagePayload(role: .assistant, content: "")) }
                payload.append(ChatMessagePayload(role: .user, content: message.text))
                lastTurn = .user
            case .assistant where model.tools:
                let reasoning = model.thinking && index > lastUser ? message.reasoning : nil
                let calls = message.toolCalls
                payload.append(
                    ChatMessagePayload(
                        role: .assistant, content: message.text, reasoningContent: reasoning,
                        toolCalls: calls.isEmpty ? nil : calls))
                if calls.isEmpty { lastTurn = .assistant }
            case .assistant:
                let following = results(after: index, in: sent)
                let lines = message.toolCalls.map { call in
                    foldedLine(call, result: result(of: call, in: following))
                }
                let text = ([message.text].filter { !$0.isEmpty } + lines).joined(separator: "\n")
                if let previous = payload.last, previous.role == .assistant {
                    payload[payload.count - 1].content = [previous.content, text].filter { !$0.isEmpty }.joined(separator: "\n\n")
                } else {
                    payload.append(ChatMessagePayload(role: .assistant, content: text))
                }
                lastTurn = .assistant
            case .tool where model.tools:
                let content = message.text.isEmpty ? ImageTool.failureText("Qwartz stopped before this finished.") : message.text
                payload.append(ChatMessagePayload(role: .tool, content: content, toolCallId: message.toolCallID))
            case .tool, .note, nil:
                break
            }
        }
        return payload
    }

    // MARK: Calls and their results

    /// The tool messages right after `index`: where the results of that reply's calls are. Ids alone can repeat in
    /// chats saved before `uniqueCallID`, so whatever pairs calls with results (the request, the tool cards) looks here.
    static func results(after index: Int, in messages: [ChatMessage]) -> [ChatMessage] {
        Array(messages[(index + 1)...].prefix { $0.kind == .tool })
    }

    /// The result of `call`, among `following` (from `results(after:in:)`).
    static func result(of call: ToolCallPayload, in following: [ChatMessage]) -> ChatMessage? {
        following.first { $0.toolCallID == call.id }
    }

    /// The tool messages that answer a call of the reply before them: a transcript shows them with their call, not on
    /// their own.
    static func resultsPairedWithCalls(_ messages: [ChatMessage]) -> Set<UUID> {
        var paired: Set<UUID> = []
        for (index, message) in messages.enumerated() where message.kind == .assistant {
            let following = results(after: index, in: messages)
            for call in message.toolCalls {
                if let answer = result(of: call, in: following) { paired.insert(answer.id) }
            }
        }
        return paired
    }

    /// A tool call and its result as one line, for a model that can't take tool turns.
    private static func foldedLine(_ call: ToolCallPayload, result: ChatMessage?) -> String {
        let prompt = promptSuffix(call)
        guard let result, let object = JSONValue.parse(result.text)?.objectValue else {
            return "Tried to make an image\(prompt)"
        }
        guard object["ok"] == true else {
            let why = object["error"]?.stringValue.map { " (\($0))" } ?? ""
            return "Couldn't make an image\(prompt)\(why)"
        }
        let files = (object["images"]?.arrayValue ?? []).compactMap { $0.objectValue?["file"]?.stringValue }
        let made = files.count == 1 ? "Made an image" : "Made \(files.count) images"
        return files.isEmpty ? "\(made)\(prompt)" : "\(made)\(prompt) (\(files.joined(separator: ", ")))"
    }

    /// ": <prompt>" after "Made an image" and the like, or nothing for a call without one (an unreadable call's
    /// placeholder).
    static func promptSuffix(_ call: ToolCallPayload) -> String {
        let prompt = call.arguments["prompt"]?.stringValue ?? ""
        return prompt.isEmpty ? "" : ": \(prompt)"
    }

    /// A chat's title from its first message: the first line, up to about 40 characters.
    static func title(from text: String) -> String {
        let line = text.split(whereSeparator: \.isNewline).first.map(String.init) ?? text
        guard line.count > 40 else { return line }
        return String(line.prefix(40)).trimmingCharacters(in: .whitespaces) + "…"
    }
}
