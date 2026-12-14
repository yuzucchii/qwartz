import AppKit
import SwiftUI

/// Chat (spec G): the saved chats, the chosen chat's transcript and a composer. Thin and standard: the state and every
/// action live in `ChatModel` (the agent loop) and `AppModel` (the chat worker); the user will design the final UI.
struct ChatView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        HSplitView {
            ChatList()
                .frame(minWidth: 180, idealWidth: 220, maxWidth: 320, maxHeight: .infinity)
            detail
                .frame(minWidth: 480, maxWidth: .infinity, maxHeight: .infinity)
        }
        .task {
            // The chat worker starts when the screen opens, without loading a model (spec D). A crashed one waits for
            // Restart or the next message. Never from a test host.
            if app.autostartAllowed, app.chatWorkerState == .stopped { await app.startChatWorker() }
        }
        // What the models folder holds now: a model installed by hand shows up.
        .task { await app.library.refresh() }
    }

    @ViewBuilder private var detail: some View {
        let library = app.library
        VStack(spacing: 0) {
            if let problem = app.chat.store.problem {
                Text(problem).font(.caption).foregroundStyle(.secondary).padding(6)
                Divider()
            }
            if let thread = app.chat.selected {
                // A saved chat stays readable without a chat model, and without the models folder's scan: the
                // install offer, or the scan's problem, takes the composer's place.
                Conversation(thread: thread).id(thread.id)
            } else if library.scan == nil {
                ScanStatus()
            } else if app.chat.chatModels.isEmpty {
                InstallOffer()
            } else {
                ContentUnavailableView {
                    Label("No chats yet", systemImage: AppSection.chat.icon)
                } description: {
                    Text("Chat with a language model on this Mac. It can make images with the image model set in Settings → Chat.")
                } actions: {
                    Button("New Chat") { app.chat.newChat(modelKey: nil) }
                }
            }
        }
    }
}

/// The models folder's scan hasn't come yet, or failed: what the Chat screen says instead of its models. It fills the
/// screen when no chat is open, and is `compact` in place of the composer under a saved chat.
private struct ScanStatus: View {
    @Environment(AppModel.self) private var app
    var compact = false

    var body: some View {
        let library = app.library
        if let problem = library.scanError {
            if compact {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text("Qwartz couldn't read the models folder: \(problem)")
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                    Spacer(minLength: 8)
                    Button("Try Again") { Task { await library.refresh() } }
                }
                .padding(12)
            } else {
                ContentUnavailableView {
                    Label("Qwartz couldn't read the models folder", systemImage: "exclamationmark.triangle")
                } description: {
                    Text(problem)
                } actions: {
                    Button("Try Again") { Task { await library.refresh() } }
                }
            }
        } else if compact {
            ProgressView("Reading the models folder…").controlSize(.small).padding(12)
        } else {
            ProgressView("Reading the models folder…").frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }
}

// MARK: Chats

/// The saved chats, the latest first, and New Chat.
private struct ChatList: View {
    @Environment(AppModel.self) private var app
    @State private var deleting: ChatThread?

    var body: some View {
        @Bindable var chats = app.chat
        VStack(spacing: 0) {
            List(selection: $chats.selectedID) {
                ForEach(chats.chats, id: \.id) { thread in
                    HStack {
                        Text(thread.title).lineLimit(1)
                        Spacer()
                        if chats.isRunning(thread) { ProgressView().controlSize(.mini) }
                    }
                    .tag(thread.id)
                    .contextMenu {
                        Button("Delete Chat…", role: .destructive) { deleting = thread }
                    }
                }
            }
            Divider()
            HStack {
                Button("New Chat", systemImage: "plus") { chats.newChat(modelKey: nil) }
                    .disabled(chats.chatModels.isEmpty)
                    .help(chats.chatModels.isEmpty ? "Install a chat model first." : "Start a new chat")
                Spacer()
            }
            .buttonStyle(.borderless)
            .padding(8)
        }
        // On the list, not in the context menu: a dialog attached inside a menu never appears.
        .confirmationDialog(
            deleting.map { "Delete “\($0.title)”?" } ?? "",
            isPresented: Binding(get: { deleting != nil }, set: { if !$0 { deleting = nil } }),
            presenting: deleting
        ) { thread in
            Button("Delete", role: .destructive) { app.chat.delete(thread) }
            Button("Cancel", role: .cancel) {}
        } message: { _ in
            Text("Its messages are deleted. The images it made stay in History and in the output folder. The chat model's cache of the conversation can stay in Qwartz's caches until newer chats replace it.")
        }
    }
}

/// No chat model is installed: the two defaults, each with Install (spec G), or its install's progress. It fills the
/// screen when no chat is open, and is `compact` in place of the composer under a saved chat.
private struct InstallOffer: View {
    @Environment(AppModel.self) private var app
    var compact = false

    var body: some View {
        let library = app.library
        let builtins = library.scan?.chatModels.filter { !$0.custom } ?? []
        if compact {
            VStack(alignment: .leading, spacing: 8) {
                Text("No chat model is installed. Install one to go on with this chat.").foregroundStyle(.secondary)
                HStack(alignment: .top, spacing: 12) {
                    ForEach(builtins) { model in
                        row(model)
                    }
                    Button("Open the Models Screen") { app.section = .models }
                        .buttonStyle(.link)
                }
                if let message = library.message {
                    Text(message).foregroundStyle(.red).textSelection(.enabled)
                }
            }
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
        } else {
            VStack(spacing: 14) {
                ContentUnavailableView {
                    Label("No chat model is installed", systemImage: AppSection.chat.icon)
                } description: {
                    Text("Chat runs a language model on this Mac. The larger one thinks and can make images; the smaller one is faster but can't use tools.")
                }
                .frame(maxHeight: 220)
                ForEach(builtins) { model in
                    row(model)
                }
                if let message = library.message {
                    Text(message).foregroundStyle(.red).textSelection(.enabled)
                }
                Button("Open the Models Screen") { app.section = .models }
                    .buttonStyle(.link)
            }
            .padding(24)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    @ViewBuilder private func row(_ model: ChatModelInfo) -> some View {
        if let install = app.library.installs.first(where: { $0.repo == model.repo }) {
            VStack(alignment: .leading, spacing: 4) {
                switch install.state {
                case .queued:
                    Text("\(model.label): waiting to install…")
                case .running(let done, let total, _):
                    Text("Installing \(model.label)…")
                    ProgressView(value: total > 0 ? Double(done) / Double(total) : 0)
                    Text(MemoryText.disk(done, of: total)).font(.caption).foregroundStyle(.secondary)
                case .failed(let why):
                    Text("\(model.label) couldn't be installed: \(why)").foregroundStyle(.red)
                }
            }
            .frame(maxWidth: 360)
        } else {
            Button("Install \(model.label) (\(MemoryText.gigabytes(model.bytes)))") {
                Task { await app.library.installBuiltinChat(model.key) }
            }
            .controlSize(.large)
            .help("Downloads \(model.repo ?? model.label) into the models folder")
        }
    }
}

// MARK: One chat

private struct Conversation: View {
    @Environment(AppModel.self) private var app
    let thread: ChatThread

    var body: some View {
        VStack(spacing: 0) {
            ChatHeader(thread: thread)
            Divider()
            Transcript(thread: thread)
            Divider()
            if app.library.scan == nil, !app.chat.isRunning(thread) {
                ScanStatus(compact: true)
            } else if app.chat.chatModels.isEmpty, !app.chat.isRunning(thread) {
                InstallOffer(compact: true)
            } else {
                Composer(thread: thread)
            }
            ChatFooter(thread: thread)
        }
    }
}

/// The model, Think, Image tool and the chat's settings.
private struct ChatHeader: View {
    @Environment(AppModel.self) private var app
    @Bindable var thread: ChatThread
    @State private var showingSettings = false

    var body: some View {
        let models = app.chat.chatModels
        let model = models.first { $0.key == thread.modelKey }
        let running = app.chat.isRunning(thread)
        HStack(spacing: 14) {
            Picker("Model", selection: Binding(get: { thread.modelKey }, set: { app.chat.switchModel(thread, to: $0) })) {
                ForEach(models) { Text($0.label).tag($0.key) }
                if model == nil {
                    Text("\(thread.modelKey) (not installed)").tag(thread.modelKey)
                }
            }
            .labelsHidden()
            .fixedSize()
            .disabled(running)
            .help(running ? "The model can change once the reply has ended." : "The model that answers this chat")
            if model?.thinking == true {
                Toggle("Think", isOn: $thread.think)
                    .help("The model reasons before it answers. Its reasoning folds under “Thought for N s”.")
            }
            Toggle("Image tool", isOn: Binding(get: { model?.tools == true && thread.imageTool }, set: { thread.imageTool = $0 }))
                .disabled(model?.tools != true)
                .help(model.map { $0.tools ? "The model can make images with generate_image." : "\($0.label) can't use tools." } ?? "")
            Spacer()
            Button { showingSettings.toggle() } label: {
                Label("Chat Settings", systemImage: "gearshape")
            }
            .help("System prompt, sampling and limits for this chat")
            .popover(isPresented: $showingSettings, arrowEdge: .bottom) {
                ChatSettingsPopover(thread: thread, model: model)
            }
        }
        .toggleStyle(.checkbox)
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .onChange(of: thread.think) { app.chat.store.save() }
        .onChange(of: thread.imageTool) { app.chat.store.save() }
    }
}

/// The ⚙ popover: system prompt, temperature, top_p, max reply and context cap. Empty fields take the model's defaults.
private struct ChatSettingsPopover: View {
    @Environment(AppModel.self) private var app
    @Bindable var thread: ChatThread
    let model: ChatModelInfo?

    var body: some View {
        let sampling = (thread.think && model?.thinking == true ? model?.samplingThink : nil) ?? model?.samplingPlain
        Form {
            Section("System prompt") {
                TextEditor(text: $thread.systemPrompt)
                    .font(.body)
                    .frame(height: 120)
                Button("Use the Default Prompt") { thread.systemPrompt = ChatModel.defaultSystemPrompt }
                    .disabled(thread.systemPrompt == ChatModel.defaultSystemPrompt)
            }
            Section {
                TextField("Temperature", value: $thread.temperature, format: .number, prompt: Text(Self.number(sampling?.temperature)))
                TextField("Top P", value: $thread.topP, format: .number, prompt: Text(Self.number(sampling?.topP)))
                TextField("Max reply (tokens)", value: $thread.maxTokens, format: .number, prompt: Text(Self.number(model?.maxTokens)))
                TextField(
                    "Context cap (tokens)", value: $thread.contextLimit, format: .number,
                    prompt: Text(Self.number(app.chatLoaded?.key == model?.key ? app.chatLoaded?.contextLimit : model?.contextLimit)))
            } header: {
                Text("Sampling and limits")
            } footer: {
                Text("Empty fields use the model's defaults. Temperature 0 always picks the likeliest word.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .formStyle(.grouped)
        .frame(width: 420)
        .onDisappear { app.chat.store.save() }
    }

    private static func number(_ value: Double?) -> String {
        value.map { "Default: \($0.formatted())" } ?? "Model default"
    }

    private static func number(_ value: Int?) -> String {
        value.map { "Default: \($0)" } ?? "Model default"
    }
}

// MARK: The transcript

/// The messages, stuck to the bottom while a reply streams. A tool result shows inside its call's image card.
private struct Transcript: View {
    @Environment(AppModel.self) private var app
    let thread: ChatThread
    private static let bottom = "bottom"

    var body: some View {
        let messages = thread.transcript
        let running = app.chat.isRunning(thread)
        let shownInCards = ChatModel.resultsPairedWithCalls(messages)
        // Only the latest calls can still be making images: an older card with no result was cut short.
        let latestCalls = messages.lastIndex { $0.kind == .assistant && $0.toolCallsJSON != nil }
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 14) {
                    ForEach(Array(messages.enumerated()), id: \.element.id) { index, message in
                        if !shownInCards.contains(message.id) {
                            MessageView(
                                message: message, following: ChatModel.results(after: index, in: messages), thread: thread,
                                isLast: index == messages.count - 1, running: running,
                                makingImages: running && index == latestCalls)
                        }
                    }
                    if !running, messages.last?.kind == .user {
                        NoReply(thread: thread)
                    }
                    Color.clear.frame(height: 1).id(Self.bottom)
                }
                .padding(16)
            }
            .onChange(of: Self.scrollKey(messages), initial: true) {
                proxy.scrollTo(Self.bottom, anchor: .bottom)
            }
        }
    }

    /// Changes whenever the bottom of the transcript grows.
    private static func scrollKey(_ messages: [ChatMessage]) -> [Int] {
        let last = messages.last
        return [messages.count, last?.text.count ?? 0, last?.reasoning?.count ?? 0, last?.imagePaths.count ?? 0]
    }
}

private struct MessageView: View {
    @Environment(AppModel.self) private var app
    let message: ChatMessage
    /// The tool results right after this message.
    let following: [ChatMessage]
    let thread: ChatThread
    let isLast: Bool
    let running: Bool
    /// Its tool cards can still be making images: the turn runs and these are its latest calls.
    let makingImages: Bool

    var body: some View {
        switch message.kind {
        case .user:
            HStack {
                Spacer(minLength: 80)
                Text(message.text)
                    .textSelection(.enabled)
                    .padding(10)
                    .background(Color.accentColor.opacity(0.15), in: .rect(cornerRadius: 10))
            }
        case .assistant:
            VStack(alignment: .leading, spacing: 8) {
                if let reasoning = message.reasoning, !reasoning.isEmpty {
                    ReasoningView(message: message, streaming: running && isLast && message.reasoningSeconds == nil)
                }
                if !message.text.isEmpty {
                    MarkdownText(text: message.text)
                }
                ForEach(message.toolCalls, id: \.id) { call in
                    ToolCard(call: call, result: ChatModel.result(of: call, in: following), thread: thread, running: makingImages)
                }
                if let error = message.error {
                    ErrorRow(error: error, thread: thread, canRetry: isLast && app.chat.turn == nil)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        case .tool:
            // A result with no card: one that pairs with no call (in chats saved before an unreadable call got a
            // placeholder call).
            Label(message.text.isEmpty ? "A tool call that wasn't answered." : message.text, systemImage: "wrench.and.screwdriver")
                .font(.caption)
                .foregroundStyle(.secondary)
                .textSelection(.enabled)
        case .note:
            Text(message.text)
                .font(.caption)
                .foregroundStyle(.secondary)
                .frame(maxWidth: .infinity)
        case nil:
            EmptyView()
        }
    }
}

/// The reasoning under "Thought for N s": open while it streams, then folded unless the user opened it.
private struct ReasoningView: View {
    let message: ChatMessage
    let streaming: Bool
    @State private var expanded: Bool?

    var body: some View {
        DisclosureGroup(isExpanded: Binding(get: { expanded ?? streaming }, set: { expanded = $0 })) {
            Text(message.reasoning ?? "")
                .font(.callout)
                .foregroundStyle(.secondary)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.top, 4)
        } label: {
            Text(title).foregroundStyle(.secondary)
        }
    }

    private var title: String {
        if let seconds = message.reasoningSeconds { return "Thought for \(max(1, Int(seconds.rounded()))) s" }
        return streaming ? "Thinking…" : "Thoughts"
    }
}

/// A reply's text: inline Markdown, with fenced code blocks in monospaced text.
private struct MarkdownText: View {
    let text: String

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(Array(ChatText.blocks(text).enumerated()), id: \.offset) { _, block in
                switch block {
                case .prose(let prose):
                    Text(ChatText.attributed(prose))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                case .code(let code, _):
                    Text(code)
                        .font(.body.monospaced())
                        .textSelection(.enabled)
                        .padding(8)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(.background.secondary, in: .rect(cornerRadius: 6))
                }
            }
        }
    }
}

/// One `generate_image` call: "Making an image" with its progress, then the pictures and their details, or why none
/// was made (and, for a model that isn't downloaded, an offer to download it, which asks first).
private struct ToolCard: View {
    @Environment(AppModel.self) private var app
    let call: ToolCallPayload
    let result: ChatMessage?
    let thread: ChatThread
    let running: Bool
    @State private var downloadToConfirm: ModelInfo?

    var body: some View {
        let answered = result.map { !$0.text.isEmpty } ?? false
        let parsed = result.flatMap { ImageTool.ToolResult(text: $0.text) }
        VStack(alignment: .leading, spacing: 8) {
            Label(title(answered: answered, parsed: parsed), systemImage: "photo")
                .fontWeight(.medium)
                .textSelection(.enabled)
            if !answered, running {
                progress
            }
            if let result, !result.imagePaths.isEmpty {
                ScrollView(.horizontal) {
                    HStack(spacing: 8) {
                        ForEach(result.imagePaths, id: \.self) { path in
                            thumbnail(URL(filePath: path))
                        }
                    }
                }
                .scrollIndicators(.never)
            }
            if let parsed, let details = Self.details(parsed) {
                Text(details).font(.caption).foregroundStyle(.secondary)
            }
            if let problem = problem(answered: answered, parsed: parsed) {
                Text(problem).font(.caption).foregroundStyle(parsed?.ok == true ? .orange : .red).textSelection(.enabled)
            }
            if let result, let offer = app.chat.downloadOffer(for: result) {
                Button("Download \(offer.label) (\(MemoryText.gigabytes(offer.defaultCheckpoint?.bytes ?? 0)))…") {
                    downloadToConfirm = offer
                }
            }
        }
        .padding(10)
        .frame(maxWidth: 560, alignment: .leading)
        .background(.background.secondary, in: .rect(cornerRadius: 8))
        .confirmDownload($downloadToConfirm, action: "Download") { app.chat.download($0) }
    }

    /// The card's title; a call with no prompt (an unreadable call's placeholder) names none.
    private func title(answered: Bool, parsed: ImageTool.ToolResult?) -> String {
        let prompt = ChatModel.promptSuffix(call)
        guard answered else { return running ? "Making an image\(prompt)" : "Not made\(prompt)" }
        guard let parsed, parsed.ok, !parsed.images.isEmpty else { return "Couldn't make an image\(prompt)" }
        return parsed.images.count == 1 ? "Made an image\(prompt)" : "Made \(parsed.images.count) images\(prompt)"
    }

    /// Why no image (or not every image) was made: the result's error, or its text when it isn't a result Qwartz
    /// wrote (the limit text).
    private func problem(answered: Bool, parsed: ImageTool.ToolResult?) -> String? {
        guard answered else { return nil }
        if let parsed { return parsed.error }
        return result?.text
    }

    /// "1024 × 1024 · seed 4821 · 6.1 s".
    static func details(_ result: ImageTool.ToolResult) -> String? {
        guard let first = result.images.first else { return nil }
        var parts: [String] = []
        if let width = first.width, let height = first.height { parts.append("\(width) × \(height)") }
        let seeds = result.images.map { String($0.seed) }
        parts.append(seeds.count == 1 ? "seed \(seeds[0])" : "seeds \(seeds.joined(separator: ", "))")
        if let seconds = result.seconds { parts.append(seconds.formatted(.number.precision(.fractionLength(1))) + " s") }
        return parts.joined(separator: " · ")
    }

    /// The chat's image job while it waits or runs.
    @ViewBuilder private var progress: some View {
        if let job = app.queue.running, job.job.owner == .chat(thread.id) {
            let label = Text(job.phase.text(model: job.job.model.label)).font(.caption).foregroundStyle(.secondary)
            if let fraction = job.phase.fraction {
                ProgressView(value: fraction) { label }
            } else {
                ProgressView { label }.progressViewStyle(.linear)
            }
        } else if app.chat.turn?.phase == .waitingForImage {
            Text("Waiting for the images ahead of it…").font(.caption).foregroundStyle(.secondary)
        }
    }

    /// A picture: click opens it; the menu reveals it or fills Generate with its settings.
    private func thumbnail(_ url: URL) -> some View {
        Button {
            NSWorkspace.shared.open(url)
        } label: {
            Thumbnail(url: url, side: 160)
        }
        .buttonStyle(.plain)
        .help(url.lastPathComponent)
        .contextMenu {
            Button("Open", systemImage: "photo") { NSWorkspace.shared.open(url) }
            Button("Reveal in Finder", systemImage: "folder") { NSWorkspace.shared.activateFileViewerSelecting([url]) }
            Button("Reuse Settings", systemImage: "arrow.uturn.backward") {
                if let item = app.history.item(at: url.path) { app.reuse(item) }
            }
            .disabled(app.history.item(at: url.path) == nil)
        }
    }
}

/// A reply that failed, written for the user, with Retry on the last one.
private struct ErrorRow: View {
    @Environment(AppModel.self) private var app
    let error: String
    let thread: ChatThread
    let canRetry: Bool

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
            Text(error).textSelection(.enabled)
            Spacer(minLength: 8)
            if canRetry {
                Button("Retry") { Task { await app.chat.retry(thread) } }
            }
        }
        .padding(8)
        .background(Color.orange.opacity(0.1), in: .rect(cornerRadius: 6))
    }
}

/// The last message is the user's and no reply is coming (the app quit, or the turn stopped before it began).
private struct NoReply: View {
    @Environment(AppModel.self) private var app
    let thread: ChatThread

    var body: some View {
        HStack(spacing: 8) {
            Text("No reply yet.").foregroundStyle(.secondary)
            Button("Retry") { Task { await app.chat.retry(thread) } }
                .disabled(app.chat.turn != nil)
        }
        .font(.callout)
    }
}

// MARK: Composer and footer

/// The message field: Return sends, Shift-Return adds a line. Send becomes Stop while the chat answers.
private struct Composer: View {
    @Environment(AppModel.self) private var app
    let thread: ChatThread
    @State private var draft = ""

    var body: some View {
        let running = app.chat.isRunning(thread)
        HStack(alignment: .bottom, spacing: 8) {
            PromptEditor(text: $draft, placeholder: "Message…")
                .onKeyPress(.return, phases: .down) { press in
                    // While an input method composes (Japanese, Chinese, Korean), Return confirms the conversion.
                    guard !press.modifiers.contains(.shift), !Self.composing else { return .ignored }
                    send()
                    return .handled
                }
            if running {
                Button("Stop") { app.chat.stop(thread) }
                    .keyboardShortcut(.escape, modifiers: [])
                    .help("Stop the reply and the chat's images")
            } else {
                Button("Send") { send() }
                    .buttonStyle(.borderedProminent)
                    .disabled(problem != nil)
                    .help(problem ?? "Send (Return). Shift-Return adds a new line.")
            }
        }
        .padding(12)
    }

    private var problem: String? { app.chat.sendProblem(draft, in: thread) }

    /// Whether the focused text view holds marked text: an input method's conversion not yet confirmed.
    private static var composing: Bool {
        (NSApp.keyWindow?.firstResponder as? NSTextView)?.hasMarkedText() == true
    }

    private func send() {
        guard problem == nil else { return }
        let text = draft
        draft = ""
        Task { await app.chat.send(text, in: thread) }
    }
}

/// tok/s, context used of the cap, the chat worker's memory, and what the turn is doing.
private struct ChatFooter: View {
    @Environment(AppModel.self) private var app
    let thread: ChatThread

    var body: some View {
        let model = app.chat.chatModels.first { $0.key == thread.modelKey }
        let stats = thread.transcript.last { $0.statsJSON != nil }?.stats
        HStack(spacing: 12) {
            if let speed = stats?.generationTps {
                Text("\(speed.formatted(.number.precision(.fractionLength(0)))) tok/s")
            }
            if let stats, let cap = contextCap(model) {
                Text("\(ChatText.tokens(stats.promptTokens + stats.generationTokens)) / \(ChatText.tokens(cap)) context")
                    .help("Tokens of this chat's last request (prompt and reply), and the cap on its prompt")
            }
            if let footprint = app.system?.chatFootprint {
                Text(MemoryText.bytes(Double(footprint))).help("The chat worker's memory")
            }
            Spacer()
            if let status = status(model) {
                Text(status).lineLimit(1).help(status)
            }
        }
        .font(.caption)
        .foregroundStyle(.secondary)
        .monospacedDigit()
        .padding(.horizontal, 12)
        .padding(.bottom, 8)
    }

    private func contextCap(_ model: ChatModelInfo?) -> Int? {
        thread.contextLimit ?? (app.chatLoaded?.key == thread.modelKey ? app.chatLoaded?.contextLimit : nil) ?? model?.contextLimit
    }

    private func status(_ model: ChatModelInfo?) -> String? {
        var parts: [String] = []
        if let turn = app.chat.turn, turn.chatID == thread.id {
            parts.append(ChatText.phase(turn.phase, model: model?.label ?? thread.modelKey))
            if let note = turn.note { parts.append(note) }
        }
        if let note = app.chatStatusNote { parts.append(note) }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }
}

// MARK: Text

/// How the Chat screen writes a reply and its figures.
enum ChatText {
    enum Block: Equatable {
        case prose(String)
        case code(String, language: String?)
    }

    /// The prose and the fenced code blocks of `text`, in order. A fence still streaming (no closing ``` yet) runs to
    /// the end.
    static func blocks(_ text: String) -> [Block] {
        var blocks: [Block] = []
        var prose: [Substring] = []
        var code: [Substring] = []
        var language: String?
        var inCode = false
        func endProse() {
            let joined = prose.joined(separator: "\n").trimmingCharacters(in: .newlines)
            if !joined.isEmpty { blocks.append(.prose(joined)) }
            prose = []
        }
        for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("```") {
                if inCode {
                    blocks.append(.code(code.joined(separator: "\n"), language: language))
                    code = []
                } else {
                    endProse()
                    let name = trimmed.dropFirst(3).trimmingCharacters(in: .whitespaces)
                    language = name.isEmpty ? nil : name
                }
                inCode.toggle()
            } else if inCode {
                code.append(line)
            } else {
                prose.append(line)
            }
        }
        if inCode {
            blocks.append(.code(code.joined(separator: "\n"), language: language))
        } else {
            endProse()
        }
        return blocks
    }

    /// Inline Markdown (bold, italics, code), keeping the line breaks; the text as written if it doesn't parse. Links
    /// stay plain text: a reply is the model's, and a link could open any app, file or Shortcut (`file:`,
    /// `shortcuts:`) behind words that don't show where it goes.
    static func attributed(_ text: String) -> AttributedString {
        let options = AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace)
        var attributed = (try? AttributedString(markdown: text, options: options)) ?? AttributedString(text)
        let links = attributed.runs.filter { $0.link != nil }.map(\.range)
        for range in links { attributed[range].link = nil }
        return attributed
    }

    /// A token count the way context sizes are named: "950", "1.3k", "32k" (k = 1024, so 32768 is "32k").
    static func tokens(_ count: Int) -> String {
        guard count >= 1024 else { return "\(count)" }
        let thousands = Double(count) / 1024
        let digits = thousands < 10 ? 0...1 : 0...0
        return thousands.formatted(.number.precision(.fractionLength(digits))) + "k"
    }

    /// The footer's words for what a turn is doing.
    static func phase(_ phase: ChatModel.TurnState.Phase, model: String) -> String {
        switch phase {
        case .waitingForGPU: "Waiting for the image to finish"
        case .startingWorker: "Starting the chat worker…"
        case .loadingModel: "Loading \(model)…"
        case .prefill(let done, let total):
            total > 0 ? "Reading the prompt (\(tokens(done)) of \(tokens(total)) tokens)" : "Reading the prompt…"
        case .thinking: "Thinking…"
        case .answering: "Answering…"
        case .makingImages(let done, let total): total == 1 ? "Making the image…" : "Making images (\(done) of \(total) done)…"
        case .waitingForImage: "Waiting for the images ahead of the chat's"
        }
    }
}
