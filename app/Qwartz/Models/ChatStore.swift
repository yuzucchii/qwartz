import Foundation
import SwiftData

/// What a chat message is. Only `user`, `assistant` and `tool` go to the model (the system prompt is the chat's own);
/// a `note` is shown in the transcript only, and marks where older messages were left out to fit the context.
enum ChatRole: String, Sendable, CaseIterable {
    case user, assistant, tool, note
}

/// One chat (spec G, "Persistence"): its model, its switches and prompt, and its messages. The app owns the
/// transcript; the chat worker keeps only a prompt cache (PROTOCOL.md, chat).
@Model
final class ChatThread {
    static let untitled = "New Chat"

    var id: UUID
    var title: String
    var created: Date
    /// When a message was last added: the chat list shows the latest first.
    var updated: Date
    var modelKey: String
    /// Send `think` to a model that thinks.
    var think: Bool
    /// Offer `generate_image` to a model with tool calling.
    var imageTool: Bool
    /// Editable per chat; `ChatModel.defaultSystemPrompt` to start with.
    var systemPrompt: String
    @Relationship(deleteRule: .cascade, inverse: \ChatMessage.thread) var messages: [ChatMessage] = []
    /// The chat's settings popover: sampling and limits. Nil takes the model's default.
    var temperature: Double?
    var topP: Double?
    var maxTokens: Int?
    var contextLimit: Int?

    init(modelKey: String, think: Bool, imageTool: Bool, systemPrompt: String, created: Date = .now) {
        id = UUID()
        title = Self.untitled
        self.created = created
        updated = created
        self.modelKey = modelKey
        self.think = think
        self.imageTool = imageTool
        self.systemPrompt = systemPrompt
    }

    /// The messages in order.
    var transcript: [ChatMessage] { messages.sorted { $0.order < $1.order } }

    /// False once the chat was deleted: a deleted model's fields can't be read.
    var isLive: Bool { modelContext != nil && !isDeleted }
}

/// One message of a chat. An assistant message is one reply of the model: its answer, its reasoning and the tool
/// call it ended with (shown as the image card). A tool message is that call's result: `text` is what the model
/// reads, `imagePaths` the images made.
@Model
final class ChatMessage {
    var id: UUID
    /// The place in the chat (`ChatThread.transcript`).
    var order: Int
    var created: Date
    /// A `ChatRole`.
    var role: String
    var text: String
    var reasoning: String?
    /// How long the reasoning took, for "Thought for N s".
    var reasoningSeconds: Double?
    /// An assistant message's tool calls, as JSON (`toolCalls`).
    var toolCallsJSON: Data?
    /// A tool message's call.
    var toolCallID: String?
    var imagePaths: [String] = []
    /// An assistant message's `chat_done` figures, as JSON (`stats`).
    var statsJSON: Data?
    /// Why this reply failed, written for the user; the transcript offers Retry.
    var error: String?
    /// The user message this belongs to: a user message's own id for its turn, shared by the replies and tool results
    /// that answer it.
    var turnID: UUID?
    /// A tool message refused because the chat's image model isn't downloaded: that model's key, so its card can offer
    /// the download.
    var downloadModel: String?
    var thread: ChatThread?

    init(role: ChatRole, text: String, turnID: UUID?, created: Date = .now) {
        id = UUID()
        order = 0
        self.created = created
        self.role = role.rawValue
        self.text = text
        self.turnID = turnID
    }

    var kind: ChatRole? { ChatRole(rawValue: role) }

    /// The tool calls the reply ended with; empty for other messages.
    var toolCalls: [ToolCallPayload] {
        get {
            guard let toolCallsJSON, let text = String(data: toolCallsJSON, encoding: .utf8),
                let calls = JSONValue.parse(text)?.arrayValue
            else { return [] }
            return calls.compactMap(ToolCallPayload.init(json:))
        }
        set {
            toolCallsJSON = newValue.isEmpty ? nil : try? JSONValue.array(newValue.map(\.json)).jsonData()
        }
    }

    var stats: ChatDone? {
        get { statsJSON.flatMap { try? JSONDecoder().decode(ChatDone.self, from: $0) } }
        set { statsJSON = newValue.flatMap { try? JSONEncoder().encode($0) } }
    }
}

/// Saved chats (SwiftData), in `Chats.store` beside History's store. The Chat screen reads them through `ChatModel`.
@MainActor
final class ChatStore {
    let container: ModelContainer
    /// Set when the chats file couldn't be opened: chats then last for this session only.
    let problem: String?
    var context: ModelContext { container.mainContext }

    init(container: ModelContainer, problem: String? = nil) {
        self.container = container
        self.problem = problem
    }

    static func makeContainer(inMemory: Bool, url: URL? = nil) throws -> ModelContainer {
        let configuration =
            if inMemory {
                ModelConfiguration(UUID().uuidString, isStoredInMemoryOnly: true)
            } else {
                ModelConfiguration(url: url!)
            }
        return try ModelContainer(for: ChatThread.self, ChatMessage.self, configurations: configuration)
    }

    /// `Chats.store` in `folder` (`~/Library/Application Support/Qwartz` by default).
    static func onDisk(folder: URL = HistoryStore.defaultFolder) throws -> ChatStore {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return ChatStore(container: try makeContainer(inMemory: false, url: folder.appending(path: "Chats.store")))
    }

    static func inMemory(problem: String? = nil) -> ChatStore {
        // An in-memory SQLite store only fails if Core Data itself can't start.
        ChatStore(container: try! makeContainer(inMemory: true), problem: problem)
    }

    /// The app's store: on disk, or in memory under tests (QWARTZ_HISTORY_IN_MEMORY=1) or if the file can't be
    /// opened (chats then last for this session only, and `problem` says why).
    static func forApp(environment: [String: String], folder: URL = HistoryStore.defaultFolder) -> ChatStore {
        guard environment["QWARTZ_HISTORY_IN_MEMORY"] != "1" else { return inMemory() }
        do {
            return try onDisk(folder: folder)
        } catch {
            NSLog("Qwartz: chats can't be opened, keeping them in memory: %@", String(describing: error))
            return inMemory(problem: "Chats can't be saved, so they last for this session only (\(error.localizedDescription)).")
        }
    }

    /// Every chat, the latest updated first. `context` defaults to the app's.
    func threads(in context: ModelContext? = nil) -> [ChatThread] {
        let latestFirst = FetchDescriptor<ChatThread>(sortBy: [SortDescriptor(\.updated, order: .reverse)])
        return (try? (context ?? self.context).fetch(latestFirst)) ?? []
    }

    func insert(_ thread: ChatThread) {
        context.insert(thread)
    }

    /// Adds `message` at the end of `thread`.
    func append(_ message: ChatMessage, to thread: ChatThread) {
        message.order = (thread.messages.map(\.order).max() ?? -1) + 1
        context.insert(message)
        message.thread = thread
        thread.updated = .now
    }

    /// Puts `message` before `next`, moving `next` and everything after it down one place.
    func insert(_ message: ChatMessage, before next: ChatMessage, in thread: ChatThread) {
        let place = next.order
        for later in thread.messages where later.order >= place { later.order += 1 }
        message.order = place
        context.insert(message)
        message.thread = thread
    }

    func delete(_ message: ChatMessage) {
        message.thread = nil
        context.delete(message)
    }

    func delete(_ thread: ChatThread) {
        context.delete(thread)
        save()
    }

    func save() {
        do {
            try context.save()
        } catch {
            NSLog("Qwartz: chats couldn't be saved: %@", String(describing: error))
        }
    }
}
