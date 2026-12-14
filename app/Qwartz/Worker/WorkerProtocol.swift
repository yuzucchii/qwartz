import Foundation

// The app side of docs/PROTOCOL.md (v1). That file is the source of truth: change it first, then the
// worker, then this file.

enum WorkerProtocol {
    static let version = 1
}

// MARK: - Requests

struct DownloadParams: Encodable, Sendable, Equatable {
    var model: String
    var checkpoint: String?
}

struct LoadParams: Encodable, Sendable, Equatable {
    var model: String
    var checkpoint: String?
    var quantize: Int?
    var lowRam: Bool
    var computePrecision: String?
    var smallTextEncoder: Bool = false
}

struct GenerateParams: Codable, Sendable, Equatable {
    var prompt: String
    var negativePrompt: String?
    var seed: Int
    var steps: Int?
    var guidance: Double?
    var width: Int
    var height: Int
    var initImage: String?
    var imageStrength: Double?
    var outputPath: String
    var previewEvery: Int = 0
}

/// PROTOCOL.md, edit. `strength` is the amount of change (1 starts from noise), the opposite of
/// `GenerateParams.imageStrength`. The first reference is the image being edited.
struct EditParams: Codable, Sendable, Equatable {
    var prompt: String
    var negativePrompt: String?
    var seed: Int
    var steps: Int?
    var guidance: Double?
    var references: [String]
    var maskPath: String?
    var autoMask: String?
    var strength: Double = 1
    var outputResolution: Int = 1024
    var width: Int?
    var height: Int?
    var useKvCache = true
    var useStepCache = false
    var enhancePrompt = false
    var outputPath: String
    var previewEvery: Int = 0
}

private struct CancelParams: Encodable, Sendable {
    var target: String
}

// MARK: - Chat requests (PROTOCOL.md, Chat worker)

/// Any JSON value: tool arguments and tool schemas, whose keys are the model's and the template's, not the
/// protocol's. They are written by `jsonData()`, never by a coder with a key strategy, which would rename
/// `negativePrompt` or `additionalProperties` (dictionary keys included).
enum JSONValue: Sendable, Hashable {
    case string(String)
    case number(Double)
    case bool(Bool)
    case null
    case array([JSONValue])
    /// Keys in the order they were written (`JSONObject`).
    case object(JSONObject)

    /// A value from `JSONSerialization` (or Swift values of the same kinds). A boolean is told from the numbers
    /// 0 and 1 by its CFBoolean type. Anything JSON can't hold becomes `null`. Objects come out with their keys
    /// sorted: `JSONSerialization` doesn't keep the order it read.
    init(any value: Any) {
        switch value {
        case let number as NSNumber:
            self = CFGetTypeID(number) == CFBooleanGetTypeID() ? .bool(number.boolValue) : .number(number.doubleValue)
        case let string as String: self = .string(string)
        case let array as [Any]: self = .array(array.map(JSONValue.init(any:)))
        case let object as [String: Any]: self = .object(JSONObject(object.mapValues(JSONValue.init(any:))))
        default: self = .null
        }
    }

    /// The value for `JSONSerialization`, which loses the objects' key order. Whole numbers within ±2⁵³ become
    /// integers, so `1024` doesn't go out as `1024.0`. A NaN or an infinity is left as it is, and
    /// `JSONSerialization.isValidJSONObject` refuses it.
    var any: Any {
        switch self {
        case .string(let string):
            return string
        case .number(let number):
            if let integer = Self.integer(number) { return integer }
            return number
        case .bool(let bool):
            return bool
        case .null:
            return NSNull()
        case .array(let array):
            return array.map(\.any)
        case .object(let object):
            return object.dictionary.mapValues(\.any)
        }
    }

    /// Compact JSON text in UTF-8, each object's keys in their order: the chat template writes a tool with
    /// `tool | tojson`, which keeps the order it is given, so the model sees a schema as it was written (and as
    /// RECON §17 measured it). Control characters are escaped, so the text never holds a line break. Whole numbers
    /// within ±2⁵³ are written as integers, other numbers in Swift's shortest round-trip form. Throws
    /// `EncodingError` on a NaN or an infinity, which JSON can't hold.
    func jsonData() throws -> Data {
        var text = ""
        try write(to: &text)
        return Data(text.utf8)
    }

    /// `jsonData()` as text; `null` for a value JSON can't hold.
    var jsonText: String {
        String(decoding: (try? jsonData()) ?? Data("null".utf8), as: UTF8.self)
    }

    /// The value of a JSON text (an object's keys come out sorted), or nil when it isn't JSON.
    static func parse(_ text: String) -> JSONValue? {
        guard let object = try? JSONSerialization.jsonObject(with: Data(text.utf8), options: [.fragmentsAllowed]) else {
            return nil
        }
        return JSONValue(any: object)
    }

    var objectValue: JSONObject? {
        if case .object(let object) = self { return object }
        return nil
    }

    var arrayValue: [JSONValue]? {
        if case .array(let array) = self { return array }
        return nil
    }

    var stringValue: String? {
        if case .string(let string) = self { return string }
        return nil
    }

    private static func integer(_ number: Double) -> Int? {
        number.rounded() == number && abs(number) <= 9_007_199_254_740_992 ? Int(number) : nil
    }

    private func write(to text: inout String) throws {
        switch self {
        case .string(let string):
            Self.write(string, to: &text)
        case .number(let number):
            guard number.isFinite else {
                throw EncodingError.invalidValue(number, .init(codingPath: [], debugDescription: "JSON can't hold \(number)."))
            }
            text += Self.integer(number).map(String.init) ?? "\(number)"
        case .bool(let bool):
            text += bool ? "true" : "false"
        case .null:
            text += "null"
        case .array(let array):
            text += "["
            for (index, element) in array.enumerated() {
                if index > 0 { text += "," }
                try element.write(to: &text)
            }
            text += "]"
        case .object(let object):
            text += "{"
            for (index, entry) in object.entries.enumerated() {
                if index > 0 { text += "," }
                Self.write(entry.key, to: &text)
                text += ":"
                try entry.value.write(to: &text)
            }
            text += "}"
        }
    }

    /// A JSON string (RFC 8259 §7): the quote, the backslash and the control characters escaped, the rest as is.
    private static func write(_ string: String, to text: inout String) {
        text += "\""
        for scalar in string.unicodeScalars {
            switch scalar {
            case "\"": text += "\\\""
            case "\\": text += "\\\\"
            case "\n": text += "\\n"
            case "\r": text += "\\r"
            case "\t": text += "\\t"
            case "\u{08}": text += "\\b"
            case "\u{0C}": text += "\\f"
            case _ where scalar.value < 0x20: text += String(format: "\\u%04x", scalar.value)
            default: text.unicodeScalars.append(scalar)
            }
        }
        text += "\""
    }
}

/// A JSON object that keeps its keys in the order they were written (a literal keeps its order). Two objects with
/// the same entries are equal whatever their order, as in JSON.
struct JSONObject: Sendable, Hashable {
    /// The keys, in order; each is in `dictionary`.
    private(set) var keys: [String] = []
    /// The entries by key.
    private(set) var dictionary: [String: JSONValue] = [:]

    init() {}

    /// The entries in this order. A repeated key keeps its first place and takes its last value.
    init(_ entries: [(String, JSONValue)]) {
        for (key, value) in entries { self[key] = value }
    }

    /// A dictionary's entries, its keys sorted so that the text doesn't depend on hashing.
    init(_ dictionary: [String: JSONValue]) {
        self.init(dictionary.sorted { $0.key < $1.key }.map { ($0.key, $0.value) })
    }

    var count: Int { keys.count }
    var isEmpty: Bool { keys.isEmpty }

    /// The entries in order.
    var entries: [(key: String, value: JSONValue)] {
        keys.compactMap { key in dictionary[key].map { (key, $0) } }
    }

    /// A new key goes last; setting nil removes the key.
    subscript(key: String) -> JSONValue? {
        get { dictionary[key] }
        set {
            if let newValue {
                if dictionary.updateValue(newValue, forKey: key) == nil { keys.append(key) }
            } else if dictionary.removeValue(forKey: key) != nil {
                keys.removeAll { $0 == key }
            }
        }
    }

    static func == (lhs: JSONObject, rhs: JSONObject) -> Bool { lhs.dictionary == rhs.dictionary }
    func hash(into hasher: inout Hasher) { hasher.combine(dictionary) }
}

extension JSONObject: ExpressibleByDictionaryLiteral {
    init(dictionaryLiteral elements: (String, JSONValue)...) { self.init(elements) }
}

extension JSONValue: ExpressibleByStringLiteral, ExpressibleByIntegerLiteral, ExpressibleByFloatLiteral,
    ExpressibleByBooleanLiteral, ExpressibleByArrayLiteral, ExpressibleByDictionaryLiteral
{
    init(stringLiteral value: String) { self = .string(value) }
    init(integerLiteral value: Int) { self = .number(Double(value)) }
    init(floatLiteral value: Double) { self = .number(value) }
    init(booleanLiteral value: Bool) { self = .bool(value) }
    init(arrayLiteral elements: JSONValue...) { self = .array(elements) }
    /// Keeps the literal's order.
    init(dictionaryLiteral elements: (String, JSONValue)...) { self = .object(JSONObject(elements)) }
}

/// A tool call in an assistant message: the worker's `tool_call` event, sent back with the transcript.
struct ToolCallPayload: Sendable, Hashable {
    /// The event's `call_id`; the tool message that answers it carries it as `tool_call_id`.
    var id: String
    var name: String
    /// Always an object (PROTOCOL.md, chat), keys exactly as the model wrote them. They go out sorted: the event
    /// was read with `JSONSerialization`, which doesn't keep their order.
    var arguments: [String: JSONValue]

    var json: JSONValue { ["id": .string(id), "name": .string(name), "arguments": .object(JSONObject(arguments))] }

    /// A call written by `json`; nil for anything else.
    init?(json: JSONValue) {
        guard let object = json.objectValue, let id = object["id"]?.stringValue, let name = object["name"]?.stringValue,
            let arguments = object["arguments"]?.objectValue
        else { return nil }
        self.init(id: id, name: name, arguments: arguments.dictionary)
    }

    init(id: String, name: String, arguments: [String: JSONValue]) {
        self.id = id
        self.name = name
        self.arguments = arguments
    }
}

/// One message of the transcript a `chat` carries.
struct ChatMessagePayload: Sendable, Hashable {
    enum Role: String, Sendable, Hashable, CaseIterable {
        case system, user, assistant, tool
    }

    var role: Role
    /// Never null on the wire: Phi's template fails on it. `""` when there is none.
    var content: String
    /// Assistant only; send it for the turns of the current tool loop (after the last user message).
    var reasoningContent: String?
    /// Assistant only.
    var toolCalls: [ToolCallPayload]?
    /// Tool messages only, where the worker requires it: the `id` of the call it answers.
    var toolCallId: String?

    /// The wire form. Only the fields of this message's own role go out, and nil or empty ones are left out:
    /// the worker refuses another role's field when it holds something.
    var json: JSONValue {
        var object: JSONObject = ["role": .string(role.rawValue), "content": .string(content)]
        switch role {
        case .assistant:
            if let reasoningContent, !reasoningContent.isEmpty { object["reasoning_content"] = .string(reasoningContent) }
            if let toolCalls, !toolCalls.isEmpty { object["tool_calls"] = .array(toolCalls.map(\.json)) }
        case .tool:
            if let toolCallId { object["tool_call_id"] = .string(toolCallId) }
        case .system, .user:
            break
        }
        return .object(object)
    }
}

extension ChatSampling {
    /// The wire form (PROTOCOL.md, chat, `sampling`). A nil setting is left out, which takes the model's default.
    var json: JSONValue {
        let settings: [(String, Double?)] = [
            ("temperature", temperature), ("top_p", topP), ("top_k", topK.map { Double($0) }), ("min_p", minP),
            ("presence_penalty", presencePenalty), ("repetition_penalty", repetitionPenalty),
        ]
        return .object(JSONObject(settings.compactMap { key, value in value.map { (key, JSONValue.number($0)) } }))
    }
}

/// The chat worker's `load`: a key from the hub helper's `chat_models` that is installed.
struct ChatLoadParams: Sendable, Equatable {
    var model: String

    var json: JSONObject { ["model": .string(model)] }
}

/// One chat turn: the whole transcript, oldest first (PROTOCOL.md, chat).
struct ChatParams: Sendable, Equatable {
    /// The loaded model's key.
    var model: String
    var messages: [ChatMessagePayload]
    /// OpenAI-style function objects, passed to the template unchanged. Only for models with tool calling.
    var tools: [JSONValue]?
    var think: Bool
    var sampling: ChatSampling?
    var maxTokens: Int
    var contextLimit: Int
    /// `<chat id>:<model key>`, or nil for no prompt-cache reuse. A blank key is left out too: the worker refuses one.
    var cacheKey: String?

    /// The fields in PROTOCOL's order; `tools` keep the order they were written in.
    var json: JSONObject {
        var object: JSONObject = ["model": .string(model), "messages": .array(messages.map(\.json))]
        if let tools { object["tools"] = .array(tools) }
        object["think"] = .bool(think)
        if let sampling { object["sampling"] = sampling.json }
        object["max_tokens"] = .number(Double(maxTokens))
        object["context_limit"] = .number(Double(contextLimit))
        if let cacheKey, !cacheKey.allSatisfy(\.isWhitespace) { object["cache_key"] = .string(cacheKey) }
        return object
    }
}

enum WorkerCommand: Sendable, Equatable {
    case hello
    case models
    case stats
    case cancel(target: String)
    case download(DownloadParams)
    case load(LoadParams)
    /// The chat worker's `load` (same wire name, its own parameters).
    case loadChat(ChatLoadParams)
    case unload
    case generate(GenerateParams)
    case edit(EditParams)
    case chat(ChatParams)
    case shutdown

    var name: String {
        switch self {
        case .hello: "hello"
        case .models: "models"
        case .stats: "stats"
        case .cancel: "cancel"
        case .download: "download"
        case .load, .loadChat: "load"
        case .unload: "unload"
        case .generate: "generate"
        case .edit: "edit"
        case .chat: "chat"
        case .shutdown: "shutdown"
        }
    }

    /// Work commands run one at a time in the worker (PROTOCOL.md, Concurrency; Chat worker, Concurrency).
    var isWork: Bool {
        switch self {
        case .download, .load, .loadChat, .unload, .generate, .edit, .chat: true
        case .hello, .models, .stats, .cancel, .shutdown: false
        }
    }

    /// `cancel` is the only command with no reply of its own: the target's `cancelled` event answers it.
    var expectsReply: Bool {
        if case .cancel = self { return false }
        return true
    }

    private var params: (any Encodable & Sendable)? {
        switch self {
        case .hello, .models, .stats, .unload, .shutdown, .loadChat, .chat: nil
        case .cancel(let target): CancelParams(target: target)
        case .download(let p): p
        case .load(let p): p
        case .generate(let p): p
        case .edit(let p): p
        }
    }

    /// One protocol line, newline included.
    func encodedLine(id: String) throws -> Data {
        switch self {
        case .loadChat(let p): return try writtenLine(id: id, fields: p.json)
        case .chat(let p): return try writtenLine(id: id, fields: p.json)
        default: break
        }
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        encoder.outputFormatting = [.withoutEscapingSlashes, .sortedKeys]
        var data = try encoder.encode(Envelope(id: id, cmd: name, params: params))
        data.append(0x0A)
        return data
    }

    /// A line written by `JSONValue.jsonData()`, for the chat commands: their keys are written in snake_case here,
    /// the keys inside tool arguments and schemas are left exactly as they are, and every object keeps its order
    /// (the envelope first). A NaN or an infinity throws `EncodingError`.
    private func writtenLine(id: String, fields: JSONObject) throws -> Data {
        var object: JSONObject = ["v": .number(Double(WorkerProtocol.version)), "id": .string(id), "cmd": .string(name)]
        for (key, value) in fields.entries { object[key] = value }
        var data = try JSONValue.object(object).jsonData()
        data.append(0x0A)
        return data
    }

    private struct Envelope: Encodable {
        let id: String
        let cmd: String
        let params: (any Encodable & Sendable)?

        enum Keys: String, CodingKey { case v, id, cmd }

        func encode(to encoder: any Encoder) throws {
            var container = encoder.container(keyedBy: Keys.self)
            try container.encode(WorkerProtocol.version, forKey: .v)
            try container.encode(id, forKey: .id)
            try container.encode(cmd, forKey: .cmd)
            // The parameters share the envelope's object. Nil optionals are left out, which the worker
            // reads as null ("not given").
            try params?.encode(to: encoder)
        }
    }
}

// MARK: - Events

struct ReadyInfo: Decodable, Sendable, Equatable {
    var protocolVersion: Int
    var pid: Int32
    /// `"image"` or `"chat"` (PROTOCOL.md, ready).
    var role: String?
    /// The image worker's model families; the chat worker sends none.
    var families: [String]?
    var engine: String
    var mflux: String?
    var mlx: String?
    /// The chat worker's mlx-lm version (null with the fake engine).
    var mlxLm: String?
    var python: String?
    var chip: String?
    var ramGb: Double?
    var gpuWorkingSetGb: Double?
    /// The custom models folder the worker scans, or nil.
    var modelsDir: String?

    enum CodingKeys: String, CodingKey {
        case protocolVersion = "protocol"
        case pid, role, families, engine, mflux, mlx, mlxLm, python, chip, ramGb, gpuWorkingSetGb, modelsDir
    }
}

struct CheckpointInfo: Decodable, Sendable, Hashable {
    var repo: String
    var revision: String?
    var bits: Int?
    var bytes: Int64
    var cached: Bool
}

struct ModelInfo: Decodable, Sendable, Hashable, Identifiable {
    var key: String
    var family: String
    var label: String
    var defaultSteps: Int
    var minSteps: Int
    var guidance: Bool
    var guidanceRange: [Double]?
    var modes: [String]
    var sizeMultiple: Int
    var minSize: Int
    var maxSize: Int
    var maxReferences: Int
    var rgba: Bool
    var checkpoints: [CheckpointInfo]
    /// From the custom models folder (PROTOCOL.md, models). Missing in older workers, hence optional.
    var custom: Bool?
    /// For a custom model, the built-in model whose rules it follows.
    var base: String?
    /// Measured MLX memory between jobs and at the peak, in GB, or nil when unknown (PROTOCOL.md, models).
    var residentGb: Double?
    var peakGb: Double?

    var id: String { key }
    var defaultCheckpoint: CheckpointInfo? { checkpoints.first }
    var supportsImageToImage: Bool { modes.contains("img2img") }
    var supportsEdit: Bool { modes.contains("edit") }
    var supportsMask: Bool { modes.contains("mask") }
    var isCustom: Bool { custom == true }
}

/// A folder in the custom models folder that can't run. `problem` is written for the user.
struct UnusableModel: Codable, Sendable, Hashable, Identifiable {
    var name: String
    var path: String
    var problem: String

    var id: String { path }
}

struct DownloadedInfo: Decodable, Sendable, Equatable {
    var model: String
    var checkpoint: String
    var path: String
    var bytes: Int64
}

struct LoadedInfo: Decodable, Sendable, Equatable {
    var model: String
    /// The image worker's repo or folder; the chat model's folder.
    var checkpoint: String
    var bits: Int?
    var lazy: Bool
    /// Chat worker: the model's default cap on prompt tokens.
    var contextLimit: Int?
}

struct StepProgress: Decodable, Sendable, Equatable {
    var step: Int
    var of: Int
    var elapsed: Double?
    var previewPath: String?
}

struct JobDone: Decodable, Sendable, Equatable {
    var path: String
    var metadataPath: String?
    var seconds: Double
    var seed: Int?
    var width: Int?
    var height: Int?
    var peakMemoryGb: Double?
}

struct WorkerStats: Decodable, Sendable, Equatable {
    var model: String?
    var checkpoint: String?
    var mlxActiveGb: Double?
    var mlxCacheGb: Double?
    var mlxPeakGb: Double?
}

/// An `error` event. `message` is written for the user and can be shown as is.
struct WorkerFailure: Decodable, Sendable, Equatable {
    var code: String
    var message: String
    /// `context_full` only: the prompt's length and the cap it went over, in tokens.
    var promptTokens: Int?
    var limit: Int?
}

/// The end of a `chat` (PROTOCOL.md, chat). Speeds are tokens per second and `peakMemory` is in GB; each is nil
/// when there was nothing to measure. Encodable too, so a saved chat keeps each reply's figures.
struct ChatDone: Codable, Sendable, Equatable {
    /// `stop`, `length`, `tool_calls` or `cancelled`.
    var finishReason: String
    var promptTokens: Int
    var generationTokens: Int
    var promptTps: Double?
    var generationTps: Double?
    var peakMemory: Double?
}

enum WorkerEvent: Sendable, Equatable {
    case ready(ReadyInfo)
    case models([ModelInfo], unusable: [UnusableModel])
    case downloadProgress(bytes: Int64, total: Int64)
    case downloaded(DownloadedInfo)
    case loaded(LoadedInfo)
    case progress(StepProgress)
    case done(JobDone)
    case cancelled(atStep: Int?)
    case stats(WorkerStats)
    case unloaded
    case bye
    case error(WorkerFailure)
    /// Chat: prefill progress in tokens, for the part of the prompt that isn't in the prompt cache.
    case promptProgress(done: Int, total: Int)
    /// Chat: a piece of the reply on `channel` (`reasoning` or `answer`). A channel's texts joined are its text.
    case chatDelta(channel: String, text: String)
    /// Chat: a tool call that parsed. `arguments` keep the model's keys.
    case toolCall(callId: String, name: String, arguments: [String: JSONValue])
    /// Chat: a tool call that didn't parse, from its start marker on, and why.
    case toolCallError(raw: String, reason: String)
    /// Chat: the end of a `chat`, also when it was cancelled.
    case chatDone(ChatDone)
    /// An event this app doesn't know. The protocol says to ignore it.
    case unknown(String)

    /// The last event a request gets (PROTOCOL.md, Concurrency; Chat worker, Concurrency).
    var isTerminal: Bool {
        switch self {
        case .downloadProgress, .progress, .promptProgress, .chatDelta, .toolCall, .toolCallError, .unknown: false
        default: true
        }
    }

    /// The wire names of the known events that aren't terminal; keep in step with `isTerminal`. The client uses
    /// them for lines it can't decode (an unknown event always decodes, as `.unknown`).
    static let nonTerminalNames: Set<String> = [
        "progress", "download_progress", "prompt_progress", "chat_delta", "tool_call", "tool_call_error",
    ]
}

/// One decoded line from the worker's stdout.
struct EventLine: Sendable, Equatable {
    var id: String?
    var event: WorkerEvent

    private struct Header: Decodable {
        var v: Int?
        var id: String?
        var event: String
    }

    private struct ModelsPayload: Decodable {
        var models: [ModelInfo]
        var unusable: [UnusableModel]?
    }
    private struct DownloadProgressPayload: Decodable { var bytes: Int64; var total: Int64 }
    private struct CancelledPayload: Decodable { var atStep: Int? }
    private struct PromptProgressPayload: Decodable { var done: Int; var total: Int }
    private struct ChatDeltaPayload: Decodable { var channel: String; var text: String }
    private struct ToolCallErrorPayload: Decodable { var raw: String; var reason: String }

    /// A `tool_call`, read with `JSONSerialization` so that the argument keys stay as the model wrote them.
    private static func toolCall(_ line: Data) throws -> WorkerEvent {
        guard let object = try JSONSerialization.jsonObject(with: line) as? [String: Any],
            let callId = object["call_id"] as? String, let name = object["name"] as? String,
            case .object(let arguments) = JSONValue(any: object["arguments"] ?? NSNull())
        else {
            throw DecodingError.dataCorrupted(
                .init(codingPath: [], debugDescription: "tool_call needs a string call_id and name and an arguments object"))
        }
        return .toolCall(callId: callId, name: name, arguments: arguments.dictionary)
    }

    static func decode(_ line: Data) throws -> EventLine {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let header = try decoder.decode(Header.self, from: line)
        func payload<T: Decodable>(_ type: T.Type) throws -> T { try decoder.decode(type, from: line) }
        let event: WorkerEvent
        switch header.event {
        case "ready": event = .ready(try payload(ReadyInfo.self))
        case "models":
            let p = try payload(ModelsPayload.self)
            event = .models(p.models, unusable: p.unusable ?? [])
        case "download_progress":
            let p = try payload(DownloadProgressPayload.self)
            event = .downloadProgress(bytes: p.bytes, total: p.total)
        case "downloaded": event = .downloaded(try payload(DownloadedInfo.self))
        case "loaded": event = .loaded(try payload(LoadedInfo.self))
        case "progress": event = .progress(try payload(StepProgress.self))
        case "done": event = .done(try payload(JobDone.self))
        case "cancelled": event = .cancelled(atStep: try payload(CancelledPayload.self).atStep)
        case "stats": event = .stats(try payload(WorkerStats.self))
        case "unloaded": event = .unloaded
        case "bye": event = .bye
        case "error": event = .error(try payload(WorkerFailure.self))
        case "prompt_progress":
            let p = try payload(PromptProgressPayload.self)
            event = .promptProgress(done: p.done, total: p.total)
        case "chat_delta":
            let p = try payload(ChatDeltaPayload.self)
            event = .chatDelta(channel: p.channel, text: p.text)
        case "tool_call": event = try toolCall(line)
        case "tool_call_error":
            let p = try payload(ToolCallErrorPayload.self)
            event = .toolCallError(raw: p.raw, reason: p.reason)
        case "chat_done": event = .chatDone(try payload(ChatDone.self))
        default: event = .unknown(header.event)
        }
        return EventLine(id: header.id, event: event)
    }

    /// What can still be read from a line that `decode` rejects: its request id and event name, each when it
    /// is a string. The client uses them to end that request instead of waiting forever.
    struct Salvage: Decodable, Equatable {
        var id: String?
        var event: String?

        private enum CodingKeys: String, CodingKey { case id, event }

        init(id: String?, event: String?) {
            self.id = id
            self.event = event
        }

        init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            id = try? container.decode(String.self, forKey: .id)
            event = try? container.decode(String.self, forKey: .event)
        }

        /// Nil when the line isn't a JSON object.
        static func of(_ line: Data) -> Salvage? {
            try? JSONDecoder().decode(Salvage.self, from: line)
        }

        /// Whether the line ended its request. A line without a readable event name counts as terminal:
        /// waiting for another line could hang the request.
        var isTerminal: Bool {
            event.map { !WorkerEvent.nonTerminalNames.contains($0) } ?? true
        }
    }
}

/// Splits a byte stream into lines on `\n` only (see PROTOCOL.md, Transport).
struct LineBuffer: Sendable {
    private var bytes: [UInt8] = []
    static let maxLineBytes = 16 * 1024 * 1024

    /// Adds one byte; returns a finished line (without the newline) when `byte` ends one.
    mutating func append(_ byte: UInt8) -> Data? {
        if byte == 0x0A {
            defer { bytes.removeAll(keepingCapacity: true) }
            return Data(bytes)
        }
        if bytes.count < Self.maxLineBytes { bytes.append(byte) }
        return nil
    }

    /// Whatever is left when the stream ends, if anything.
    mutating func finish() -> Data? {
        guard !bytes.isEmpty else { return nil }
        defer { bytes.removeAll() }
        return Data(bytes)
    }
}
