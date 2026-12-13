import Foundation

// The app side of docs/PROTOCOL.md, "Hub helper". That file is the source of truth: change it first, then the
// helper, then this file. Lines are `{"event": …, …}` with snake_case keys, decoded with `.convertFromSnakeCase`.

/// Whether and how Qwartz can run a repo (PROTOCOL, Object shapes, Classification).
struct HubClassification: Codable, Sendable, Hashable {
    /// `chat`, `image`, `unsupported`, or `check` (the search metadata can't settle it; `inspect` will).
    var kind: String
    /// Why it can't run, for `unsupported`, written for the user.
    var reason: String?
    /// Caveats that don't block it ("Vision part unused", "Unquantized", …).
    var notes: [String]
    /// Chat: the mlx-lm `model_type`. Image: the built-in model it was made from.
    var base: String?
    var bits: Int?
    /// The built-in model this repo is.
    var builtin: String?

    var isRunnable: Bool { kind != "unsupported" }
}

/// One search hit. The classification is preliminary.
struct HubResult: Codable, Sendable, Hashable, Identifiable {
    var repo: String
    var downloads: Int?
    var likes: Int?
    /// ISO 8601.
    var lastModified: String?
    var library: String?
    var pipelineTag: String?
    /// `"auto"`, `"manual"`, or nil when the repo isn't gated.
    var gated: String?
    var params: Int64?
    /// An estimate of the weights' size, when the Hub's counts allow one.
    var bytes: Int64?
    /// `"fits"`, `"tight"` or `"too_big"`, or nil when it can't be told.
    var fit: String?
    var classification: HubClassification

    var id: String { repo }
}

struct HubFile: Codable, Sendable, Hashable {
    var path: String
    var size: Int64
}

/// A repo at a commit: what `install` would fetch, and the definitive classification.
struct HubInspection: Codable, Sendable, Hashable {
    var repo: String
    /// The full commit sha the revision resolved to; `install` takes only this.
    var sha: String
    var classification: HubClassification
    var files: [HubFile]
    var totalBytes: Int64
    var folderName: String
    var fit: String?
    var license: String?
    var gated: String?
    /// The exact `hf download` line, with the final folder.
    var command: String
}

/// One entry of the models folder.
struct HubInstalled: Codable, Sendable, Hashable, Identifiable {
    var name: String
    /// The entry in the models folder, not resolved through a symlink.
    var path: String
    /// `image`, `chat` or `unknown`.
    var kind: String
    var usable: Bool
    var problem: String?
    var sizeBytes: Int64
    var symlink: Bool
    /// It holds a complete install record: the only folders Qwartz may remove.
    var installedByQwartz: Bool
    var repo: String?
    var sha: String?
    var builtin: String?
    var label: String

    var id: String { path }
}

/// A `.installing-*` folder: an install that is running, paused, or was interrupted.
struct HubPaused: Codable, Sendable, Hashable, Identifiable {
    /// The final name, without `.installing-`.
    var name: String
    /// The staging folder.
    var path: String
    /// Nil when the record is missing or unreadable; then it can only be discarded.
    var repo: String?
    var sha: String?
    var doneBytes: Int64
    var totalBytes: Int64
    /// The folder's install lock is held: an attempt is still running.
    var pidAlive: Bool

    var id: String { path }
}

/// A built-in image model and whether it is complete in the Hugging Face cache.
struct HubBuiltinImage: Codable, Sendable, Hashable, Identifiable {
    var key: String
    var label: String
    var repo: String
    var bytes: Int64
    var cached: Bool

    var id: String { key }
}

/// Sampling defaults; nil leaves a setting to mlx-lm (PROTOCOL, Object shapes, Sampling). Shared with the chat
/// worker's `chat` command.
struct ChatSampling: Codable, Sendable, Hashable {
    var temperature: Double?
    var topP: Double?
    var topK: Int?
    var minP: Double?
    var presencePenalty: Double?
    var repetitionPenalty: Double?
}

/// A chat model: a built-in (installed or not) or a usable custom chat folder (PROTOCOL, ChatEntry).
struct ChatModelInfo: Codable, Sendable, Hashable, Identifiable {
    var key: String
    var label: String
    /// The pinned repo and commit for a built-in; nil for a custom folder.
    var repo: String?
    var revision: String?
    var bytes: Int64
    var folderName: String
    var thinking: Bool
    var tools: Bool
    var contextLimit: Int
    var maxTokens: Int
    var samplingThink: ChatSampling?
    var samplingPlain: ChatSampling
    var residentGb: Double
    /// `"quality"` or `"fast"` for the two built-ins.
    var role: String?
    var custom: Bool
    /// Its folder when installed.
    var path: String?
    var installed: Bool

    var id: String { key }
}

/// Everything installed, with no network.
struct HubScan: Codable, Sendable, Hashable {
    var installed: [HubInstalled]
    var paused: [HubPaused]
    var builtinImage: [HubBuiltinImage]
    /// The two built-ins first, installed or not, then every usable custom chat folder.
    var chatModels: [ChatModelInfo]
    var chatUnusable: [UnusableModel]
}

/// The first event of an install: what it fetches, where, and the command shown to the user.
struct HubPlan: Codable, Sendable, Hashable {
    var repo: String
    var sha: String
    var name: String
    var path: String
    var staging: String
    var files: [HubFile]
    var totalBytes: Int64
    var missingBytes: Int64
    var command: String
}

/// A pasted repo id, link or `hf download` line. `ignored` holds the words Qwartz doesn't use, tokens as `***`.
struct HubPasted: Codable, Sendable, Hashable {
    var repo: String
    var revision: String?
    var include: [String]
    var exclude: [String]
    var ignored: [String]
}

/// The Hugging Face account in use: `source` is `"settings"`, `"login"` or `"none"`.
struct HubWhoami: Codable, Sendable, Hashable {
    var user: String?
    var source: String
}

/// One line of the hub helper's stdout.
enum HubEvent: Sendable, Equatable {
    case scan(HubScan)
    case result(HubResult)
    case done(count: Int)
    case inspection(HubInspection)
    case plan(HubPlan)
    case progress(done: Int64, total: Int64, bytesPerSecond: Double)
    case installed(path: String, name: String, bytes: Int64)
    case paused(done: Int64, total: Int64)
    case whoami(HubWhoami)
    case parsed(HubPasted)
    /// The last line of a failed run. `HubRun` turns it into `HubError.failed` rather than passing it on.
    case error(code: String, message: String)
    /// An event this app doesn't know.
    case unknown(String)

    private struct Header: Decodable { var event: String }
    private struct Count: Decodable { var count: Int }
    private struct Progress: Decodable {
        var done: Int64
        var total: Int64
        var bytesPerSecond: Double
        // `bytes_per_s`, as `.convertFromSnakeCase` spells it.
        enum CodingKeys: String, CodingKey { case done, total, bytesPerSecond = "bytesPerS" }
    }
    private struct Installed: Decodable { var path: String; var name: String; var bytes: Int64 }
    private struct Paused: Decodable { var done: Int64; var total: Int64 }
    private struct Failure: Decodable { var code: String; var message: String }

    /// The `event` a line names, whether or not the rest of it decodes; nil when it isn't a JSON object with one.
    static func name(of line: Data) -> String? {
        try? JSONDecoder().decode(Header.self, from: line).event
    }

    static func decode(_ line: Data) throws -> HubEvent {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        func payload<T: Decodable>(_ type: T.Type) throws -> T { try decoder.decode(type, from: line) }
        switch try payload(Header.self).event {
        case "scan": return .scan(try payload(HubScan.self))
        case "result": return .result(try payload(HubResult.self))
        case "done": return .done(count: try payload(Count.self).count)
        case "inspection": return .inspection(try payload(HubInspection.self))
        case "plan": return .plan(try payload(HubPlan.self))
        case "progress":
            let p = try payload(Progress.self)
            return .progress(done: p.done, total: p.total, bytesPerSecond: p.bytesPerSecond)
        case "installed":
            let p = try payload(Installed.self)
            return .installed(path: p.path, name: p.name, bytes: p.bytes)
        case "paused":
            let p = try payload(Paused.self)
            return .paused(done: p.done, total: p.total)
        case "whoami": return .whoami(try payload(HubWhoami.self))
        case "parsed": return .parsed(try payload(HubPasted.self))
        case "error":
            let p = try payload(Failure.self)
            return .error(code: p.code, message: p.message)
        case let other: return .unknown(other)
        }
    }
}
