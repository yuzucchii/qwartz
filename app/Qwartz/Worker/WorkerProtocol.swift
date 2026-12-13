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

enum WorkerCommand: Sendable, Equatable {
    case hello
    case models
    case stats
    case cancel(target: String)
    case download(DownloadParams)
    case load(LoadParams)
    case unload
    case generate(GenerateParams)
    case edit(EditParams)
    case shutdown

    var name: String {
        switch self {
        case .hello: "hello"
        case .models: "models"
        case .stats: "stats"
        case .cancel: "cancel"
        case .download: "download"
        case .load: "load"
        case .unload: "unload"
        case .generate: "generate"
        case .edit: "edit"
        case .shutdown: "shutdown"
        }
    }

    /// Work commands run one at a time in the worker (PROTOCOL.md, Concurrency).
    var isWork: Bool {
        switch self {
        case .download, .load, .unload, .generate, .edit: true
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
        case .hello, .models, .stats, .unload, .shutdown: nil
        case .cancel(let target): CancelParams(target: target)
        case .download(let p): p
        case .load(let p): p
        case .generate(let p): p
        case .edit(let p): p
        }
    }

    /// One protocol line, newline included.
    func encodedLine(id: String) throws -> Data {
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        encoder.outputFormatting = [.withoutEscapingSlashes, .sortedKeys]
        var data = try encoder.encode(Envelope(id: id, cmd: name, params: params))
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
    var families: [String]
    var engine: String
    var mflux: String?
    var mlx: String?
    var python: String?
    var chip: String?
    var ramGb: Double?
    var gpuWorkingSetGb: Double?
    /// The custom models folder the worker scans, or nil.
    var modelsDir: String?

    enum CodingKeys: String, CodingKey {
        case protocolVersion = "protocol"
        case pid, families, engine, mflux, mlx, python, chip, ramGb, gpuWorkingSetGb, modelsDir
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

    var id: String { key }
    var defaultCheckpoint: CheckpointInfo? { checkpoints.first }
    var supportsImageToImage: Bool { modes.contains("img2img") }
    var supportsEdit: Bool { modes.contains("edit") }
    var supportsMask: Bool { modes.contains("mask") }
    var isCustom: Bool { custom == true }
}

/// A folder in the custom models folder that can't run. `problem` is written for the user.
struct UnusableModel: Decodable, Sendable, Hashable, Identifiable {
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
    var checkpoint: String
    var bits: Int?
    var lazy: Bool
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
    /// An event this app doesn't know. The protocol says to ignore it.
    case unknown(String)

    /// The last event a request gets (PROTOCOL.md, Concurrency).
    var isTerminal: Bool {
        switch self {
        case .downloadProgress, .progress, .unknown: false
        default: true
        }
    }

    /// The wire names of the known events that aren't terminal; keep in step with `isTerminal`. The client uses
    /// them for lines it can't decode (an unknown event always decodes, as `.unknown`).
    static let nonTerminalNames: Set<String> = ["progress", "download_progress"]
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
