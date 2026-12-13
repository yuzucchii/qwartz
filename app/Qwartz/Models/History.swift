import Foundation
import ImageIO
import SwiftData

/// One finished image. Rows come from jobs this app ran (with their exact request in `paramsJSON`) or are
/// imported from `.metadata.json` sidecars in the output folder (no `paramsJSON`).
@Model
final class HistoryItem {
    var id: UUID
    var created: Date
    /// "generate" or "edit".
    var kind: String
    /// The registry key for jobs this app ran; for imported mflux sidecars, mflux's model name.
    var modelKey: String
    var modelLabel: String
    var prompt: String
    var negativePrompt: String?
    var seed: Int?
    var steps: Int?
    var guidance: Double?
    var width: Int?
    var height: Int?
    var seconds: Double?
    var peakMemoryGB: Double?
    @Attribute(.unique) var imagePath: String
    var metadataPath: String?
    var maskPath: String?
    var references: [String]
    var paramsJSON: Data?

    init(
        created: Date, kind: String, modelKey: String, modelLabel: String, prompt: String, imagePath: String,
        references: [String] = []
    ) {
        id = UUID()
        self.created = created
        self.kind = kind
        self.modelKey = modelKey
        self.modelLabel = modelLabel
        self.prompt = prompt
        self.imagePath = imagePath
        self.references = references
    }

    var imageURL: URL { URL(filePath: imagePath) }
    var isEdit: Bool { kind == "edit" }

    /// The request that made this image, for Reuse Settings (nil for imported rows).
    var generateParams: GenerateParams? {
        guard kind == "generate", let paramsJSON else { return nil }
        return try? JSONDecoder().decode(GenerateParams.self, from: paramsJSON)
    }

    var editParams: EditParams? {
        guard kind == "edit", let paramsJSON else { return nil }
        return try? JSONDecoder().decode(EditParams.self, from: paramsJSON)
    }
}

/// Reads and writes History rows (SwiftData). Views read the same container with `@Query`.
@MainActor
final class HistoryStore {
    let container: ModelContainer
    private let trash: (URL) throws -> Void
    private var context: ModelContext { container.mainContext }

    init(container: ModelContainer, trash: @escaping (URL) throws -> Void = HistoryStore.trashItem) {
        self.container = container
        self.trash = trash
    }

    nonisolated static func trashItem(_ url: URL) throws {
        try FileManager.default.trashItem(at: url, resultingItemURL: nil)
    }

    static func makeContainer(inMemory: Bool, url: URL? = nil) throws -> ModelContainer {
        let configuration =
            if inMemory {
                ModelConfiguration(UUID().uuidString, isStoredInMemoryOnly: true)
            } else {
                ModelConfiguration(url: url!)
            }
        return try ModelContainer(for: HistoryItem.self, configurations: configuration)
    }

    /// `~/Library/Application Support/Qwartz/History.store`.
    static func onDisk() throws -> HistoryStore {
        let folder = URL.applicationSupportDirectory.appending(path: "Qwartz", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return HistoryStore(container: try makeContainer(inMemory: false, url: folder.appending(path: "History.store")))
    }

    static func inMemory() -> HistoryStore {
        // An in-memory SQLite store only fails if Core Data itself can't start.
        HistoryStore(container: try! makeContainer(inMemory: true))
    }

    /// The app's store: on disk, or in memory under tests (QWARTZ_HISTORY_IN_MEMORY=1) or if the file
    /// can't be opened (History then lasts for this session only; the reason is logged).
    static func forApp(environment: [String: String]) -> HistoryStore {
        guard environment["QWARTZ_HISTORY_IN_MEMORY"] != "1" else { return inMemory() }
        do {
            return try onDisk()
        } catch {
            NSLog("Qwartz: History can't be opened, keeping it in memory: %@", String(describing: error))
            return inMemory()
        }
    }

    // MARK: Reading

    func items() -> [HistoryItem] {
        let newestFirst = FetchDescriptor<HistoryItem>(sortBy: [SortDescriptor(\.created, order: .reverse)])
        return (try? context.fetch(newestFirst)) ?? []
    }

    private func item(at path: String) -> HistoryItem? {
        var descriptor = FetchDescriptor<HistoryItem>(predicate: #Predicate { $0.imagePath == path })
        descriptor.fetchLimit = 1
        return try? context.fetch(descriptor).first
    }

    // MARK: Writing

    /// Adds a finished job. A row for the same image is replaced.
    func record(_ result: JobQueue.Result) {
        let job = result.job
        if let old = item(at: result.url.path) { context.delete(old) }
        let row = HistoryItem(
            created: result.finishedAt, kind: job.isEdit ? "edit" : "generate", modelKey: job.model.key,
            modelLabel: job.model.label, prompt: job.prompt, imagePath: result.url.path)
        row.seed = job.seed
        row.width = result.width
        row.height = result.height
        row.seconds = result.seconds
        row.peakMemoryGB = result.peakMemoryGB
        row.metadataPath = result.metadataURL?.path
        switch job.work {
        case .generate(let params):
            row.negativePrompt = params.negativePrompt
            row.steps = params.steps
            row.guidance = params.guidance
            row.paramsJSON = try? JSONEncoder().encode(params)
        case .edit(let params):
            row.negativePrompt = params.negativePrompt
            row.steps = params.steps
            row.guidance = params.guidance
            row.references = params.references
            row.maskPath = params.maskPath
            row.paramsJSON = try? JSONEncoder().encode(params)
        }
        context.insert(row)
        save()
    }

    /// Adds images under `folder` that have a `.metadata.json` sidecar and no row yet. Sidecars that can't
    /// be read, that have no image next to them or no prompt are skipped. Returns how many were added.
    @discardableResult
    func importFolder(_ folder: URL) -> Int {
        // Paths relative to `folder` keep the caller's spelling (a URL enumerator may answer with
        // /private/var/… for /var/…); rows are matched by their symlink-resolved path.
        guard let walker = FileManager.default.enumerator(atPath: folder.path) else { return 0 }
        var known = Set(items().map { Self.canonical($0.imagePath) })
        var added = 0
        while let relative = walker.nextObject() as? String {
            let name = (relative as NSString).lastPathComponent
            if name.hasPrefix(".") {
                if walker.fileAttributes?[.type] as? FileAttributeType == .typeDirectory { walker.skipDescendants() }
                continue
            }
            guard name.hasSuffix(".metadata.json") else { continue }
            let sidecar = folder.appending(path: relative)
            let image = sidecar.deletingLastPathComponent().appending(path: String(name.dropLast(".metadata.json".count)) + ".png")
            let key = Self.canonical(image.path)
            guard !known.contains(key), FileManager.default.fileExists(atPath: image.path),
                let row = Self.row(sidecar: sidecar, image: image)
            else { continue }
            context.insert(row)
            known.insert(key)
            added += 1
        }
        if added > 0 { save() }
        return added
    }

    /// Drops rows whose image is gone.
    func removeMissing() {
        var removed = false
        for row in items() where !FileManager.default.fileExists(atPath: row.imagePath) {
            context.delete(row)
            removed = true
        }
        if removed { save() }
    }

    /// Moves the image, its sidecar and its mask to the Trash, then deletes the row. If the image can't be
    /// trashed the row stays and the error is thrown.
    func moveToTrash(_ row: HistoryItem) throws {
        let files = [row.imageURL] + [row.metadataPath, row.maskPath].compactMap { $0.map { URL(filePath: $0) } }
        var failure: (any Error)?
        for url in files where FileManager.default.fileExists(atPath: url.path) {
            do { try trash(url) } catch { failure = failure ?? error }
        }
        if !FileManager.default.fileExists(atPath: row.imagePath) {
            context.delete(row)
            save()
        }
        if let failure { throw failure }
    }

    private func save() {
        do {
            try context.save()
        } catch {
            NSLog("Qwartz: History couldn't be saved: %@", String(describing: error))
        }
    }

    // MARK: Sidecars

    private static func canonical(_ path: String) -> String {
        URL(filePath: path).resolvingSymlinksInPath().path
    }

    /// A row from a sidecar written by mflux (the real engine) or by the fake engine.
    private static func row(sidecar: URL, image: URL) -> HistoryItem? {
        guard let data = try? Data(contentsOf: sidecar),
            let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let prompt = json["prompt"] as? String
        else { return nil }
        let references = (json["references"] as? [String]) ?? (json["image_paths"] as? [String]) ?? []
        let isEdit = (json["mode"] as? String).map { $0 == "edit" } ?? !references.isEmpty
        let model = json["model"] as? String ?? "unknown"
        let created =
            date(json["created_at"]) ?? date(json["created"])
            ?? (try? image.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .now
        let row = HistoryItem(
            created: created, kind: isEdit ? "edit" : "generate", modelKey: model, modelLabel: model, prompt: prompt,
            imagePath: image.path, references: references)
        row.negativePrompt = json["negative_prompt"] as? String
        row.seed = json["seed"] as? Int
        row.steps = json["steps"] as? Int
        row.guidance = json["guidance"] as? Double
        row.seconds = json["generation_time_seconds"] as? Double
        row.metadataPath = sidecar.path
        if let width = json["width"] as? Int, let height = json["height"] as? Int {
            row.width = width
            row.height = height
        } else if let size = EditModel.imageSize(at: image) {
            row.width = Int(size.width)
            row.height = Int(size.height)
        }
        let mask = image.deletingPathExtension().appendingPathExtension("mask.png")
        if let path = json["mask_path"] as? String {
            row.maskPath = path
        } else if FileManager.default.fileExists(atPath: mask.path) {
            row.maskPath = mask.path
        }
        return row
    }

    /// mflux writes local time without a zone ("2026-12-13T05:34:23.334263"); the fake engine writes ISO 8601
    /// with a zone.
    private static func date(_ value: Any?) -> Date? {
        guard let text = value as? String else { return nil }
        if let date = ISO8601DateFormatter().date(from: text) { return date }
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        for format in ["yyyy-MM-dd'T'HH:mm:ss.SSSSSS", "yyyy-MM-dd'T'HH:mm:ss"] {
            formatter.dateFormat = format
            if let date = formatter.date(from: text) { return date }
        }
        return nil
    }
}
