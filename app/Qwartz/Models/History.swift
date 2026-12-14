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
    /// Image-to-image: the starting image and how much of it is kept (imported sidecars; jobs keep theirs in
    /// `paramsJSON`). Added after Milestone 5; SwiftData adds optional fields to existing files.
    var initImage: String?
    var imageStrength: Double?
    /// `"chat"` for an image a chat's `generate_image` made; nil for the user's own jobs and imported sidecars.
    /// Added with Milestone 8, a lightweight migration like `initImage`.
    var source: String?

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
    /// False once the row was deleted (History's refresh drops rows whose image is gone). A deleted row's
    /// fields that weren't loaded yet can't be read: SwiftData traps.
    var isLive: Bool { modelContext != nil && !isDeleted }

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
    /// Set when the History file couldn't be opened: History then lasts for this session only.
    let problem: String?
    private let trash: (URL) throws -> Void
    private var context: ModelContext { container.mainContext }

    init(container: ModelContainer, problem: String? = nil, trash: @escaping (URL) throws -> Void = HistoryStore.trashItem) {
        self.container = container
        self.problem = problem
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

    static var defaultFolder: URL { URL.applicationSupportDirectory.appending(path: "Qwartz", directoryHint: .isDirectory) }

    /// `History.store` in `folder` (`~/Library/Application Support/Qwartz` by default).
    static func onDisk(folder: URL = defaultFolder) throws -> HistoryStore {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return HistoryStore(container: try makeContainer(inMemory: false, url: folder.appending(path: "History.store")))
    }

    static func inMemory(problem: String? = nil) -> HistoryStore {
        // An in-memory SQLite store only fails if Core Data itself can't start.
        HistoryStore(container: try! makeContainer(inMemory: true), problem: problem)
    }

    /// The app's store: on disk, or in memory under tests (QWARTZ_HISTORY_IN_MEMORY=1) or if the file
    /// can't be opened (History then lasts for this session only, and `problem` says why).
    static func forApp(environment: [String: String], folder: URL = defaultFolder) -> HistoryStore {
        guard environment["QWARTZ_HISTORY_IN_MEMORY"] != "1" else { return inMemory() }
        do {
            return try onDisk(folder: folder)
        } catch {
            NSLog("Qwartz: History can't be opened, keeping it in memory: %@", String(describing: error))
            return inMemory(
                problem: "History can't be saved, so it lasts for this session only (\(error.localizedDescription)).")
        }
    }

    // MARK: Reading

    func items() -> [HistoryItem] {
        let newestFirst = FetchDescriptor<HistoryItem>(sortBy: [SortDescriptor(\.created, order: .reverse)])
        return (try? context.fetch(newestFirst)) ?? []
    }

    /// The row of the image at `path`, if any.
    func item(at path: String) -> HistoryItem? {
        var descriptor = FetchDescriptor<HistoryItem>(predicate: #Predicate { $0.imagePath == path })
        descriptor.fetchLimit = 1
        return try? context.fetch(descriptor).first
    }

    // MARK: Writing

    /// Adds a finished job. A row for the same image is replaced.
    func record(_ result: JobQueue.Result) {
        let job = result.job
        guard !job.isDownload else { return }  // a download makes no image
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
        if case .chat = job.owner { row.source = "chat" }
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
        case .download:
            return
        }
        context.insert(row)
        save()
    }

    /// Adds images under `folder` that have a `.metadata.json` sidecar and no row yet. Sidecars that can't
    /// be read, that have no image next to them or no prompt are skipped, and so are hidden folders and
    /// packages (a Photos library, an app). The walk and the parsing run off the main actor; only the inserts
    /// run on it. Returns how many were added.
    @discardableResult
    func importFolder(_ folder: URL) async -> Int {
        let known = items().map(\.imagePath)
        let found = await Task.detached(priority: .utility) { Self.scan(folder, known: known) }.value
        // Rows recorded while the scan ran win over their sidecars.
        let current = Set(items().map(\.imagePath))
        var added = 0
        for entry in found where !current.contains(entry.imagePath) {
            context.insert(entry.makeRow())
            added += 1
        }
        if added > 0 { save() }
        return added
    }

    /// Drops rows whose image is gone. Rows whose image sits on a drive that isn't mounted, or behind a link
    /// to one, are kept: they come back when the drive does.
    func removeMissing() async {
        let paths = items().map(\.imagePath)
        let missing = await Task.detached(priority: .utility) { Set(paths.filter { Self.isGone($0) }) }.value
        guard !missing.isEmpty else { return }
        for row in items() where missing.contains(row.imagePath) {
            context.delete(row)
        }
        save()
    }

    /// The image is gone for good: it's missing, and so is a folder above it that's an ordinary folder. A row is
    /// kept when Qwartz can't tell, because the image may come back or may only be out of reach:
    /// - a path it can't read (permissions, a privacy prompt that was denied, a network share that times out);
    /// - a drive that isn't mounted: missing from `volumes`, or a stale empty mount point left in it;
    /// - a link pointing nowhere (to such a drive).
    /// Mount points outside /Volumes (sshfs, rclone, autofs) look like ordinary folders: rows on one that isn't
    /// mounted are dropped.
    nonisolated static func isGone(_ path: String, volumes: String = "/Volumes") -> Bool {
        var url = URL(filePath: path)
        while true {
            switch FileState(url.path) {
            case .unknown, .danglingLink:
                return false
            case .present:
                if url.path == path { return false }
                // The first folder that's there (through a link, if it is one): a stale mount point if it's an
                // empty folder left in /Volumes.
                let real = url.resolvingSymlinksInPath()
                if real.deletingLastPathComponent().path == volumes {
                    let volume = try? real.resourceValues(forKeys: [.isVolumeKey]).isVolume
                    if volume != true { return false }
                }
                return true
            case .missing:
                let parent = url.deletingLastPathComponent()
                if parent.path == volumes { return false }  // a drive that isn't mounted
                if parent.path == url.path { return true }
                url = parent
            }
        }
    }

    /// What `lstat` says about a path. Only "no such file" counts as missing; any other error is unknown.
    private enum FileState {
        case present, missing, danglingLink, unknown

        nonisolated init(_ path: String) {
            var info = stat()
            guard lstat(path, &info) == 0 else {
                self = errno == ENOENT || errno == ENOTDIR ? .missing : .unknown
                return
            }
            guard info.st_mode & S_IFMT == S_IFLNK else {
                self = .present
                return
            }
            guard stat(path, &info) != 0 else {
                self = .present
                return
            }
            self = errno == ENOENT || errno == ENOTDIR ? .danglingLink : .unknown
        }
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

    /// What a sidecar holds, as a plain value so it can be read off the main actor.
    struct Imported: Sendable {
        var created: Date
        var kind: String
        var model: String
        var prompt: String
        var negativePrompt: String?
        var seed: Int?
        var steps: Int?
        var guidance: Double?
        var width: Int?
        var height: Int?
        var seconds: Double?
        var imagePath: String
        var metadataPath: String
        var maskPath: String?
        var references: [String]
        var initImage: String?
        var imageStrength: Double?

        func makeRow() -> HistoryItem {
            let row = HistoryItem(
                created: created, kind: kind, modelKey: model, modelLabel: model, prompt: prompt, imagePath: imagePath,
                references: references)
            row.negativePrompt = negativePrompt
            row.seed = seed
            row.steps = steps
            row.guidance = guidance
            row.width = width
            row.height = height
            row.seconds = seconds
            row.metadataPath = metadataPath
            row.maskPath = maskPath
            row.initImage = initImage
            row.imageStrength = imageStrength
            return row
        }
    }

    /// Walks `folder` for sidecars whose image isn't in `known` (compared by symlink-resolved path).
    nonisolated static func scan(_ folder: URL, known: [String]) -> [Imported] {
        // Paths relative to `folder` keep the caller's spelling (a URL enumerator may answer with
        // /private/var/… for /var/…).
        guard let walker = FileManager.default.enumerator(atPath: folder.path) else { return [] }
        var seen = Set(known.map(canonical))
        let dates = SidecarDates()
        var found: [Imported] = []
        while let relative = walker.nextObject() as? String {
            let name = (relative as NSString).lastPathComponent
            if walker.fileAttributes?[.type] as? FileAttributeType == .typeDirectory {
                let isPackage = (try? folder.appending(path: relative).resourceValues(forKeys: [.isPackageKey]).isPackage) ?? false
                if name.hasPrefix(".") || isPackage { walker.skipDescendants() }
                continue
            }
            guard !name.hasPrefix("."), name.hasSuffix(".metadata.json") else { continue }
            let sidecar = folder.appending(path: relative)
            let image = sidecar.deletingLastPathComponent().appending(path: String(name.dropLast(".metadata.json".count)) + ".png")
            let key = canonical(image.path)
            guard !seen.contains(key), FileManager.default.fileExists(atPath: image.path),
                let entry = imported(sidecar: sidecar, image: image, dates: dates)
            else { continue }
            found.append(entry)
            seen.insert(key)
        }
        return found
    }

    nonisolated private static func canonical(_ path: String) -> String {
        URL(filePath: path).resolvingSymlinksInPath().path
    }

    /// A sidecar written by mflux (the real engine) or by the fake engine.
    nonisolated private static func imported(sidecar: URL, image: URL, dates: SidecarDates) -> Imported? {
        guard let data = try? Data(contentsOf: sidecar),
            let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let prompt = json["prompt"] as? String
        else { return nil }
        let references = (json["references"] as? [String]) ?? (json["image_paths"] as? [String]) ?? []
        let isEdit = (json["mode"] as? String).map { $0 == "edit" } ?? !references.isEmpty
        let created =
            dates.parse(json["created_at"]) ?? dates.parse(json["created"])
            ?? (try? image.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .now
        var entry = Imported(
            created: created, kind: isEdit ? "edit" : "generate", model: json["model"] as? String ?? "unknown",
            prompt: prompt, negativePrompt: json["negative_prompt"] as? String, seed: json["seed"] as? Int,
            steps: json["steps"] as? Int, guidance: json["guidance"] as? Double, width: nil, height: nil,
            seconds: json["generation_time_seconds"] as? Double, imagePath: image.path, metadataPath: sidecar.path,
            maskPath: nil, references: references)
        // Image-to-image: mflux writes image_path, the fake engine init_image. mflux records the path as it was
        // typed, often relative to where the command ran, so a relative one is looked for next to the sidecar.
        if !isEdit, let start = (json["image_path"] as? String) ?? (json["init_image"] as? String) {
            let url = start.hasPrefix("/") ? URL(filePath: start) : sidecar.deletingLastPathComponent().appending(path: start)
            if start.hasPrefix("/") || FileManager.default.fileExists(atPath: url.path) {
                entry.initImage = url.path
                entry.imageStrength = json["image_strength"] as? Double
            }
        }
        if let width = json["width"] as? Int, let height = json["height"] as? Int {
            entry.width = width
            entry.height = height
        } else if let size = WorkerImage.pixelSize(at: image) {
            entry.width = Int(size.width)
            entry.height = Int(size.height)
        }
        let mask = image.deletingPathExtension().appendingPathExtension("mask.png")
        if let path = json["mask_path"] as? String {
            entry.maskPath = path
        } else if FileManager.default.fileExists(atPath: mask.path) {
            entry.maskPath = mask.path
        }
        return entry
    }
}

/// mflux writes local time without a zone ("2026-12-13T05:34:23.334263"); the fake engine writes ISO 8601
/// with a zone. One set of formatters per import, used on one thread.
private final class SidecarDates {
    private let iso = ISO8601DateFormatter()
    private let local: [DateFormatter] = ["yyyy-MM-dd'T'HH:mm:ss.SSSSSS", "yyyy-MM-dd'T'HH:mm:ss"].map { format in
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = format
        return formatter
    }

    func parse(_ value: Any?) -> Date? {
        guard let text = value as? String else { return nil }
        return iso.date(from: text) ?? local.lazy.compactMap { $0.date(from: text) }.first
    }
}
