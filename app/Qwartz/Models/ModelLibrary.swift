import Darwin
import Foundation
import Observation

/// The Models screen's state (spec G, "Models"): Hugging Face search, the selected repo, what the models folder
/// holds, and installs, one at a time. Everything comes from the hub helper (docs/PROTOCOL.md, "Hub helper"), never
/// from a worker, so the screen works whether or not the workers run.
@MainActor
@Observable
final class ModelLibrary {
    enum Kind: String, CaseIterable, Identifiable {
        case all, chat, image
        var id: String { rawValue }

        var title: String {
            switch self {
            case .all: "All"
            case .chat: "Chat"
            case .image: "Image"
            }
        }

        /// The helper's `--kind`.
        var argument: String { self == .all ? "any" : rawValue }
    }

    enum Sort: String, CaseIterable, Identifiable {
        case downloads, likes, updated, trending
        var id: String { rawValue }

        var title: String {
            switch self {
            case .downloads: "Downloads"
            case .likes: "Likes"
            case .updated: "Recently updated"
            case .trending: "Trending"
            }
        }
    }

    /// One install in the queue. A finished or paused install leaves the list (the scan then shows it as installed
    /// or paused); a failed one stays, with the reason, until `cancel` dismisses it.
    struct Install: Identifiable, Equatable, Sendable {
        enum State: Equatable, Sendable {
            case queued
            case running(done: Int64, total: Int64, bytesPerSecond: Double)
            case failed(String)
        }

        let id = UUID()
        var repo: String
        var sha: String
        /// The folder it installs to, in the models folder.
        var name: String
        var include: [String] = []
        var exclude: [String] = []
        /// The size known before the helper's plan arrives: the inspection's total, or the paused install's.
        var expectedBytes: Int64 = 0
        var state: State = .queued

        var isRunning: Bool {
            if case .running = state { return true }
            return false
        }

        var isFailed: Bool {
            if case .failed = state { return true }
            return false
        }
    }

    /// The `--include` and `--exclude` patterns a selection was inspected with; its install uses the same.
    private struct Patterns: Equatable {
        var include: [String] = []
        var exclude: [String] = []
    }

    private struct ActiveRun {
        var id: Install.ID
        var run: HubRun
    }

    static let searchLimit = 30

    let settings: AppSettings
    @ObservationIgnored private let trash: (URL) throws -> Void

    // MARK: Search

    var query = ""
    var kind: Kind = .all
    var sort: Sort = .downloads
    /// "Only what Qwartz can run": hides `unsupported` results.
    var onlyRunnable = true
    /// Every result of the last search, runnable or not.
    private(set) var allResults: [HubResult] = []
    private(set) var searching = false
    /// Why the last search or pasted line failed, written for the user.
    private(set) var searchError: String?

    /// The last search's results, without the unrunnable ones while `onlyRunnable` is on.
    var results: [HubResult] {
        onlyRunnable ? allResults.filter(\.classification.isRunnable) : allResults
    }

    // MARK: Selection

    /// The repo last selected, while it is inspected and after.
    private(set) var selectedRepo: String?
    private(set) var selected: HubInspection?
    private(set) var inspecting = false
    /// Why the last selection couldn't be inspected.
    private(set) var selectionError: String?
    /// The words of a pasted `hf download` line that Qwartz doesn't use (tokens shown as `***`).
    private(set) var ignoredWords: [String] = []
    @ObservationIgnored private var selectedPatterns = Patterns()

    // MARK: Inventory and installs

    private(set) var scan: HubScan?
    private(set) var scanError: String?
    private(set) var installs: [Install] = []
    /// The last failure of an action on the screen (install, resume, remove, discard), until dismissed.
    var message: String?

    // MARK: Account

    var whoami: HubWhoami?
    private(set) var whoamiError: String?
    private(set) var checkingAccount = false
    /// Whether Settings holds a token.
    private(set) var hasToken = false

    // MARK: Hooks

    /// Called after an install finishes or a folder is removed, so the image worker lists its models again.
    @ObservationIgnored var onChange: (() -> Void)?
    /// Asks the app to queue the image worker's `download` of a built-in image model (by key).
    @ObservationIgnored var onDownloadBuiltinImage: ((String) -> Void)?
    /// Called after the Settings token is saved or cleared: a running image worker keeps the token it started with.
    @ObservationIgnored var onTokenChange: (() -> Void)?
    /// The image worker's GPU working set in bytes, when it is known, for the fit label.
    @ObservationIgnored var workingSetBytes: () -> Int64? = { nil }

    @ObservationIgnored private var searchGeneration = 0
    @ObservationIgnored private var selectGeneration = 0
    @ObservationIgnored private var scanGeneration = 0
    @ObservationIgnored private var appliedScanGeneration = 0
    @ObservationIgnored private var whoamiGeneration = 0
    @ObservationIgnored private var installer: Task<Void, Never>?
    @ObservationIgnored private var activeRun: ActiveRun?
    /// Installs asked to stop before their run had started.
    @ObservationIgnored private var stopping: Set<Install.ID> = []
    @ObservationIgnored private var pausing = false

    init(settings: AppSettings, trash: @escaping (URL) throws -> Void = HistoryStore.trashItem) {
        self.settings = settings
        self.trash = trash
    }

    private var modelsFolder: URL { settings.customModelsFolder }

    /// A client with the token as it is now.
    private func hub() throws -> HubClient {
        guard let configuration = settings.hubConfiguration() else {
            throw HubError.launchFailed("No worker folder is set, so Qwartz can't reach Hugging Face. Choose one in Settings.")
        }
        return HubClient(configuration: configuration)
    }

    // MARK: Search and selection

    /// Searches Hugging Face for `query`, with the kind and sort chosen. A newer search wins over an older one.
    /// A link, an `hf download` line or text that may hold a token is never searched for: it goes to `submit`, which
    /// gives it to the helper over stdin (spec H), as when a new kind or sort runs the search again.
    func search() async {
        let text = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard Self.isSearchText(text) else {
            await submit(text)
            return
        }
        searchGeneration += 1
        let generation = searchGeneration
        searching = true
        searchError = nil
        do {
            let found = try await hub().search(
                query: text, kind: kind.argument, sort: sort.rawValue, limit: Self.searchLimit,
                workingSetBytes: workingSetBytes())
            guard generation == searchGeneration else { return }
            allResults = found
        } catch {
            guard generation == searchGeneration else { return }
            allResults = []
            searchError = error.localizedDescription
        }
        searching = false
    }

    /// Inspects `repo` at `revision` (default `main`) with these patterns: its files, size, fit and the command.
    func select(repo: String, revision: String? = nil, include: [String] = [], exclude: [String] = []) async {
        selectGeneration += 1
        let generation = selectGeneration
        selectedRepo = repo
        inspecting = true
        selectionError = nil
        ignoredWords = []
        do {
            let inspection = try await hub().inspect(
                repo: repo, revision: revision, include: include, exclude: exclude, modelsDir: modelsFolder,
                workingSetBytes: workingSetBytes())
            guard generation == selectGeneration else { return }
            selected = inspection
            selectedPatterns = Patterns(include: include, exclude: exclude)
        } catch {
            guard generation == selectGeneration else { return }
            selected = nil
            selectionError = error.localizedDescription
        }
        inspecting = false
    }

    /// The search field's Return: a repo id, a Hugging Face link or an `hf download` line selects that repo (the
    /// helper parses it, so a token pasted with it never reaches argv); anything else is a search. The pasted text
    /// then leaves the field, which a new kind or sort searches again: it shows the repo instead, and after a
    /// refusal it is cleared if it may hold a token (else kept, to be corrected).
    func submit(_ text: String) async {
        let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        searchError = nil
        guard Self.looksPasted(text) else {
            query = text
            await search()
            return
        }
        do {
            let pasted = try await hub().parse(text)
            query = pasted.repo
            await select(repo: pasted.repo, revision: pasted.revision, include: pasted.include, exclude: pasted.exclude)
            if selectedRepo == pasted.repo { ignoredWords = pasted.ignored }
        } catch {
            if HubClient.mayHoldToken(text) { query = "" }
            searchError = error.localizedDescription
        }
    }

    /// Whether `text` reads as something to parse rather than words to search for. Text that may hold a token
    /// always does, so it goes to the helper's stdin whatever its shape.
    nonisolated static func looksPasted(_ text: String) -> Bool {
        if HubClient.mayHoldToken(text) { return true }
        let lower = text.lowercased()
        let links = ["http://", "https://", "hf.co/", "huggingface.co/", "www.huggingface.co/"]
        if links.contains(where: { lower.hasPrefix($0) }) { return true }
        if lower.range(of: #"(^|\s)(hf|huggingface-cli)\s+download(\s|$)"#, options: .regularExpression) != nil {
            return true
        }
        return isRepoID(text)
    }

    /// `org/name`, alone.
    nonisolated static func isRepoID(_ text: String) -> Bool {
        text.range(of: #"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9._-]+$"#, options: .regularExpression) != nil
    }

    /// Whether `search()` may send `text` to Hugging Face as search words: anything but a link, an `hf download`
    /// line or text that may hold a token. A repo id is searched for as it is (the field shows one after a paste).
    nonisolated static func isSearchText(_ text: String) -> Bool {
        !looksPasted(text) || (isRepoID(text) && !HubClient.mayHoldToken(text))
    }

    // MARK: Inventory

    /// Lists the models folder again (no network). When calls overlap, the newest scan to finish wins, so after
    /// this returns `scan` is no older than the call. A cancelled call (a view's `.task` whose view went away)
    /// leaves the list and its error as they were.
    func refresh() async {
        scanGeneration += 1
        let generation = scanGeneration
        do {
            let found = try await hub().scan(modelsDir: modelsFolder)
            guard generation > appliedScanGeneration else { return }
            appliedScanGeneration = generation
            scan = found
            scanError = nil
        } catch {
            guard !Self.wasCancelled(error), generation > appliedScanGeneration else { return }
            appliedScanGeneration = generation
            scanError = error.localizedDescription
        }
    }

    /// The scan's paused installs, without those this screen is installing now (they show under Installing).
    var pausedInstalls: [HubPaused] {
        let active = Set(installs.filter { !$0.isFailed }.map(\.name))
        return (scan?.paused ?? []).filter { !active.contains($0.name) }
    }

    /// What the detail pane offers for an inspected repo.
    enum InstallState: Equatable {
        case available
        case installing
        /// In this folder of the models folder.
        case installed(in: String)
    }

    /// Decided by the repo, not only the folder name: two repos can share a name (`a/Qwen3-8B-4bit`,
    /// `b/Qwen3-8B-4bit`), and an inspection made before another repo took the name still names that folder (the
    /// helper then installs to `<name>--<author>`).
    func installState(of inspection: HubInspection) -> InstallState {
        let installed = scan?.installed ?? []
        // Its folder, when that holds this repo or a folder of the user's (no record): the helper calls either
        // installed. Else any folder that holds this repo.
        let found =
            installed.first { $0.name == inspection.folderName && ($0.repo.map { Self.sameRepo($0, inspection.repo) } ?? true) }
            ?? installed.first { $0.repo.map { Self.sameRepo($0, inspection.repo) } ?? false }
        if let found { return .installed(in: found.name) }
        return isInstalling(inspection.repo) ? .installing : .available
    }

    /// Whether `repo` is queued or installing now.
    func isInstalling(_ repo: String) -> Bool {
        installs.contains { !$0.isFailed && Self.sameRepo($0.repo, repo) }
    }

    /// Repo ids name the same repo whatever their case, as on the Hub.
    nonisolated static func sameRepo(_ a: String, _ b: String) -> Bool {
        a.lowercased() == b.lowercased()
    }

    // MARK: Installs

    /// Queues an install of an inspected repo, with the patterns it was inspected with. Installs run one at a time.
    func install(_ inspection: HubInspection) {
        let patterns = inspection == selected ? selectedPatterns : Patterns()
        enqueue(
            Install(
                repo: inspection.repo, sha: inspection.sha, name: inspection.folderName, include: patterns.include,
                exclude: patterns.exclude, expectedBytes: inspection.totalBytes))
    }

    /// Queues a paused install again. The helper takes its patterns from the folder's record, so only the repo, the
    /// commit and the name go with it.
    func resume(_ paused: HubPaused) async {
        guard let repo = paused.repo, let sha = paused.sha else {
            message = "Qwartz can't read the record of the paused install \(paused.name), so it can only be discarded."
            return
        }
        enqueue(Install(repo: repo, sha: sha, name: paused.name, expectedBytes: paused.totalBytes))
    }

    /// Removes a queued or failed install from the list, or pauses the running one (its folder stays for Resume).
    func cancel(_ id: Install.ID) {
        guard let install = installs.first(where: { $0.id == id }) else { return }
        guard install.isRunning else {
            installs.removeAll { $0.id == id }
            return
        }
        stopping.insert(id)
        if let activeRun, activeRun.id == id { activeRun.run.cancel() }
    }

    /// The install transferring now, if any.
    var runningInstall: Install? { installs.first(where: \.isRunning) }

    /// Pauses the running install and drops the queued ones, then waits until the helper has stopped (before the
    /// app quits: the folder stays for Resume).
    func pauseAll() async {
        pausing = true
        installs.removeAll { $0.state == .queued }
        for install in installs where install.isRunning { cancel(install.id) }
        await installer?.value
        pausing = false
        // Anything queued while this waited runs as usual (when the app quits, nothing is).
        if installs.contains(where: { $0.state == .queued }) { startInstalling() }
    }

    /// Installs a built-in chat model at its pinned commit: selects it (so the detail shows what it fetches), then
    /// queues it.
    func installBuiltinChat(_ key: String) async {
        if scan == nil { await refresh() }
        guard let model = scan?.chatModels.first(where: { $0.key == key && !$0.custom }), let repo = model.repo,
            let sha = model.revision
        else {
            message = "Qwartz doesn't know the chat model \(key)."
            return
        }
        await select(repo: repo, revision: sha)
        guard let selected, selected.repo == repo, selected.sha == sha else {
            message = selectionError ?? "Qwartz couldn't look up \(model.label) on Hugging Face."
            return
        }
        install(selected)
    }

    /// A built-in image model goes to the Hugging Face cache through the image worker's `download`, which waits
    /// its turn in the image queue.
    func downloadBuiltinImage(_ key: String) {
        onDownloadBuiltinImage?(key)
    }

    /// Queues `install` unless the same repo is already queued or installing in that folder. Another repo with the
    /// same folder name queues: the helper installs it beside (`<name>--<author>`).
    private func enqueue(_ install: Install) {
        func same(_ other: Install) -> Bool { other.name == install.name && Self.sameRepo(other.repo, install.repo) }
        guard !installs.contains(where: { same($0) && !$0.isFailed }) else {
            message = "Qwartz is already installing \(install.repo) in \(install.name)."
            return
        }
        // An earlier failed attempt of this repo gives way, whatever folder the helper's plan renamed its row to.
        installs.removeAll { $0.isFailed && Self.sameRepo($0.repo, install.repo) }
        installs.append(install)
        message = nil
        startInstalling()
    }

    private func startInstalling() {
        guard installer == nil, !pausing else { return }
        installer = Task { [weak self] in
            await self?.runQueuedInstalls()
            self?.installer = nil
        }
    }

    private func runQueuedInstalls() async {
        while !pausing, let next = installs.first(where: { $0.state == .queued }) {
            await run(next)
        }
    }

    private enum Outcome: Equatable {
        case installed, paused, stopped
        case failed(String)
    }

    private func run(_ install: Install) async {
        let id = install.id
        update(id) { $0.state = .running(done: 0, total: install.expectedBytes, bytesPerSecond: 0) }
        var outcome = Outcome.stopped
        do {
            let hubRun = try await hub().install(
                repo: install.repo, sha: install.sha, modelsDir: modelsFolder, name: install.name,
                include: install.include, exclude: install.exclude)
            activeRun = ActiveRun(id: id, run: hubRun)
            defer { activeRun = nil }
            if stopping.contains(id) { hubRun.cancel() }
            for try await event in hubRun.events {
                switch event {
                case .plan(let plan):
                    update(id) {
                        // The folder the helper chose: `<name>--<author>` when another repo has taken the name.
                        $0.name = plan.name
                        $0.state = .running(done: plan.totalBytes - plan.missingBytes, total: plan.totalBytes, bytesPerSecond: 0)
                    }
                case .progress(let done, let total, let rate):
                    update(id) { $0.state = .running(done: done, total: total, bytesPerSecond: rate) }
                case .installed:
                    outcome = .installed
                case .paused:
                    outcome = .paused
                default:
                    break
                }
            }
            if outcome == .stopped, !stopping.contains(id) {
                // A clean exit without `installed` or `paused`: a helper from another version.
                outcome = .failed(HubError.noReply(logTail: hubRun.logTail()).localizedDescription)
            }
        } catch {
            outcome = .failed(error.localizedDescription)
        }
        stopping.remove(id)
        if case .failed(let why) = outcome {
            update(id) { $0.state = .failed(why) }
        }
        // Read the folder before the row leaves Installing, so the model moves to Installed (or Paused) at once.
        if !pausing { await refresh() }
        if !(installs.first { $0.id == id }?.isFailed ?? true) {
            installs.removeAll { $0.id == id }
        }
        if outcome == .installed { onChange?() }
    }

    private func update(_ id: Install.ID, _ change: (inout Install) -> Void) {
        guard let index = installs.firstIndex(where: { $0.id == id }) else { return }
        change(&installs[index])
    }

    // MARK: Removing

    /// Moves a folder Qwartz installed to the Trash. Only a real folder in the models folder whose install record
    /// says `complete` qualifies, whatever `item` claims; the user's own folders and links are never touched.
    func remove(_ item: HubInstalled) throws {
        let folder = URL(filePath: item.path, directoryHint: .isDirectory)
        let notOurs = LibraryError(
            "Qwartz didn't install \(item.label), so it won't remove it. It removes only the folders it installed; your own folders and links are never changed."
        )
        guard item.installedByQwartz, !item.symlink, !item.name.isEmpty, !item.name.hasPrefix("."),
            folder.lastPathComponent == item.name, Self.sameFolder(folder.deletingLastPathComponent(), modelsFolder)
        else { throw item.symlink ? Self.linkRefusal(item) : notOurs }
        guard Self.isRealFolder(folder) else { throw Self.linkRefusal(item) }
        guard Self.hasCompleteRecord(folder) else { throw notOurs }
        try trash(folder)
        onChange?()
        Task { await refresh() }
    }

    /// Discards a paused install: stops an attempt that still runs in its folder (by the install lock, never by
    /// the record's pid), then moves the staging folder to the Trash.
    func discard(_ paused: HubPaused) async throws {
        let staging = URL(filePath: paused.path, directoryHint: .isDirectory)
        guard !paused.name.isEmpty, !paused.name.contains("/"), staging.lastPathComponent == ".installing-\(paused.name)",
            Self.sameFolder(staging.deletingLastPathComponent(), modelsFolder), Self.isRealFolder(staging)
        else {
            throw LibraryError("\(paused.path) isn't a paused install in the models folder, so Qwartz leaves it alone.")
        }
        let name = paused.name
        let lock = try await Task.detached(priority: .userInitiated) {
            try InstallLock.stopAttempt(in: staging, name: name)
        }.value
        do {
            try trash(staging)
        } catch {
            lock.release()
            throw error
        }
        lock.release()
        installs.removeAll { $0.name == name && $0.isFailed }
        await refresh()
    }

    private static func linkRefusal(_ item: HubInstalled) -> LibraryError {
        LibraryError("\(item.label) is a link to a folder of yours, so Qwartz won't remove it.")
    }

    nonisolated static func sameFolder(_ a: URL, _ b: URL) -> Bool {
        a.standardizedFileURL.resolvingSymlinksInPath().path == b.standardizedFileURL.resolvingSymlinksInPath().path
    }

    /// A directory itself, not a link to one.
    nonisolated static func isRealFolder(_ url: URL) -> Bool {
        var info = stat()
        return lstat(url.path, &info) == 0 && (info.st_mode & S_IFMT) == S_IFDIR
    }

    /// The folder's `.qwartz-install.json` (a file, not a link) says `"status": "complete"`.
    nonisolated static func hasCompleteRecord(_ folder: URL) -> Bool {
        let record = folder.appending(path: ".qwartz-install.json")
        var info = stat()
        guard lstat(record.path, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG,
            let data = try? Data(contentsOf: record),
            let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return false }
        return object["status"] as? String == "complete"
    }

    // MARK: Account

    /// Asks the helper which Hugging Face account is in use (this needs the network). When checks overlap
    /// (Settings' first check, then Save Token or Clear Token before it answered), the newest one decides what is
    /// shown and when the check is over; an older answer is dropped. A cancelled check (Settings closed before it
    /// answered) leaves the account as it was.
    func refreshWhoami() async {
        readTokenState()
        whoamiGeneration += 1
        let generation = whoamiGeneration
        checkingAccount = true
        let outcome: Result<HubWhoami, any Error>
        do {
            outcome = .success(try await hub().whoami())
        } catch {
            outcome = .failure(error)
        }
        guard generation == whoamiGeneration else { return }
        checkingAccount = false
        switch outcome {
        case .success(let found):
            whoami = found
            whoamiError = nil
        case .failure(let error):
            guard !Self.wasCancelled(error) else { return }
            whoami = nil
            whoamiError = error.localizedDescription
        }
    }

    /// The calling task was cancelled (a view's `.task` whose view went away): nothing went wrong to show.
    private static func wasCancelled(_ error: any Error) -> Bool {
        error is CancellationError || Task.isCancelled
    }

    /// Saves the Settings token (nil or blank removes it), then checks the account again.
    func saveToken(_ token: String?) async throws {
        try settings.tokenStore.write(token)
        onTokenChange?()
        await refreshWhoami()
    }

    func readTokenState() {
        hasToken = settings.tokenStore.read() != nil
    }
}

/// A Models screen action that Qwartz refused, or that failed; `message` is written for the user.
struct LibraryError: Error, LocalizedError, Equatable {
    let message: String

    init(_ message: String) {
        self.message = message
    }

    var errorDescription: String? { message }
}

/// The app's side of PROTOCOL's "The install lock" (install): it tells a running attempt from a dead one, and stops a
/// running one before its folder is discarded. A pid is signalled only while its lock is held, and never this app or
/// its own process group: a paused folder can wait through reboots, and pids are reused.
enum InstallLock {
    static let fileName = ".qwartz-install.lock"

    /// A lock this process holds until `release()`.
    struct Held: Sendable {
        fileprivate let descriptor: Int32

        func release() {
            if descriptor >= 0 { close(descriptor) }
        }
    }

    /// Takes the install lock of `staging`, first stopping the attempt that holds it, if any (a helper, or an `hf`
    /// that outlived one). The lock file is left empty while held, so a helper starting meanwhile finds no pid to
    /// signal. A folder without a lock file was never locked: nothing runs there. Blocks for up to about 6 s, so call
    /// it off the main actor.
    nonisolated static func stopAttempt(in staging: URL, name: String) throws -> Held {
        let path = staging.appending(path: fileName).path
        let descriptor = open(path, O_RDWR | O_NOFOLLOW | O_CLOEXEC)
        guard descriptor >= 0 else {
            if errno == ENOENT { return Held(descriptor: -1) }
            throw LibraryError("Qwartz couldn't open the install lock of \(name): \(String(cString: strerror(errno))).")
        }
        do {
            try take(descriptor, name: name)
        } catch {
            close(descriptor)
            throw error
        }
        _ = ftruncate(descriptor, 0)
        return Held(descriptor: descriptor)
    }

    private nonisolated static func take(_ descriptor: Int32, name: String) throws {
        let clock = ContinuousClock()
        if try tryLock(descriptor) { return }
        // A scan's probe holds a shared lock for an instant, and a new holder takes the lock an instant before it
        // writes its pid over an old one: try again for a moment before reading a pid.
        var deadline = clock.now + .milliseconds(200)
        while clock.now < deadline {
            usleep(20_000)
            if try tryLock(descriptor) { return }
        }
        // An empty file: the holder has only just taken the lock.
        deadline = clock.now + .seconds(1)
        var pid = readPID(descriptor)
        while pid == nil {
            if try tryLock(descriptor) { return }
            guard clock.now < deadline else { throw stillRunning(name) }
            usleep(50_000)
            pid = readPID(descriptor)
        }
        guard let pid else { throw stillRunning(name) }
        for (signal, wait) in [(SIGTERM, Duration.seconds(3)), (SIGKILL, Duration.seconds(2))] {
            signalAttempt(pid, signal)
            let deadline = clock.now + wait
            while true {
                if try tryLock(descriptor) { return }
                if clock.now >= deadline { break }
                usleep(50_000)
            }
        }
        throw stillRunning(name)
    }

    private nonisolated static func tryLock(_ descriptor: Int32) throws -> Bool {
        if flock(descriptor, LOCK_EX | LOCK_NB) == 0 { return true }
        if errno == EWOULDBLOCK || errno == EINTR { return false }
        throw LibraryError("Qwartz couldn't lock the install: \(String(cString: strerror(errno))).")
    }

    /// The decimal pid the holder wrote, or nil while the file is empty or holds anything else.
    private nonisolated static func readPID(_ descriptor: Int32) -> pid_t? {
        var buffer = [UInt8](repeating: 0, count: 32)
        let count = pread(descriptor, &buffer, buffer.count, 0)
        guard count > 0 else { return nil }
        let text = String(decoding: buffer.prefix(count), as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, text.utf8.allSatisfy({ (0x30...0x39).contains($0) }), let pid = pid_t(text), pid > 1
        else { return nil }
        return pid
    }

    /// A pid that leads its process group, or that no process has any more (its group can live on in an `hf` that
    /// outlived it, and a group's number isn't reused while it exists), is signalled as a group; any other pid
    /// alone. Never this app, and never its own group.
    nonisolated static func signalAttempt(_ pid: pid_t, _ signal: Int32) {
        guard pid > 1, pid != getpid() else { return }
        let group = getpgid(pid)
        let leads = group == pid
        let exists = group >= 0 || errno != ESRCH
        if leads || !exists {
            guard pid != getpgrp() else { return }
            killpg(pid, signal)  // ESRCH: already gone
        } else {
            kill(pid, signal)
        }
    }

    private nonisolated static func stillRunning(_ name: String) -> LibraryError {
        LibraryError("An earlier install of \(name) is still running and couldn't be stopped.")
    }
}
