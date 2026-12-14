import AppKit
import SwiftUI

/// Models: search Hugging Face, install into the models folder with `hf download`, and see what is installed
/// (spec G). Thin and standard: the state and every action live in `ModelLibrary`.
struct ModelsView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        @Bindable var library = app.library
        VStack(spacing: 0) {
            HStack(spacing: 10) {
                TextField("Search Hugging Face, or paste a repo, URL or hf download line", text: $library.query)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit { Task { await library.submit(library.query) } }
                Picker("Kind", selection: $library.kind) {
                    ForEach(ModelLibrary.Kind.allCases) { Text($0.title).tag($0) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .fixedSize()
                Picker("Sort", selection: $library.sort) {
                    ForEach(ModelLibrary.Sort.allCases) { Text($0.title).tag($0) }
                }
                .fixedSize()
                Toggle("Only what Qwartz can run", isOn: $library.onlyRunnable)
                if library.searching {
                    ProgressView().controlSize(.small)
                }
            }
            .padding(10)
            if let message = library.message {
                HStack {
                    Image(systemName: "exclamationmark.circle.fill").foregroundStyle(.orange)
                    Text(message).textSelection(.enabled)
                    Spacer()
                    Button("Dismiss") { library.message = nil }
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(Color.orange.opacity(0.12))
            }
            Divider()
            HSplitView {
                ModelsList()
                    .frame(minWidth: 460, maxWidth: .infinity, maxHeight: .infinity)
                ModelDetail()
                    .frame(minWidth: 320, idealWidth: 400, maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .onChange(of: library.kind) { searchAgain() }
        .onChange(of: library.sort) { searchAgain() }
        .task { await library.refresh() }
    }

    /// A new kind or sort applies to the search on screen, if there is one.
    private func searchAgain() {
        let library = app.library
        guard !library.allResults.isEmpty || library.searchError != nil else { return }
        Task { await library.search() }
    }
}

/// Installing, Installed (with Paused) and Results.
private struct ModelsList: View {
    @Environment(AppModel.self) private var app
    @State private var removing: HubInstalled?
    @State private var discarding: HubPaused?

    var body: some View {
        let library = app.library
        List {
            if !library.installs.isEmpty {
                Section("Installing") {
                    ForEach(library.installs) { install in
                        InstallRow(install: install)
                    }
                }
            }
            Section("Installed") {
                if let problem = library.scanError {
                    Text(problem).foregroundStyle(.red).textSelection(.enabled)
                }
                if let scan = library.scan {
                    ForEach(scan.installed) { item in
                        installedRow(item, scan: scan)
                    }
                    ForEach(scan.builtinImage) { image in
                        builtinImageRow(image)
                    }
                    ForEach(scan.chatModels.filter { !$0.custom && !$0.installed }) { model in
                        builtinChatRow(model)
                    }
                } else if library.scanError == nil {
                    Text("Reading the models folder…").foregroundStyle(.secondary)
                }
            }
            if !library.pausedInstalls.isEmpty {
                Section("Paused") {
                    ForEach(library.pausedInstalls) { paused in
                        pausedRow(paused)
                    }
                }
            }
            Section("Results") {
                if let error = library.searchError {
                    Text(error).foregroundStyle(.red).textSelection(.enabled)
                }
                if library.results.isEmpty {
                    Text(library.allResults.isEmpty ? "Search to see models here." : "Nothing here that Qwartz can run.")
                        .foregroundStyle(.secondary)
                }
                ForEach(library.results) { result in
                    resultRow(result)
                }
            }
        }
        .confirmationDialog(
            removing.map { "Move \($0.label) (\(MemoryText.disk($0.sizeBytes))) to the Trash?" } ?? "",
            isPresented: Binding(get: { removing != nil }, set: { if !$0 { removing = nil } }),
            presenting: removing
        ) { item in
            Button("Move to Trash", role: .destructive) {
                do {
                    try library.remove(item)
                } catch {
                    library.message = error.localizedDescription
                }
            }
        } message: { item in
            Text(item.path)
        }
        .confirmationDialog(
            discarding.map { "Discard the paused install of \($0.name)?" } ?? "",
            isPresented: Binding(get: { discarding != nil }, set: { if !$0 { discarding = nil } }),
            presenting: discarding
        ) { paused in
            Button("Move to Trash", role: .destructive) {
                Task {
                    do {
                        try await library.discard(paused)
                    } catch {
                        library.message = error.localizedDescription
                    }
                }
            }
        } message: { paused in
            Text("\(MemoryText.disk(paused.doneBytes, of: paused.totalBytes)) downloaded so far goes to the Trash.")
        }
    }

    private func installedRow(_ item: HubInstalled, scan: HubScan) -> some View {
        HStack(alignment: .firstTextBaseline) {
            Image(systemName: item.usable ? "circle.fill" : "xmark.circle")
                .foregroundStyle(item.usable ? .green : .red)
                .font(.caption)
            VStack(alignment: .leading, spacing: 2) {
                Text(item.label)
                Text(installedDetails(item, scan: scan)).font(.caption).foregroundStyle(.secondary)
                if let problem = item.problem {
                    Text(problem).font(.caption).foregroundStyle(.red)
                }
            }
            Spacer()
            Button("Reveal") {
                NSWorkspace.shared.activateFileViewerSelecting([URL(filePath: item.path)])
            }
            if item.installedByQwartz && !item.symlink {
                Button("Remove") { removing = item }
            }
        }
    }

    private func installedDetails(_ item: HubInstalled, scan: HubScan) -> String {
        var parts = [item.kind, MemoryText.disk(item.sizeBytes)]
        if let role = scan.chatModels.first(where: { $0.key == item.builtin })?.role {
            parts.append("default (\(role))")
        }
        if item.installedByQwartz {
            parts.append("installed by Qwartz")
        } else {
            parts.append(item.symlink ? "your folder (link)" : "your folder")
        }
        return parts.joined(separator: " · ")
    }

    private func builtinImageRow(_ image: HubBuiltinImage) -> some View {
        let queue = app.queue
        return HStack(alignment: .firstTextBaseline) {
            Image(systemName: image.cached ? "circle.fill" : "circle")
                .foregroundStyle(image.cached ? .green : .secondary)
                .font(.caption)
            VStack(alignment: .leading, spacing: 2) {
                Text(image.label)
                Text(builtinImageDetails(image)).font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            if !image.cached {
                Button("Download") { app.library.downloadBuiltinImage(image.key) }
                    .disabled(queue.isDownloading(image.key))
            }
        }
    }

    private func builtinImageDetails(_ image: HubBuiltinImage) -> String {
        if let running = app.queue.running, case .download(let model) = running.job.work, model.key == image.key,
            case .downloading(let bytes, let total) = running.phase
        {
            return "image · downloading \(MemoryText.disk(bytes, of: total)) to the Hugging Face cache"
        }
        if app.queue.isDownloading(image.key) { return "image · waiting in the image queue" }
        return "image · \(MemoryText.disk(image.bytes)) · " + (image.cached ? "Hugging Face cache" : "not downloaded")
    }

    private func builtinChatRow(_ model: ChatModelInfo) -> some View {
        HStack(alignment: .firstTextBaseline) {
            Image(systemName: "circle").foregroundStyle(.secondary).font(.caption)
            VStack(alignment: .leading, spacing: 2) {
                Text(model.label)
                Text("chat · \(MemoryText.disk(model.bytes)) · default (\(model.role ?? "built-in")) · not installed")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            Button("Install") { Task { await app.library.installBuiltinChat(model.key) } }
                .disabled(model.repo.map { app.library.isInstalling($0) } ?? false)
        }
    }

    private func pausedRow(_ paused: HubPaused) -> some View {
        HStack(alignment: .firstTextBaseline) {
            VStack(alignment: .leading, spacing: 2) {
                Text(paused.name)
                Text(pausedDetails(paused)).font(.caption).foregroundStyle(.secondary)
                Text(ModelText.pauseNote).font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            if paused.repo != nil && paused.sha != nil {
                Button("Resume") { Task { await app.library.resume(paused) } }
            }
            Button("Discard") { discarding = paused }
        }
    }

    private func pausedDetails(_ paused: HubPaused) -> String {
        var parts = [MemoryText.disk(paused.doneBytes, of: paused.totalBytes)]
        if paused.repo == nil { parts.append("no readable record: it can only be discarded") }
        if paused.pidAlive { parts.append("still running in another process") }
        return parts.joined(separator: " · ")
    }

    private func resultRow(_ result: HubResult) -> some View {
        let runnable = result.classification.isRunnable
        return Button {
            Task { await app.library.select(repo: result.repo) }
        } label: {
            HStack(alignment: .firstTextBaseline) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(result.repo)
                    Text(runnable ? ModelText.summary(result) : "✕ \(result.classification.reason ?? "Qwartz can't run this.")")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                if let downloads = result.downloads {
                    Text("↓\(downloads.formatted(.number.notation(.compactName)))")
                        .font(.caption).foregroundStyle(.secondary).monospacedDigit()
                }
            }
            .contentShape(.rect)
            .opacity(runnable ? 1 : 0.5)
        }
        .buttonStyle(.plain)
    }
}

/// One install in the queue: its progress and Cancel, or why it failed.
private struct InstallRow: View {
    @Environment(AppModel.self) private var app
    let install: ModelLibrary.Install

    var body: some View {
        HStack(alignment: .firstTextBaseline) {
            VStack(alignment: .leading, spacing: 4) {
                Text(install.name)
                switch install.state {
                case .queued:
                    Text("Waiting · \(MemoryText.disk(install.expectedBytes))").font(.caption).foregroundStyle(.secondary)
                case .running(let done, let total, let rate):
                    ProgressView(value: total > 0 ? Double(min(done, total)) / Double(total) : 0)
                    Text(progressText(done: done, total: total, rate: rate))
                        .font(.caption).foregroundStyle(.secondary).monospacedDigit()
                case .failed(let why):
                    Text(why).font(.caption).foregroundStyle(.red).textSelection(.enabled)
                }
            }
            Spacer()
            Button(install.isFailed ? "Dismiss" : "Cancel") { app.library.cancel(install.id) }
                .help(install.isRunning ? ModelText.pauseNote : "")
        }
    }

    private func progressText(done: Int64, total: Int64, rate: Double) -> String {
        var parts = [MemoryText.disk(done, of: total)]
        if rate > 0 {
            parts.append("\(MemoryText.disk(Int64(rate)))/s")
            let left = Double(total - done) / rate
            parts.append(Duration.seconds(left.rounded()).formatted(.units(allowed: [.hours, .minutes, .seconds], width: .narrow)))
        }
        return parts.joined(separator: " · ")
    }
}

/// The selected repo: files, size, license, gating, the exact command, and Install.
private struct ModelDetail: View {
    @Environment(AppModel.self) private var app
    @State private var confirmingTooBig = false

    var body: some View {
        let library = app.library
        Group {
            if library.inspecting, let repo = library.selectedRepo {
                ProgressView("Looking up \(repo)…")
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if let error = library.selectionError {
                VStack(alignment: .leading, spacing: 8) {
                    if let repo = library.selectedRepo { Text(repo).font(.headline) }
                    Text(error).foregroundStyle(.red).textSelection(.enabled)
                    if let repo = library.selectedRepo, let url = ModelText.hubURL(repo) {
                        Link("Open on Hugging Face", destination: url)
                    }
                }
                .padding()
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            } else if let inspection = library.selected {
                ScrollView {
                    details(inspection)
                        .padding()
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            } else {
                ContentUnavailableView(
                    "No model selected", systemImage: AppSection.models.icon,
                    description: Text("Pick a search result, or paste a repo id, a Hugging Face link or an hf download line."))
            }
        }
    }

    private func details(_ inspection: HubInspection) -> some View {
        let library = app.library
        let classification = inspection.classification
        return VStack(alignment: .leading, spacing: 12) {
            Text(inspection.repo).font(.title3).textSelection(.enabled)
            Text(ModelText.summary(inspection)).foregroundStyle(.secondary)
            ForEach(classification.notes, id: \.self) { note in
                Label(note, systemImage: "info.circle").font(.caption)
            }
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 4) {
                GridRow {
                    Text("Commit").foregroundStyle(.secondary)
                    Text(inspection.sha.prefix(12)).monospaced().textSelection(.enabled)
                }
                GridRow {
                    Text("Total size").foregroundStyle(.secondary)
                    Text("\(MemoryText.disk(inspection.totalBytes)) in \(inspection.files.count) files")
                }
                GridRow {
                    Text("License").foregroundStyle(.secondary)
                    Text(inspection.license ?? "Not given")
                }
                GridRow {
                    Text("Gated").foregroundStyle(.secondary)
                    Text(inspection.gated == nil ? "No" : "Yes: it needs approval on Hugging Face")
                }
                GridRow {
                    Text("Folder").foregroundStyle(.secondary)
                    Text(inspection.folderName).textSelection(.enabled)
                }
            }
            if let url = ModelText.hubURL(inspection.repo) {
                Link("Open on Hugging Face", destination: url)
            }
            if !library.ignoredWords.isEmpty {
                Text("Ignored from the pasted line: \(library.ignoredWords.joined(separator: ", ")). Qwartz installs into the models folder.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            VStack(alignment: .leading, spacing: 6) {
                Text("Command").font(.headline)
                Text(inspection.command)
                    .font(.callout.monospaced())
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(8)
                    .background(.quaternary, in: .rect(cornerRadius: 6))
                Button("Copy") {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(inspection.command, forType: .string)
                }
            }
            action(inspection)
            VStack(alignment: .leading, spacing: 2) {
                Text("Files").font(.headline)
                ForEach(inspection.files, id: \.path) { file in
                    HStack {
                        Text(file.path).lineLimit(1).truncationMode(.middle)
                        Spacer()
                        Text(MemoryText.disk(file.size)).foregroundStyle(.secondary).monospacedDigit()
                    }
                    .font(.caption)
                }
            }
        }
        .confirmationDialog(
            "\(inspection.repo) is too big for this Mac. Install it anyway?", isPresented: $confirmingTooBig
        ) {
            Button("Install Anyway") { library.install(inspection) }
        } message: {
            Text("Its weights need more memory than this Mac's GPU can use, so Qwartz will refuse to load it here.")
        }
    }

    @ViewBuilder
    private func action(_ inspection: HubInspection) -> some View {
        let library = app.library
        let classification = inspection.classification
        if !classification.isRunnable || classification.kind == "check" {
            Label(classification.reason ?? "Qwartz can't tell how to run this repo.", systemImage: "xmark.circle")
                .foregroundStyle(.red)
        } else if classification.kind == "image", let builtin = classification.builtin {
            VStack(alignment: .leading, spacing: 4) {
                Button("Download to the Hugging Face Cache") { library.downloadBuiltinImage(builtin) }
                    .disabled(app.queue.isDownloading(builtin))
                Text("A built-in model: the image worker downloads it into the Hugging Face cache, in its turn in the image queue.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        } else {
            switch library.installState(of: inspection) {
            case .installed(let folder):
                Label("Installed in \(folder)", systemImage: "checkmark.circle")
            case .installing:
                Label("Installing…", systemImage: "arrow.down.circle")
            case .available:
                Button("Install") {
                    if inspection.fit == "too_big" {
                        confirmingTooBig = true
                    } else {
                        library.install(inspection)
                    }
                }
                .buttonStyle(.borderedProminent)
            }
        }
    }
}

/// Short descriptions of repos for rows and the detail pane.
enum ModelText {
    /// What a pause keeps: huggingface_hub never resumes a partial file (RECON §17).
    static let pauseNote = "Pausing keeps the files already downloaded; a file still downloading starts over."

    static func hubURL(_ repo: String) -> URL? {
        URL(string: "https://huggingface.co/\(repo)")
    }

    /// "chat · 4-bit · 5.6 GB · fits".
    static func summary(_ result: HubResult) -> String {
        summary(result.classification, bytes: result.bytes, fit: result.fit)
    }

    static func summary(_ inspection: HubInspection) -> String {
        summary(inspection.classification, bytes: inspection.totalBytes, fit: inspection.fit)
    }

    private static func summary(_ classification: HubClassification, bytes: Int64?, fit: String?) -> String {
        var parts: [String] = [classification.kind == "check" ? "check (select it to find out)" : classification.kind]
        if let base = classification.base { parts.append(base) }
        if let bits = classification.bits { parts.append("\(bits)-bit") }
        if let bytes { parts.append(MemoryText.disk(bytes)) }
        if let fit { parts.append(fitText(fit)) }
        if classification.builtin != nil { parts.append("built-in") }
        return parts.joined(separator: " · ")
    }

    static func fitText(_ fit: String) -> String {
        switch fit {
        case "fits": "fits"
        case "tight": "tight fit"
        case "too_big": "too big for this Mac"
        default: fit
        }
    }
}
