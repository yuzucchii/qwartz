import AppKit
import SwiftData
import SwiftUI

/// Every image this app made, plus images in the output folder with a `.metadata.json` sidecar.
/// Opening it imports new sidecars and drops rows whose image is gone.
struct HistoryView: View {
    @Environment(AppModel.self) private var app
    @Query(sort: \HistoryItem.created, order: .reverse) private var items: [HistoryItem]
    @State private var search = ""
    @State private var selection: HistoryItem.ID?
    @State private var showInspector = true

    private var shown: [HistoryItem] {
        let text = search.trimmingCharacters(in: .whitespaces)
        return text.isEmpty ? items : items.filter { $0.prompt.localizedCaseInsensitiveContains(text) }
    }

    var body: some View {
        let selected = items.first { $0.id == selection }
        Group {
            if items.isEmpty {
                ContentUnavailableView(
                    "No images yet", systemImage: "clock",
                    description: Text("Finished images appear here, along with images in the output folder that have a .metadata.json file."))
            } else if shown.isEmpty {
                ContentUnavailableView.search(text: search)
            } else {
                ScrollView {
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 150), spacing: 10)], spacing: 10) {
                        ForEach(shown) { item in
                            HistoryCell(item: item, selected: item.id == selection)
                                .onTapGesture { selection = item.id }
                                .contextMenu { HistoryActions(item: item) }
                        }
                    }
                    .padding(12)
                }
            }
        }
        .safeAreaInset(edge: .top, spacing: 0) {
            if let problem = app.history.problem {
                Label(problem, systemImage: "exclamationmark.triangle")
                    .font(.callout)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(8)
                    .background(.yellow.opacity(0.2))
            }
        }
        .searchable(text: $search, prompt: "Search prompts")
        .inspector(isPresented: $showInspector) {
            Group {
                if let selected {
                    HistoryDetail(item: selected)
                } else {
                    ContentUnavailableView("No Selection", systemImage: "photo", description: Text("Choose an image."))
                }
            }
            .inspectorColumnWidth(min: 280, ideal: 320, max: 460)
        }
        .toolbar {
            ToolbarItem {
                Button { Task { await refresh() } } label: { Label("Refresh", systemImage: "arrow.clockwise") }
                    .help("Look for new images in the output folder")
            }
            ToolbarItem {
                Button { showInspector.toggle() } label: { Label("Details", systemImage: "sidebar.right") }
                    .help("Show or hide the image details")
            }
        }
        .task { await refresh() }
        .confirmationDialog(
            "Move this image to the Trash?",
            isPresented: Binding(get: { app.pendingTrash != nil }, set: { if !$0 { app.cancelTrash() } }),
            presenting: app.pendingTrash
        ) { item in
            Button("Move to Trash", role: .destructive) { app.confirmTrash(item) }
            Button("Cancel", role: .cancel) { app.cancelTrash() }
        } message: { _ in
            Text("The image, its .metadata.json and its mask go to the Trash, and it leaves History.")
        }
    }

    private func refresh() async {
        await app.history.importFolder(app.settings.outputFolder)
        await app.history.removeMissing()
    }
}

private struct HistoryCell: View {
    let item: HistoryItem
    let selected: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Thumbnail(url: item.imageURL, side: 150)
                .overlay {
                    RoundedRectangle(cornerRadius: 4).stroke(selected ? Color.accentColor : .clear, lineWidth: 3)
                }
                .overlay(alignment: .topTrailing) {
                    if item.isEdit {
                        Image(systemName: "paintbrush.fill").font(.caption2).padding(4)
                            .background(.thinMaterial, in: .circle).padding(4)
                    }
                }
            Text(item.prompt).font(.caption).lineLimit(2).foregroundStyle(selected ? .primary : .secondary)
                .frame(width: 150, alignment: .leading)
        }
        .contentShape(Rectangle())
        .help(item.prompt)
    }
}

/// The actions shared by the detail pane and the grid's context menu.
private struct HistoryActions: View {
    @Environment(AppModel.self) private var app
    let item: HistoryItem

    var body: some View {
        Button("Reuse Settings", systemImage: "arrow.uturn.backward") { app.reuse(item) }
        Button("Use as Reference", systemImage: "paintbrush") { app.useAsReference(item.imageURL) }
        Button("Use as Init Image", systemImage: "photo.on.rectangle") { app.useAsInitImage(item.imageURL) }
        Divider()
        Button("Copy Image", systemImage: "doc.on.doc") { copy() }
        Button("Reveal in Finder", systemImage: "folder") { NSWorkspace.shared.activateFileViewerSelecting([item.imageURL]) }
        Divider()
        Button("Move to Trash…", systemImage: "trash", role: .destructive) { app.requestTrash(item) }
    }

    private func copy() {
        let board = NSPasteboard.general
        board.clearContents()
        var objects: [any NSPasteboardWriting] = [item.imageURL as NSURL]
        if let image = NSImage(contentsOf: item.imageURL) { objects.insert(image, at: 0) }
        board.writeObjects(objects)
    }
}

private struct HistoryDetail: View {
    let item: HistoryItem
    @State private var image: NSImage?

    var body: some View {
        Form {
            Section {
                Group {
                    if let image {
                        Image(nsImage: image).resizable().scaledToFit().background { Checkerboard() }
                    } else {
                        Color.secondary.opacity(0.15).aspectRatio(1, contentMode: .fit)
                    }
                }
                .frame(maxWidth: .infinity)
                .task(id: item.imagePath) { image = NSImage(contentsOf: item.imageURL) }
                HStack {
                    HistoryActionsMenu(item: item)
                }
            }
            Section("Prompt") {
                Text(item.prompt).textSelection(.enabled)
                if let negative = item.negativePrompt, !negative.isEmpty {
                    LabeledContent("Negative", value: negative)
                }
            }
            Section("Settings") {
                LabeledContent("Kind", value: item.isEdit ? "Edit" : "Generate")
                LabeledContent("Model", value: item.modelLabel)
                if let seed = item.seed { LabeledContent("Seed") { Text(verbatim: "\(seed)").textSelection(.enabled) } }
                if let steps = item.steps { LabeledContent("Steps", value: "\(steps)") }
                if let guidance = item.guidance {
                    LabeledContent("Guidance", value: guidance.formatted(.number.precision(.fractionLength(1))))
                }
                if let width = item.width, let height = item.height { LabeledContent("Size", value: "\(width) × \(height)") }
                if !item.references.isEmpty { LabeledContent("References", value: "\(item.references.count)") }
                if item.maskPath != nil { LabeledContent("Mask", value: "Painted") }
            }
            Section("Run") {
                LabeledContent("Created", value: item.created.formatted(date: .abbreviated, time: .shortened))
                if let seconds = item.seconds {
                    LabeledContent("Time", value: seconds.formatted(.number.precision(.fractionLength(1))) + " s")
                }
                if let peak = item.peakMemoryGB {
                    LabeledContent("Peak memory", value: peak.formatted(.number.precision(.fractionLength(1))) + " GB")
                }
                LabeledContent("File") {
                    Text(item.imageURL.lastPathComponent).lineLimit(1).truncationMode(.middle)
                        .help(item.imagePath)
                }
            }
        }
        .formStyle(.grouped)
    }
}

/// The actions as buttons in the detail pane: Reuse Settings up front, the rest in a menu.
private struct HistoryActionsMenu: View {
    @Environment(AppModel.self) private var app
    let item: HistoryItem

    var body: some View {
        Button("Reuse Settings") { app.reuse(item) }
            .buttonStyle(.borderedProminent)
        Menu("More") { HistoryActions(item: item) }
            .fixedSize()
    }
}
