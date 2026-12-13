import SwiftUI

/// The model choice shared by Generate and Edit: built-in models, then custom ones from the models folder,
/// then any custom folders that can't run, each with its reason.
struct ModelPicker: View {
    @Environment(AppModel.self) private var app
    @Binding var selection: String
    var title = "Model"
    /// Which models fit this screen (Edit shows only models that can edit).
    var include: (ModelInfo) -> Bool = { _ in true }
    /// The unusable folders and the Refresh / Open Models Folder links (off in Settings).
    var showsFolderExtras = true

    var body: some View {
        let builtIn = app.models.filter { !$0.isCustom && include($0) }
        let custom = app.models.filter { $0.isCustom && include($0) }
        Picker(title, selection: $selection) {
            ForEach(builtIn) { model in
                Text(label(model)).tag(model.key)
            }
            if !custom.isEmpty {
                Section("Custom") {
                    ForEach(custom) { model in
                        Text(label(model)).tag(model.key)
                    }
                }
            }
            if app.models.isEmpty {
                Text("Waiting for the worker…").tag(selection)
            } else if !app.models.contains(where: { $0.key == selection }) {
                // A custom model that was removed from the folder: keep the selection visible, not blank.
                Text("\(selection) (not found)").tag(selection)
            }
        }
        if showsFolderExtras { folderExtras }
    }

    @ViewBuilder private var folderExtras: some View {
        ForEach(app.unusableModels) { entry in
            LabeledContent {
                Text(entry.problem).font(.caption).foregroundStyle(.secondary).multilineTextAlignment(.trailing)
            } label: {
                Label(entry.name, systemImage: "exclamationmark.triangle").foregroundStyle(.secondary)
            }
            .help(entry.path)
        }
        HStack {
            Button("Refresh Models") {
                Task {
                    do { try await app.refreshModels() } catch { app.queue.report(error) }
                }
            }
            .disabled(!app.workerState.isRunning)
            .help("Scan the custom models folder again")
            Button("Open Models Folder") { app.openModelsFolder() }
                .help(app.settings.customModelsFolder.path(percentEncoded: false))
        }
        .buttonStyle(.link)
        .font(.caption)
    }

    private func label(_ model: ModelInfo) -> String {
        guard let checkpoint = model.defaultCheckpoint, !checkpoint.cached else { return model.label }
        return "\(model.label) (\(checkpoint.bytes.formatted(.byteCount(style: .file))) download)"
    }
}
