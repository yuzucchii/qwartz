import SwiftUI

/// Worker and output settings. Milestone 5 adds generation defaults and idle unload.
struct SettingsView: View {
    @Environment(AppModel.self) private var app
    @State private var choosingWorker = false
    @State private var choosingOutput = false

    var body: some View {
        @Bindable var settings = app.settings
        Form {
            Section("Worker") {
                LabeledContent("Folder") {
                    VStack(alignment: .trailing, spacing: 4) {
                        Text(settings.workerDirectory?.path(percentEncoded: false) ?? "Not set")
                            .lineLimit(1).truncationMode(.head)
                        HStack {
                            Button("Choose…") { choosingWorker = true }
                            if !settings.workerDirectoryOverride.isEmpty {
                                Button("Use Default") { settings.workerDirectoryOverride = "" }
                            }
                        }
                    }
                }
                if let problem = settings.workerConfiguration()?.problem {
                    Text(problem).font(.caption).foregroundStyle(.red)
                }
                Picker("Engine", selection: $settings.engine) {
                    Text("mflux").tag(WorkerConfiguration.Engine.mflux)
                    Text("Fake (placeholder images, no model)").tag(WorkerConfiguration.Engine.fake)
                }
                if settings.environment["QWARTZ_ENGINE"] != nil {
                    Text("QWARTZ_ENGINE is set, so the worker uses \(settings.effectiveEngine.rawValue).")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Button("Restart Worker to Apply") { Task { await app.restartWorker() } }
            }
            Section("Custom Models") {
                LabeledContent("Folder") {
                    VStack(alignment: .trailing, spacing: 4) {
                        Text(settings.customModelsFolder.path(percentEncoded: false)).lineLimit(1).truncationMode(.head)
                            .help(settings.customModelsFolder.path(percentEncoded: false))
                        Button("Open in Finder") { app.openModelsFolder() }
                    }
                }
                Text("Put a saved mflux model folder here, or a symlink to one. Qwartz finds the model it's based on from its name, its mflux_model.json, or a qwartz.toml with base = \"qwen-image-2.1\". It never changes anything in this folder.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Output") {
                LabeledContent("Folder") {
                    VStack(alignment: .trailing, spacing: 4) {
                        Text(settings.outputFolder.path(percentEncoded: false)).lineLimit(1).truncationMode(.head)
                        HStack {
                            Button("Choose…") { choosingOutput = true }
                            Button("Use Default") { settings.outputFolderPath = AppSettings.defaultOutputFolder.path }
                        }
                    }
                }
            }
        }
        .formStyle(.grouped)
        .frame(width: 520)
        .fileImporter(isPresented: $choosingWorker, allowedContentTypes: [.folder]) { result in
            if case .success(let url) = result { settings.workerDirectoryOverride = url.path }
        }
        .fileDialogMessage(Text("Choose the worker folder (the one with pyproject.toml and .venv)."))
        .background {
            Color.clear.fileImporter(isPresented: $choosingOutput, allowedContentTypes: [.folder]) { result in
                if case .success(let url) = result { settings.outputFolderPath = url.path }
            }
        }
    }
}
