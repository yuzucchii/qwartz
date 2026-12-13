import SwiftUI
import UniformTypeIdentifiers

/// Generation settings. Fields appear only when the chosen model supports them.
struct GenerateInspector: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        @Bindable var form = app.generate
        @Bindable var settings = app.settings
        let model = app.model(form.modelKey)
        Form {
            Section("Model") {
                Picker("Model", selection: $form.modelKey) {
                    ForEach(app.models) { model in
                        Text(modelLabel(model)).tag(model.key)
                    }
                    if app.models.isEmpty {
                        Text("Waiting for the worker…").tag(form.modelKey)
                    }
                }
                Toggle("Low-RAM mode", isOn: $settings.lowRam)
                    .help("Smaller MLX cache and tiled VAE decoding. Recommended on 16 GB Macs. Applies at the next load.")
                if let model, let note = memoryNote(model) {
                    Text(note).font(.caption).foregroundStyle(.secondary)
                }
            }

            if let model {
                Section("Size") {
                    Toggle("Custom size", isOn: $form.useCustomSize)
                    if form.useCustomSize {
                        TextField("Width", value: $form.customWidth, format: .number.grouping(.never))
                        TextField("Height", value: $form.customHeight, format: .number.grouping(.never))
                        Text(verbatim: "Multiples of \(model.sizeMultiple), from \(model.minSize) to \(model.maxSize).")
                            .font(.caption).foregroundStyle(.secondary)
                    } else {
                        Picker("Aspect", selection: $form.aspect) {
                            ForEach(AspectRatio.allCases) { Text($0.rawValue).tag($0) }
                        }
                        Picker("Resolution", selection: resolutionBinding(model)) {
                            ForEach(GenerateModel.resolutions, id: \.self) { Text(verbatim: "\($0) px").tag($0) }
                        }
                        let size = form.size(for: model)
                        LabeledContent("Output", value: "\(size.width) × \(size.height)")
                    }
                }

                Section("Sampling") {
                    Stepper(value: stepsBinding(model), in: model.minSteps...200) {
                        LabeledContent("Steps", value: "\(form.steps(for: model))")
                    }
                    if form.stepsOverride != nil {
                        Button("Use the default (\(model.defaultSteps))") { form.stepsOverride = nil }
                            .buttonStyle(.link)
                    }
                    Picker("Seed", selection: $form.seedMode) {
                        Text("Random").tag(GenerateModel.SeedMode.random)
                        Text("Fixed").tag(GenerateModel.SeedMode.fixed)
                    }
                    .pickerStyle(.segmented)
                    if form.seedMode == .fixed {
                        TextField("Seed", value: $form.fixedSeed, format: .number.grouping(.never))
                    }
                    Stepper(value: $form.batchCount, in: 1...GenerateModel.maxBatch) {
                        LabeledContent("Images", value: "\(form.batchCount)")
                    }
                    if model.guidance, let range = model.guidanceRange, range.count == 2 {
                        let guidance = Binding(
                            get: { form.guidanceValue(for: model) ?? range[0] }, set: { form.guidance = $0 })
                        LabeledContent("Guidance", value: guidance.wrappedValue.formatted(.number.precision(.fractionLength(1))))
                        Slider(value: guidance, in: range[0]...range[1], step: 0.5)
                        TextField("Negative prompt", text: $form.negativePrompt, axis: .vertical)
                            .lineLimit(1...4)
                    }
                }

                if model.supportsImageToImage {
                    Section("Start from an image") {
                        InitImagePicker(url: $form.initImage)
                        if form.initImage != nil {
                            LabeledContent("Image strength", value: form.imageStrength.formatted(.number.precision(.fractionLength(2))))
                            Slider(value: $form.imageStrength, in: 0...0.95, step: 0.05)
                            Text("Higher keeps more of the image.").font(.caption).foregroundStyle(.secondary)
                        }
                    }
                }

                Section("Output") {
                    Toggle("Live preview", isOn: $form.showPreviews)
                        .help("Decode a preview every \(GenerateModel.previewInterval) steps. Each one costs a VAE decode.")
                    LabeledContent("Folder") {
                        Text(app.settings.outputFolder.path(percentEncoded: false))
                            .lineLimit(1).truncationMode(.head)
                            .help(app.settings.outputFolder.path(percentEncoded: false))
                    }
                    if model.rgba {
                        Text("\(model.label) writes PNGs with transparency.").font(.caption).foregroundStyle(.secondary)
                    }
                }
            }
        }
        .formStyle(.grouped)
    }

    private func modelLabel(_ model: ModelInfo) -> String {
        guard let checkpoint = model.defaultCheckpoint, !checkpoint.cached else { return model.label }
        return "\(model.label) (\(checkpoint.bytes.formatted(.byteCount(style: .file))) download)"
    }

    /// What we measured on a 16 GB M5 (RECON §8).
    private func memoryNote(_ model: ModelInfo) -> String? {
        guard AppSettings.physicalMemoryGB <= 16.5 else { return nil }
        switch model.family {
        case "qwen21": return "Uses about 15 GB at its peak on this Mac. Close large apps first."
        case "z_image": return "Uses about 7 GB at its peak."
        default: return nil
        }
    }

    private func stepsBinding(_ model: ModelInfo) -> Binding<Int> {
        Binding(get: { app.generate.steps(for: model) }, set: { app.generate.stepsOverride = $0 })
    }

    private func resolutionBinding(_ model: ModelInfo) -> Binding<Int> {
        Binding(
            get: { app.generate.resolution ?? app.generate.defaultResolution(for: model) },
            set: { app.generate.resolution = $0 })
    }
}

/// Choose, drop or clear the image that image-to-image starts from.
struct InitImagePicker: View {
    @Binding var url: URL?
    @State private var choosing = false
    @State private var targeted = false

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ZStack {
                RoundedRectangle(cornerRadius: 6)
                    .strokeBorder(style: StrokeStyle(lineWidth: 1, dash: [4]))
                    .foregroundStyle(targeted ? Color.accentColor : .secondary)
                if let url, let image = NSImage(contentsOf: url) {
                    Image(nsImage: image).resizable().scaledToFit().padding(4)
                } else {
                    Text("Drop an image here").font(.caption).foregroundStyle(.secondary)
                }
            }
            .frame(height: 110)
            .dropDestination(for: URL.self) { urls, _ in
                guard let first = urls.first(where: { UTType(filenameExtension: $0.pathExtension)?.conforms(to: .image) == true })
                else { return false }
                url = first
                return true
            } isTargeted: { targeted = $0 }
            HStack {
                Button("Choose…") { choosing = true }
                if url != nil { Button("Clear") { url = nil } }
            }
        }
        .fileImporter(isPresented: $choosing, allowedContentTypes: [.image]) { result in
            if case .success(let chosen) = result { url = chosen }
        }
    }
}
