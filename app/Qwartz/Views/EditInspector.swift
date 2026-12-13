import SwiftUI

/// Edit settings. Fields appear only when the chosen model supports them.
struct EditInspector: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        @Bindable var form = app.edit
        @Bindable var settings = app.settings
        let model = app.model(form.modelKey)
        Form {
            Section("Model") {
                ModelPicker(selection: $form.modelKey, include: { $0.supportsEdit })
                Toggle("Low-RAM mode", isOn: $settings.lowRam)
                    .help("Smaller MLX cache and tiled VAE decoding. Recommended on 16 GB Macs. Applies at the next load.")
            }

            if let model, model.supportsEdit {
                Section("Change") {
                    LabeledContent("Amount of change", value: "\(Int((form.strength * 100).rounded())) %")
                    Slider(value: $form.strength, in: 0.05...1, step: 0.05)
                    Text("100 % redraws the image from scratch; lower keeps more of it.")
                        .font(.caption).foregroundStyle(.secondary)
                }

                if model.supportsMask {
                    Section("Mask") {
                        Picker("Tool", selection: $form.tool) {
                            Label("Brush", systemImage: "paintbrush.pointed").tag(MaskTool.brush)
                            Label("Eraser", systemImage: "eraser").tag(MaskTool.eraser)
                        }
                        .pickerStyle(.segmented)
                        LabeledContent("Brush size", value: "\(Int((form.brushSize * 100).rounded())) %")
                        Slider(value: $form.brushSize, in: 0.01...0.3)
                        HStack {
                            Button("Undo Stroke") { form.undoStroke() }.disabled(form.strokes.isEmpty)
                            Button("Clear Mask") { form.clearMask() }.disabled(form.strokes.isEmpty)
                        }
                        TextField("Auto-mask", text: $form.autoMask, prompt: Text("the red shirt"))
                            .disabled(form.hasMask)
                        Text(maskNote).font(.caption).foregroundStyle(.secondary)
                    }
                }

                Section("Size") {
                    Picker("Resolution", selection: $form.outputResolution) {
                        ForEach(EditModel.resolutions, id: \.self) { Text(verbatim: "\($0) px").tag($0) }
                    }
                    Text(sizeNote(model)).font(.caption).foregroundStyle(.secondary)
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
                        let guidance = Binding(get: { form.guidanceValue(for: model) ?? range[0] }, set: { form.guidance = $0 })
                        LabeledContent("Guidance", value: guidance.wrappedValue.formatted(.number.precision(.fractionLength(1))))
                        Slider(value: guidance, in: range[0]...range[1], step: 0.5)
                        TextField("Negative prompt", text: $form.negativePrompt, axis: .vertical)
                            .lineLimit(1...4)
                    }
                }

                Section("Options") {
                    Toggle("Step cache", isOn: $form.useStepCache)
                        .help("Reuses work between similar steps. Has no effect under 10 steps (Turbo).")
                    Toggle("Enhance prompt", isOn: $form.enhancePrompt)
                        .help("The text encoder rewrites the instruction first. Uses about 0.3 GB more memory.")
                    Toggle("Live preview", isOn: $form.showPreviews)
                        .help("Decode a preview every \(GenerateModel.previewInterval) steps. Each one costs a VAE decode.")
                }

                Section("Output") {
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

    private var maskNote: String {
        if app.edit.hasMask { return "The painted mask is used: white areas change, the rest is kept." }
        return "Paint on the image, or describe a region for auto-mask. With neither, the whole image can change."
    }

    private func sizeNote(_ model: ModelInfo) -> String {
        let form = app.edit
        if form.hasMask, let first = form.references.first, let pixels = EditModel.imageSize(at: first) {
            let size = form.maskedSize(for: model, reference: pixels)
            return "Output \(size.width) × \(size.height), the shape of the image being edited."
        }
        return "About \(form.outputResolution) × \(form.outputResolution) pixels in area, shaped like the last reference."
    }

    private func stepsBinding(_ model: ModelInfo) -> Binding<Int> {
        Binding(get: { app.edit.steps(for: model) }, set: { app.edit.stepsOverride = $0 })
    }
}
