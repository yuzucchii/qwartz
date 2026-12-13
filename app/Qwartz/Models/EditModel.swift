import CoreGraphics
import Foundation
import ImageIO
import Observation
import UniformTypeIdentifiers

/// One brush or eraser stroke on the mask. Points are in 0…1 image coordinates with the origin at the
/// top left; `width` is a fraction of the image width, so a stroke means the same at any display size.
struct MaskStroke: Equatable, Sendable {
    var points: [CGPoint]
    var width: Double
    var erases: Bool
}

enum MaskTool: String, CaseIterable, Identifiable {
    case brush, eraser
    var id: String { rawValue }
}

/// The Edit screen's form (PROTOCOL.md, edit). The first reference is the image being edited; the mask is
/// painted on it and exported as a PNG (white = repaint, black = keep) when jobs are made.
@MainActor
@Observable
final class EditModel {
    static let maxReferences = 10
    static let resolutions = [512, 768, 1024, 1280, 1536]

    var modelKey = "qwen-image-2.1-turbo" {
        didSet { if modelKey != oldValue { stepsOverride = nil } }
    }
    /// The first one is the image being edited. Changing which image is first clears the mask.
    private(set) var references: [URL] = [] {
        didSet { if references.first != oldValue.first { strokes.removeAll() } }
    }
    var prompt = ""
    var negativePrompt = ""
    var strokes: [MaskStroke] = []
    var tool: MaskTool = .brush
    /// Brush diameter as a fraction of the image width.
    var brushSize = 0.06
    /// A text description of the region to repaint. Ignored while a mask is painted.
    var autoMask = ""
    /// Amount of change: 1 starts from noise, lower keeps more of the first reference (PROTOCOL.md).
    var strength = 1.0
    var stepsOverride: Int?
    var seedMode: GenerateModel.SeedMode = .random
    var fixedSeed = 42
    var batchCount = 1
    var guidance: Double?
    var outputResolution = 1024
    var useStepCache = false
    var enhancePrompt = false
    var showPreviews = false

    var hasMask: Bool { strokes.contains { !$0.erases } }

    /// Reads an image's pixel size. The form is checked on every redraw (each brush movement), so sizes are
    /// kept while the file's modification date stays the same (a cheap stat instead of reading the image).
    @ObservationIgnored private let readSize: (URL) -> CGSize?
    @ObservationIgnored private var sizes: [URL: (modified: Date, size: CGSize?)] = [:]

    init(readSize: @escaping (URL) -> CGSize? = { WorkerImage.pixelSize(at: $0) }) {
        self.readSize = readSize
    }

    /// The pixel size as mflux sees it (EXIF orientation applied), or nil if the file can't be read.
    func size(of url: URL) -> CGSize? {
        // A fresh stat each time (URL resource values are cached per URL and would miss a change).
        let file = url.resolvingSymlinksInPath().path  // a link's own date and existence say nothing of its image
        guard let modified = (try? FileManager.default.attributesOfItem(atPath: file))?[.modificationDate] as? Date
        else { return nil }
        if let known = sizes[url], known.modified == modified { return known.size }
        let size = readSize(url)
        sizes[url] = (modified, size)
        return size
    }

    // MARK: References

    /// Adds local image files (anything else is skipped), without duplicates, up to `maxReferences`.
    func add(_ urls: [URL]) {
        for url in urls where references.count < Self.maxReferences {
            guard url.isFileURL, UTType(filenameExtension: url.pathExtension)?.conforms(to: .image) == true,
                !references.contains(url)
            else {
                continue
            }
            references.append(url)
        }
    }

    func remove(at index: Int) {
        guard references.indices.contains(index) else { return }
        references.remove(at: index)
    }

    func move(from source: Int, to destination: Int) {
        guard source != destination, references.indices.contains(source), references.indices.contains(destination) else { return }
        references.insert(references.remove(at: source), at: destination)
    }

    /// Makes this reference the image being edited.
    func makeFirst(_ index: Int) {
        move(from: index, to: 0)
    }

    /// Puts `url` first (the image being edited), keeping the other references.
    func useAsFirst(_ url: URL) {
        var rest = references.filter { $0 != url }
        if rest.count >= Self.maxReferences { rest.removeLast() }
        references = [url] + rest
        strokes.removeAll()
    }

    // MARK: Mask

    func beginStroke(at point: CGPoint) {
        strokes.append(MaskStroke(points: [Self.clamped(point)], width: brushSize, erases: tool == .eraser))
    }

    func extendStroke(to point: CGPoint) {
        guard !strokes.isEmpty else { return beginStroke(at: point) }
        strokes[strokes.count - 1].points.append(Self.clamped(point))
    }

    func undoStroke() {
        if !strokes.isEmpty { strokes.removeLast() }
    }

    func clearMask() {
        strokes.removeAll()
    }

    private static func clamped(_ point: CGPoint) -> CGPoint {
        CGPoint(x: min(max(point.x, 0), 1), y: min(max(point.y, 0), 1))
    }

    /// The mask as an 8-bit grey image: black everywhere, brush strokes white, eraser strokes black again.
    static func renderMask(_ strokes: [MaskStroke], pixelSize: CGSize) -> CGImage? {
        let width = Int(pixelSize.width.rounded()), height = Int(pixelSize.height.rounded())
        guard width > 0, height > 0,
            let context = CGContext(
                data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)
        else { return nil }
        context.setFillColor(gray: 0, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        context.setLineCap(.round)
        context.setLineJoin(.round)
        // Stroke points start at the top left; Core Graphics starts at the bottom left.
        func place(_ p: CGPoint) -> CGPoint { CGPoint(x: p.x * Double(width), y: (1 - p.y) * Double(height)) }
        for stroke in strokes {
            let value: CGFloat = stroke.erases ? 0 : 1
            let diameter = max(1, stroke.width * Double(width))
            context.setStrokeColor(gray: value, alpha: 1)
            context.setFillColor(gray: value, alpha: 1)
            context.setLineWidth(diameter)
            let points = stroke.points.map(place)
            if points.count == 1, let center = points.first {
                context.fillEllipse(in: CGRect(x: center.x - diameter / 2, y: center.y - diameter / 2, width: diameter, height: diameter))
            } else if let start = points.first {
                context.move(to: start)
                context.addLines(between: points)
                context.strokePath()
            }
        }
        return context.makeImage()
    }

    // MARK: Rules

    func steps(for model: ModelInfo) -> Int { stepsOverride ?? model.defaultSteps }

    func guidanceValue(for model: ModelInfo) -> Double? {
        guard model.guidance, let range = model.guidanceRange, range.count == 2 else { return nil }
        return min(max(guidance ?? 4.0, range[0]), range[1])
    }

    /// What's wrong with the form for this model, or nil when it can be queued.
    func problem(for model: ModelInfo?) -> String? {
        guard let model else { return "Choose a model." }
        if !model.supportsEdit { return "\(model.label) can't edit images. Choose a model that can." }
        if references.isEmpty { return "Add an image to edit." }
        if prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { return "Write an instruction." }
        if references.count > model.maxReferences {
            return "\(model.label) takes at most \(model.maxReferences) reference images."
        }
        for url in references where size(of: url) == nil {
            return "\(url.lastPathComponent) can't be read. Remove it or add it again."
        }
        if hasMask && !model.supportsMask { return "\(model.label) can't use masks. Clear the mask or choose another model." }
        let steps = steps(for: model)
        if steps < model.minSteps || steps > 200 { return "Steps must be between \(model.minSteps) and 200." }
        if !(strength > 0 && strength <= 1) { return "The amount of change must be above 0 and at most 1." }
        if fixedSeed < 0 || fixedSeed > Int(UInt32.max) { return "The seed must be between 0 and \(UInt32.max)." }
        return nil
    }

    /// The output size used with a painted mask: the first reference's shape at the chosen resolution, so
    /// the mask isn't stretched (mflux resizes the mask to the output size).
    func maskedSize(for model: ModelInfo, reference: CGSize) -> (width: Int, height: Int) {
        ImageSize.fitted(
            ratio: reference.width / max(reference.height, 1), side: outputResolution,
            multiple: model.sizeMultiple, min: model.minSize, max: model.maxSize)
    }

    /// One job per seed, like Generate. With a painted mask, each job gets `<output stem>.mask.png`.
    func makeJobs(
        model: ModelInfo, lowRam: Bool, outputFolder: URL, now: Date = .now, taken: Set<String> = []
    ) throws -> [JobQueue.Job] {
        guard problem(for: model) == nil, let first = references.first else { return [] }
        var size: (width: Int, height: Int)?
        var mask: CGImage?
        if hasMask {
            guard let pixels = Self.imageSize(at: first), let image = Self.renderMask(strokes, pixelSize: pixels) else {
                throw CocoaError(.fileReadCorruptFile, userInfo: [NSFilePathErrorKey: first.path])
            }
            size = maskedSize(for: model, reference: pixels)
            mask = image
        }
        let autoMaskText = autoMask.trimmingCharacters(in: .whitespacesAndNewlines)
        let negative = negativePrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let count = min(max(batchCount, 1), GenerateModel.maxBatch)
        var reserved = taken
        var jobs: [JobQueue.Job] = []
        for index in 0..<count {
            let seed = seedMode == .fixed ? (fixedSeed + index) % (Int(UInt32.max) + 1) : Int.random(in: 0...Int(UInt32.max))
            let output = OutputNaming.nextURL(in: outputFolder, seed: seed, date: now, reserved: &reserved)
            var maskPath: String?
            if let mask {
                let url = output.deletingPathExtension().appendingPathExtension("mask.png")
                try Self.writePNG(mask, to: url)
                maskPath = url.path
            }
            let params = EditParams(
                prompt: prompt,
                negativePrompt: model.guidance && !negative.isEmpty ? negative : nil,
                seed: seed,
                steps: steps(for: model),
                guidance: guidanceValue(for: model),
                references: references.map(\.path),
                maskPath: maskPath,
                autoMask: maskPath == nil && model.supportsMask && !autoMaskText.isEmpty ? autoMaskText : nil,
                strength: strength,
                outputResolution: outputResolution,
                width: size?.width,
                height: size?.height,
                useStepCache: useStepCache,
                enhancePrompt: enhancePrompt,
                outputPath: output.path,
                previewEvery: showPreviews ? GenerateModel.previewInterval : 0
            )
            jobs.append(JobQueue.Job(model: model, lowRam: lowRam, work: .edit(params)))
        }
        return jobs
    }

    /// Fills the form from an earlier edit ("Reuse Settings"). A painted mask can't be turned back into
    /// strokes, so the mask starts empty; references that no longer exist are dropped.
    func apply(_ params: EditParams, modelKey: String) {
        self.modelKey = modelKey
        references = params.references.map { URL(filePath: $0) }.filter { FileManager.default.fileExists(atPath: $0.path) }
        strokes.removeAll()
        prompt = params.prompt
        negativePrompt = params.negativePrompt ?? ""
        seedMode = .fixed
        fixedSeed = params.seed
        batchCount = 1
        stepsOverride = params.steps
        guidance = params.guidance
        autoMask = params.autoMask ?? ""
        strength = params.strength
        outputResolution = params.outputResolution
        useStepCache = params.useStepCache
        enhancePrompt = params.enhancePrompt
    }

    // MARK: Files

    /// The pixel size as mflux sees it (EXIF orientation applied), or nil if the file isn't a readable image.
    static func imageSize(at url: URL) -> CGSize? {
        WorkerImage.pixelSize(at: url)
    }

    static func writePNG(_ image: CGImage, to url: URL) throws {
        try WorkerImage.writePNG(image, to: url)
    }
}
