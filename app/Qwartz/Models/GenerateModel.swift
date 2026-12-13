import Foundation
import Observation

/// The Generate screen's form. It turns its fields into queue jobs and validates them against the
/// model's rules (sizes, steps, guidance) before anything reaches the worker.
@MainActor
@Observable
final class GenerateModel {
    enum SeedMode: String, CaseIterable, Identifiable {
        case random, fixed
        var id: String { rawValue }
    }

    static let resolutions = [512, 768, 1024, 1280, 1536]
    static let maxBatch = 16
    static let previewInterval = 2

    var prompt = ""
    var negativePrompt = ""
    var modelKey = "z-image-turbo" {
        didSet { if modelKey != oldValue { stepsOverride = nil } }
    }
    /// nil uses the model's default step count.
    var stepsOverride: Int?
    var seedMode: SeedMode = .random
    var fixedSeed = 42
    var batchCount = 1
    var aspect: AspectRatio = .square
    /// The side of a square with the same pixel count as the output (aspect presets keep the area).
    var resolution: Int?
    var useCustomSize = false
    var customWidth = 1024
    var customHeight = 1024
    var guidance: Double?
    var initImage: URL?
    /// How strongly the init image shapes the result: 0 ignores it, higher keeps more (PROTOCOL.md).
    var imageStrength = 0.4
    var showPreviews = false

    func steps(for model: ModelInfo) -> Int { stepsOverride ?? model.defaultSteps }

    /// Fills the form from an earlier image ("Reuse Settings"): same model, prompt, seed, steps and exact size.
    func apply(_ params: GenerateParams, modelKey: String) {
        self.modelKey = modelKey
        prompt = params.prompt
        negativePrompt = params.negativePrompt ?? ""
        seedMode = .fixed
        fixedSeed = params.seed
        batchCount = 1
        stepsOverride = params.steps
        guidance = params.guidance
        useCustomSize = true
        customWidth = params.width
        customHeight = params.height
        initImage = params.initImage.map { URL(filePath: $0) }.flatMap { FileManager.default.fileExists(atPath: $0.path) ? $0 : nil }
        if let strength = params.imageStrength { imageStrength = strength }
    }

    /// Every model starts at 1024 px, Qwen-2.1 on 16 GB included: going into swap is accepted (RECON §8).
    static let defaultResolution = 1024

    func size(for model: ModelInfo) -> (width: Int, height: Int) {
        if useCustomSize { return (customWidth, customHeight) }
        return ImageSize.fitted(
            aspect: aspect, side: resolution ?? Self.defaultResolution,
            multiple: model.sizeMultiple, min: model.minSize, max: model.maxSize)
    }

    func guidanceValue(for model: ModelInfo) -> Double? {
        guard model.guidance, let range = model.guidanceRange, range.count == 2 else { return nil }
        return min(max(guidance ?? 4.0, range[0]), range[1])
    }

    /// What's wrong with the form for this model, or nil when it can be queued.
    func problem(for model: ModelInfo?) -> String? {
        guard let model else { return "Choose a model." }
        if prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { return "Write a prompt." }
        let (width, height) = size(for: model)
        if let problem = ImageSize.problem(width: width, height: height, model: model) { return problem }
        let steps = steps(for: model)
        if steps < model.minSteps || steps > 200 { return "Steps must be between \(model.minSteps) and 200." }
        if initImage != nil {
            if !model.supportsImageToImage { return "\(model.label) can't start from an image." }
            if !(0..<1).contains(imageStrength) { return "Image strength must be at least 0 and below 1." }
        }
        if fixedSeed < 0 || fixedSeed > Int(UInt32.max) { return "The seed must be between 0 and \(UInt32.max)." }
        return nil
    }

    /// One job per seed. A fixed seed counts up across the batch; random seeds are drawn per job.
    func makeJobs(
        model: ModelInfo, lowRam: Bool, outputFolder: URL, now: Date = .now, taken: Set<String> = []
    ) -> [JobQueue.Job] {
        guard problem(for: model) == nil else { return [] }
        let (width, height) = size(for: model)
        let count = min(max(batchCount, 1), Self.maxBatch)
        var reserved = taken
        return (0..<count).map { index in
            let seed = seedMode == .fixed ? (fixedSeed + index) % (Int(UInt32.max) + 1) : Int.random(in: 0...Int(UInt32.max))
            let output = OutputNaming.nextURL(in: outputFolder, seed: seed, date: now, reserved: &reserved)
            let negative = negativePrompt.trimmingCharacters(in: .whitespacesAndNewlines)
            let params = GenerateParams(
                prompt: prompt,
                negativePrompt: model.guidance && !negative.isEmpty ? negative : nil,
                seed: seed,
                steps: steps(for: model),
                guidance: guidanceValue(for: model),
                width: width,
                height: height,
                initImage: model.supportsImageToImage ? initImage?.path : nil,
                imageStrength: model.supportsImageToImage && initImage != nil ? imageStrength : nil,
                outputPath: output.path,
                previewEvery: showPreviews ? Self.previewInterval : 0
            )
            return JobQueue.Job(model: model, lowRam: lowRam, work: .generate(params))
        }
    }
}

enum AspectRatio: String, CaseIterable, Identifiable {
    case square = "1:1"
    case landscape4x3 = "4:3"
    case portrait3x4 = "3:4"
    case landscape3x2 = "3:2"
    case portrait2x3 = "2:3"
    case wide16x9 = "16:9"
    case tall9x16 = "9:16"

    var id: String { rawValue }

    var ratio: (width: Double, height: Double) {
        let parts = rawValue.split(separator: ":").compactMap { Double($0) }
        return (parts[0], parts[1])
    }
}

enum ImageSize {
    /// The size closest to `side × side` pixels in the given aspect, on the model's size grid.
    static func fitted(aspect: AspectRatio, side: Int, multiple: Int, min: Int, max: Int) -> (width: Int, height: Int) {
        let (a, b) = aspect.ratio
        return fitted(ratio: a / b, side: side, multiple: multiple, min: min, max: max)
    }

    /// The same for any width-to-height ratio (Edit uses the first reference's shape).
    static func fitted(ratio: Double, side: Int, multiple: Int, min: Int, max: Int) -> (width: Int, height: Int) {
        let width = Double(side) * ratio.squareRoot()
        let height = Double(side) / ratio.squareRoot()
        return (snap(width, multiple: multiple, min: min, max: max), snap(height, multiple: multiple, min: min, max: max))
    }

    static func snap(_ value: Double, multiple: Int, min low: Int, max high: Int) -> Int {
        let lowest = (low + multiple - 1) / multiple * multiple
        let highest = high / multiple * multiple
        let snapped = Int((value / Double(multiple)).rounded()) * multiple
        return Swift.min(Swift.max(snapped, lowest), highest)
    }

    static func problem(width: Int, height: Int, model: ModelInfo) -> String? {
        for (name, value) in [("Width", width), ("Height", height)] {
            if value % model.sizeMultiple != 0 {
                return "\(name) must be a multiple of \(model.sizeMultiple) for \(model.label), got \(value)."
            }
            if value < model.minSize || value > model.maxSize {
                return "\(name) must be between \(model.minSize) and \(model.maxSize), got \(value)."
            }
        }
        return nil
    }
}

enum OutputNaming {
    /// `<folder>/<yyyy-MM-dd>/<HHmmss>-<seed>.png`, with a counter when that name is taken.
    /// `reserved` holds names already handed out for jobs that haven't written their files yet.
    static func nextURL(in folder: URL, seed: Int, date: Date, reserved: inout Set<String>) -> URL {
        let day = format(date, "yyyy-MM-dd")
        let time = format(date, "HHmmss")
        let directory = folder.appending(path: day, directoryHint: .isDirectory)
        var counter = 1
        while true {
            let name = counter == 1 ? "\(time)-\(seed).png" : "\(time)-\(seed)-\(counter).png"
            let url = directory.appending(path: name)
            if !reserved.contains(url.path), !FileManager.default.fileExists(atPath: url.path) {
                reserved.insert(url.path)
                return url
            }
            counter += 1
        }
    }

    private static func format(_ date: Date, _ pattern: String) -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = .current
        formatter.dateFormat = pattern
        return formatter.string(from: date)
    }
}
