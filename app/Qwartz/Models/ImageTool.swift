import Foundation

/// The chat's one tool, `generate_image` (spec F). Its schema goes to the chat template as written; its arguments
/// become image jobs the chat owns, with the image model from Settings → Chat and that model's defaults; and their
/// outcome becomes the tool result the model reads. The model never sees the image, only that result.
enum ImageTool {
    static let name = "generate_image"
    /// The most images one call makes.
    static let maxCount = 4
    /// The side of an image whose call gives no size.
    static let defaultSide = 1024

    /// The function object sent in a chat's `tools`, keys in this order (the template writes it with `tojson`, which
    /// keeps it). RECON §17's agent eval measured this schema.
    static let schema: JSONValue = [
        "type": "function",
        "function": [
            "name": "generate_image",
            "description": "Make an image on the user's Mac with the local image model. Returns the saved file names.",
            "parameters": [
                "type": "object",
                "properties": [
                    "prompt": ["type": "string", "description": "A vivid, detailed description of the image."],
                    "width": ["type": "integer", "description": "Width in pixels (default 1024)."],
                    "height": ["type": "integer", "description": "Height in pixels (default 1024)."],
                    "seed": ["type": "integer", "description": "A seed to repeat a result."],
                    "count": ["type": "integer", "description": "How many images, 1 to 4 (default 1)."],
                ],
                "required": ["prompt"],
            ],
        ],
    ]

    /// Arguments the tool can't use. `message` goes back to the model in the tool result ("width must be a number").
    struct ToolArgumentError: Error, Equatable {
        let message: String
    }

    /// The jobs for one call: `count` images (1 to 4) of `prompt`, sized from `width` and `height` (1024 each when
    /// missing) on the model's grid and within its range, with the model's default steps and guidance. The seed is
    /// random unless given; a given seed counts up across the images, as a fixed seed does in Generate. Names are new
    /// files in `outputFolder`, none of them in `taken`.
    static func jobs(
        arguments: [String: JSONValue], model: ModelInfo, lowRam: Bool, outputFolder: URL, taken: Set<String>,
        owner: JobQueue.Owner, now: Date = .now
    ) -> Result<[JobQueue.Job], ToolArgumentError> {
        do {
            let prompt = try text(arguments["prompt"], name: "prompt")
            let width = try integer(arguments["width"], name: "width", rounding: true) ?? defaultSide
            let height = try integer(arguments["height"], name: "height", rounding: true) ?? defaultSide
            let seed = try integer(arguments["seed"], name: "seed", rounding: false)
            let count = min(max(try integer(arguments["count"], name: "count", rounding: true) ?? 1, 1), maxCount)
            let seedLimit = Int(UInt32.max)
            if let seed, seed < 0 || seed > seedLimit {
                throw ToolArgumentError(message: "seed must be between 0 and \(seedLimit)")
            }
            guard model.modes.contains("txt2img") else {
                throw ToolArgumentError(message: "\(model.label) can't make an image from a prompt alone")
            }
            let snappedWidth = ImageSize.snap(Double(width), multiple: model.sizeMultiple, min: model.minSize, max: model.maxSize)
            let snappedHeight = ImageSize.snap(Double(height), multiple: model.sizeMultiple, min: model.minSize, max: model.maxSize)
            var reserved = taken
            let jobs = (0..<count).map { index in
                let imageSeed = seed.map { ($0 + index) % (seedLimit + 1) } ?? Int.random(in: 0...seedLimit)
                let output = OutputNaming.nextURL(in: outputFolder, seed: imageSeed, date: now, reserved: &reserved)
                let params = GenerateParams(
                    prompt: prompt, negativePrompt: nil, seed: imageSeed, steps: nil, guidance: nil, width: snappedWidth,
                    height: snappedHeight, initImage: nil, imageStrength: nil, outputPath: output.path)
                return JobQueue.Job(model: model, lowRam: lowRam, work: .generate(params), owner: owner)
            }
            return .success(jobs)
        } catch let error as ToolArgumentError {
            return .failure(error)
        } catch {
            return .failure(ToolArgumentError(message: error.localizedDescription))
        }
    }

    /// One image the call made, as the tool result lists it.
    struct Made: Equatable, Sendable {
        /// The file name in the output folder.
        var file: String
        var width: Int?
        var height: Int?
        var seed: Int
    }

    /// The tool result for a call: `{"ok":true,"model":…,"images":[{"file":…,"width":…,"height":…,"seed":…}],
    /// "seconds":…}` in compact JSON, with `"error"` added when some of the images failed; without any image, the
    /// first failure (`failureText`).
    static func resultText(model: String, images: [Made], seconds: Double, failures: [String] = []) -> String {
        guard !images.isEmpty else { return failureText(failures.first ?? "No image was made.") }
        let listed: [JSONValue] = images.map { image in
            var object: JSONObject = ["file": .string(image.file)]
            if let width = image.width { object["width"] = .number(Double(width)) }
            if let height = image.height { object["height"] = .number(Double(height)) }
            object["seed"] = .number(Double(image.seed))
            return .object(object)
        }
        var result: JSONObject = [
            "ok": true, "model": .string(model), "images": .array(listed),
            "seconds": .number(seconds.isFinite ? (seconds * 10).rounded() / 10 : 0),
        ]
        if let failure = failures.first {
            result["error"] = .string("\(failures.count) of \(images.count + failures.count) images failed: \(failure)")
        }
        return JSONValue.object(result).jsonText
    }

    /// A download size for the model to read: "5.9 GB", whatever the user's locale (the tool result is for the model,
    /// not the screen).
    static func sizeText(_ bytes: Int64) -> String {
        bytes.formatted(.byteCount(style: .file, spellsOutZero: false).locale(Locale(identifier: "en_US_POSIX")))
    }

    /// `{"ok":false,"error":…}`: what went wrong, for the model to tell the user.
    static func failureText(_ message: String) -> String {
        JSONValue.object(["ok": false, "error": .string(message)]).jsonText
    }

    /// A tool result read back (`resultText` or `failureText`), for the chat's image card.
    struct ToolResult: Equatable, Sendable {
        var ok: Bool
        var model: String?
        var images: [Made]
        var seconds: Double?
        var error: String?

        /// Nil for text that isn't a result Qwartz wrote, such as the limit text.
        init?(text: String) {
            guard let object = JSONValue.parse(text)?.objectValue, case .bool(let ok)? = object["ok"] else { return nil }
            func number(_ value: JSONValue?) -> Double? {
                if case .number(let number)? = value { return number }
                return nil
            }
            func integer(_ value: JSONValue?) -> Int? { number(value).flatMap { Int(exactly: $0.rounded()) } }
            self.ok = ok
            model = object["model"]?.stringValue
            images = (object["images"]?.arrayValue ?? []).compactMap { value in
                guard let image = value.objectValue, let file = image["file"]?.stringValue else { return nil }
                return Made(
                    file: file, width: integer(image["width"]), height: integer(image["height"]),
                    seed: integer(image["seed"]) ?? 0)
            }
            seconds = number(object["seconds"])
            error = object["error"]?.stringValue
        }
    }

    // MARK: Arguments

    private static func text(_ value: JSONValue?, name: String) throws -> String {
        switch value {
        case nil, .null?:
            throw ToolArgumentError(message: "\(name) is missing")
        case .string(let text)?:
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { throw ToolArgumentError(message: "\(name) is empty") }
            return trimmed
        default:
            throw ToolArgumentError(message: "\(name) must be text")
        }
    }

    /// An optional whole number. Text holding a number counts (a model may write `"1024"`); `rounding` takes the
    /// nearest whole number for sizes, which are snapped anyway, where a seed must be exact.
    private static func integer(_ value: JSONValue?, name: String, rounding: Bool) throws -> Int? {
        let number: Double
        switch value {
        case nil, .null?:
            return nil
        case .number(let given)?:
            number = given
        case .string(let text)?:
            guard let parsed = Double(text.trimmingCharacters(in: .whitespacesAndNewlines)) else {
                throw ToolArgumentError(message: "\(name) must be a number")
            }
            number = parsed
        default:
            throw ToolArgumentError(message: "\(name) must be a number")
        }
        guard number.isFinite else { throw ToolArgumentError(message: "\(name) must be a number") }
        let whole = number.rounded()
        if !rounding, whole != number { throw ToolArgumentError(message: "\(name) must be a whole number") }
        // Far outside every range: the caller clamps or refuses it.
        return Int(max(min(whole, 1e15), -1e15))
    }
}
