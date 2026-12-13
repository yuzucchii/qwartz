import CoreGraphics
import Foundation
import ImageIO
import Testing

@testable import Qwartz

/// The Edit screen's form: references, mask painting, sizing and the jobs it queues.
@MainActor
struct EditModelTests {
    private func qwen(modes: [String] = ["edit", "img2img", "mask", "txt2img"], guidance: Bool = false) -> ModelInfo {
        TestSupport.model(
            key: "qwen-image-2.1-turbo", family: "qwen21", guidance: guidance, modes: modes, sizeMultiple: 32, rgba: true,
            maxReferences: 10)
    }

    private func reference(_ width: Int, _ height: Int, in folder: URL? = nil, name: String? = nil) throws -> URL {
        let folder = try folder ?? TestSupport.temporaryDirectory()
        let url = folder.appending(path: name ?? "ref-\(width)x\(height).png")
        try TestSupport.writePNG(width: width, height: height, to: url)
        return url
    }

    /// The grey value at (x, y), with y counted from the top as in the picture.
    private func pixel(_ image: CGImage, x: Int, y: Int) -> UInt8 {
        let context = CGContext(
            data: nil, width: image.width, height: image.height, bitsPerComponent: 8, bytesPerRow: image.width,
            space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)!
        context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        return context.data!.load(fromByteOffset: y * image.width + x, as: UInt8.self)
    }

    @Test func problems() throws {
        let form = EditModel()
        let model = qwen()
        #expect(form.problem(for: model) == "Add an image to edit.")
        form.add([try reference(300, 200)])
        #expect(form.problem(for: model) == "Write an instruction.")
        form.prompt = "make the jacket green"
        #expect(form.problem(for: model) == nil)
        #expect(form.problem(for: TestSupport.model())?.contains("can't edit") == true)
        form.beginStroke(at: CGPoint(x: 0.5, y: 0.5))
        #expect(form.hasMask)
        #expect(form.problem(for: qwen(modes: ["edit", "txt2img"]))?.contains("masks") == true)
        try FileManager.default.removeItem(at: form.references[0])
        #expect(form.problem(for: model)?.contains("can't be read") == true)
    }

    @Test func addTakesImagesOnlyAndAtMostTen() throws {
        let folder = try TestSupport.temporaryDirectory()
        let images = try (0..<12).map { try reference(32, 32, in: folder, name: "r\($0).png") }
        let notes = folder.appending(path: "notes.txt")
        try Data("hi".utf8).write(to: notes)
        let form = EditModel()
        form.add([notes] + images + [images[0]])
        #expect(form.references == Array(images.prefix(EditModel.maxReferences)))
    }

    @Test func addTakesLocalFilesOnly() throws {
        let form = EditModel()
        form.add([try #require(URL(string: "https://example.com/cat.jpg"))])
        #expect(form.references.isEmpty, "a web image dragged from a browser isn't a file the worker can open")
    }

    @Test func problemReadsEachReferenceOnce() throws {
        let folder = try TestSupport.temporaryDirectory()
        let urls = try (0..<3).map { try reference(64, 48, in: folder, name: "r\($0).png") }
        var reads: [URL] = []
        let form = EditModel(readSize: { url in
            reads.append(url)
            return WorkerImage.pixelSize(at: url)
        })
        form.add(urls)
        form.prompt = "make it green"
        for _ in 0..<5 { #expect(form.problem(for: qwen()) == nil) }
        #expect(form.size(of: urls[0]) == CGSize(width: 64, height: 48))
        #expect(reads.count == 3, "the form is checked on every redraw; headers are read once")
        try FileManager.default.removeItem(at: urls[1])
        #expect(form.problem(for: qwen())?.contains("can't be read") == true, "a deleted reference is still caught")
    }

    @Test func sizesFollowAnEditedReference() throws {
        let url = try reference(64, 48)
        let form = EditModel()
        form.add([url])
        #expect(form.size(of: url) == CGSize(width: 64, height: 48))
        try TestSupport.writePNG(width: 30, height: 40, to: url)  // cropped and saved in place
        try FileManager.default.setAttributes([.modificationDate: Date.now.addingTimeInterval(5)], ofItemAtPath: url.path)
        #expect(form.size(of: url) == CGSize(width: 30, height: 40))
    }

    @Test func symlinkedReferencesFollowTheirTarget() throws {
        let folder = try TestSupport.temporaryDirectory()
        let target = try reference(64, 48, in: folder, name: "target.png")
        let link = folder.appending(path: "link.png")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: target)
        let form = EditModel()
        form.add([link])
        form.prompt = "make it green"
        #expect(form.size(of: link) == CGSize(width: 64, height: 48))
        try TestSupport.writePNG(width: 30, height: 40, to: target)
        try FileManager.default.setAttributes([.modificationDate: Date.now.addingTimeInterval(5)], ofItemAtPath: target.path)
        #expect(form.size(of: link) == CGSize(width: 30, height: 40))
        try FileManager.default.removeItem(at: target)
        #expect(form.problem(for: qwen())?.contains("can't be read") == true)
    }

    @Test func maskRender() throws {
        let line = MaskStroke(points: [CGPoint(x: 0.1, y: 0.5), CGPoint(x: 0.9, y: 0.5)], width: 0.2, erases: false)
        let image = try #require(EditModel.renderMask([line], pixelSize: CGSize(width: 100, height: 50)))
        #expect(image.width == 100 && image.height == 50)
        #expect(pixel(image, x: 50, y: 25) == 255)
        #expect(pixel(image, x: 2, y: 2) == 0)
        let erase = MaskStroke(points: [CGPoint(x: 0.5, y: 0.5)], width: 0.2, erases: true)
        let erased = try #require(EditModel.renderMask([line, erase], pixelSize: CGSize(width: 100, height: 50)))
        #expect(pixel(erased, x: 50, y: 25) == 0)
        #expect(pixel(erased, x: 20, y: 25) == 255)
    }

    @Test func maskCoordinatesStartTopLeft() throws {
        let nearTop = MaskStroke(points: [CGPoint(x: 0.5, y: 0.1)], width: 0.1, erases: false)
        let image = try #require(EditModel.renderMask([nearTop], pixelSize: CGSize(width: 100, height: 100)))
        #expect(pixel(image, x: 50, y: 10) == 255)
        #expect(pixel(image, x: 50, y: 90) == 0)
    }

    @Test func sizingRule() throws {
        let form = EditModel()
        form.add([try reference(1600, 900)])
        form.prompt = "add a moon"
        let output = try TestSupport.temporaryDirectory()
        let plain = try #require(try form.makeJobs(model: qwen(), lowRam: true, outputFolder: output).first?.editParams)
        #expect(plain.width == nil && plain.height == nil && plain.maskPath == nil)
        #expect(form.maskedSize(for: qwen(), reference: CGSize(width: 1600, height: 900)) == (1376, 768))
        form.beginStroke(at: CGPoint(x: 0.5, y: 0.5))
        let masked = try #require(try form.makeJobs(model: qwen(), lowRam: true, outputFolder: output).first?.editParams)
        #expect(masked.width == 1376 && masked.height == 768)
    }

    @Test func jobsCarryTheForm() throws {
        let folder = try TestSupport.temporaryDirectory()
        let first = try reference(320, 240, in: folder, name: "first.png")
        let second = try reference(200, 200, in: folder, name: "second.png")
        let form = EditModel()
        form.add([first, second])
        form.prompt = "put the cat on the sofa"
        form.seedMode = .fixed
        form.fixedSeed = 7
        form.batchCount = 2
        form.strength = 0.7
        form.autoMask = "the sofa"
        let output = try TestSupport.temporaryDirectory()
        let jobs = try form.makeJobs(model: qwen(), lowRam: true, outputFolder: output)
        let params = jobs.compactMap(\.editParams)
        #expect(params.map(\.seed) == [7, 8])
        #expect(params.allSatisfy { $0.references == [first.path, second.path] && $0.strength == 0.7 })
        #expect(params.allSatisfy { $0.autoMask == "the sofa" && $0.maskPath == nil && $0.guidance == nil })
        #expect(jobs.allSatisfy { $0.isEdit && $0.lowRam && $0.outputPath.hasPrefix(output.path) })

        form.beginStroke(at: CGPoint(x: 0.3, y: 0.3))
        form.extendStroke(to: CGPoint(x: 0.6, y: 0.6))
        let masked = try form.makeJobs(model: qwen(), lowRam: true, outputFolder: output).compactMap(\.editParams)
        for job in masked {
            #expect(job.autoMask == nil, "a painted mask wins over auto-mask")
            let mask = try #require(job.maskPath)
            #expect(mask.hasSuffix(".mask.png"))
            let source = try #require(CGImageSourceCreateWithURL(URL(filePath: mask) as CFURL, nil))
            let image = try #require(CGImageSourceCreateImageAtIndex(source, 0, nil))
            #expect(image.width == 320 && image.height == 240)
        }
    }

    @Test func guidanceOnlyForModelsWithGuidance() throws {
        let form = EditModel()
        form.add([try reference(64, 64)])
        form.prompt = "x"
        form.negativePrompt = "blurry"
        let output = try TestSupport.temporaryDirectory()
        let base = try #require(try form.makeJobs(model: qwen(guidance: true), lowRam: false, outputFolder: output).first?.editParams)
        #expect(base.guidance == 4.0 && base.negativePrompt == "blurry")
    }

    @Test func firstReferenceChangeClearsMask() throws {
        let folder = try TestSupport.temporaryDirectory()
        let a = try reference(64, 64, in: folder, name: "a.png")
        let b = try reference(64, 64, in: folder, name: "b.png")
        let form = EditModel()
        form.add([a, b])
        form.beginStroke(at: CGPoint(x: 0.5, y: 0.5))
        form.move(from: 1, to: 1)
        #expect(form.hasMask, "moving nothing keeps the mask")
        form.makeFirst(1)
        #expect(form.references == [b, a] && !form.hasMask)
        form.beginStroke(at: CGPoint(x: 0.5, y: 0.5))
        form.remove(at: 1)
        #expect(form.hasMask, "removing another reference keeps the mask")
        form.remove(at: 0)
        #expect(form.references.isEmpty && !form.hasMask)
    }

    @Test func applyRestoresAnEdit() throws {
        let folder = try TestSupport.temporaryDirectory()
        let a = try reference(64, 64, in: folder, name: "a.png")
        let params = EditParams(
            prompt: "again", negativePrompt: nil, seed: 99, steps: 6, guidance: nil, references: [a.path, "/missing.png"],
            maskPath: nil, autoMask: "the hat", strength: 0.5, outputResolution: 768, width: nil, height: nil,
            outputPath: "/tmp/x.png")
        let form = EditModel()
        form.apply(params, modelKey: "custom:mine")
        #expect(form.modelKey == "custom:mine" && form.prompt == "again" && form.seedMode == .fixed && form.fixedSeed == 99)
        #expect(form.stepsOverride == 6 && form.strength == 0.5 && form.outputResolution == 768 && form.autoMask == "the hat")
        #expect(form.references == [a], "references that no longer exist are dropped")
    }
}
