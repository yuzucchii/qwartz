import Foundation
import Testing

@testable import Qwartz

@MainActor
struct GenerateModelTests {
    @Test func aspectPresetsKeepTheAreaOnTheModelsGrid() {
        let square = ImageSize.fitted(aspect: .square, side: 1024, multiple: 16, min: 128, max: 2048)
        #expect(square.width == 1024 && square.height == 1024)
        let wide = ImageSize.fitted(aspect: .wide16x9, side: 1024, multiple: 32, min: 128, max: 2048)
        #expect(wide.width % 32 == 0 && wide.height % 32 == 0)
        #expect(wide.width == 1376 && wide.height == 768)
        let tall = ImageSize.fitted(aspect: .portrait2x3, side: 768, multiple: 16, min: 128, max: 2048)
        #expect(tall.width == 624 && tall.height == 944)
    }

    @Test func snappingStaysInsideTheModelsRange() {
        #expect(ImageSize.snap(50, multiple: 32, min: 128, max: 2048) == 128)
        #expect(ImageSize.snap(5000, multiple: 32, min: 128, max: 2048) == 2048)
        #expect(ImageSize.snap(130, multiple: 48, min: 100, max: 1000) == 144)
    }

    @Test func everyModelStartsAt1024() {
        let form = GenerateModel()
        for model in [TestSupport.model(), TestSupport.model(key: "qwen", family: "qwen21", sizeMultiple: 32)] {
            let size = form.size(for: model)
            #expect(size.width == 1024 && size.height == 1024, "\(model.key)")
        }
    }

    @Test func customSizesAreValidated() {
        let qwen = TestSupport.model(key: "qwen", family: "qwen21", sizeMultiple: 32)
        #expect(ImageSize.problem(width: 1000, height: 1024, model: qwen)?.contains("multiple of 32") == true)
        #expect(ImageSize.problem(width: 64, height: 64, model: qwen)?.contains("between 128 and 2048") == true)
        #expect(ImageSize.problem(width: 1024, height: 768, model: qwen) == nil)
    }

    @Test func formProblems() {
        let form = GenerateModel()
        let model = TestSupport.model()
        #expect(form.problem(for: nil) == "Choose a model.")
        #expect(form.problem(for: model) == "Write a prompt.")
        form.prompt = "a lighthouse"
        #expect(form.problem(for: model) == nil)
        form.stepsOverride = 0
        #expect(form.problem(for: model)?.contains("Steps") == true)
        form.stepsOverride = nil
        form.initImage = URL(filePath: "/tmp/in.png")
        #expect(form.problem(for: TestSupport.model(modes: ["txt2img"]))?.contains("can't start from an image") == true)
    }

    @Test func aFixedSeedBatchCountsUpWithDistinctFiles() throws {
        let folder = try TestSupport.temporaryDirectory()
        let form = GenerateModel()
        form.prompt = "a lighthouse"
        form.seedMode = .fixed
        form.fixedSeed = 42
        form.batchCount = 3
        form.negativePrompt = "blurry"
        let jobs = form.makeJobs(model: TestSupport.model(), lowRam: true, outputFolder: folder)
        #expect(jobs.map(\.seed) == [42, 43, 44])
        #expect(Set(jobs.map(\.outputPath)).count == 3)
        #expect(jobs.allSatisfy { $0.outputPath.hasPrefix(folder.path) && $0.lowRam })
        let first = try #require(jobs.first?.generateParams)
        #expect(first.negativePrompt == nil && first.guidance == nil, "Z-Image runs without CFG")
        #expect(first.steps == 9 && first.width == 1024 && first.previewEvery == 0)
    }

    @Test func guidanceAndInitImageOnlyWhereTheModelTakesThem() throws {
        let folder = try TestSupport.temporaryDirectory()
        let form = GenerateModel()
        form.prompt = "a lighthouse"
        form.negativePrompt = "blurry"
        form.initImage = URL(filePath: "/tmp/in.png")
        form.imageStrength = 0.3
        let base = TestSupport.model(key: "qwen-base", family: "qwen21", guidance: true, sizeMultiple: 32)
        let params = try #require(form.makeJobs(model: base, lowRam: false, outputFolder: folder).first?.generateParams)
        #expect(params.negativePrompt == "blurry" && params.guidance == 4.0)
        #expect(params.initImage == "/tmp/in.png" && params.imageStrength == 0.3)
    }

    @Test func outputNamesNeverCollide() throws {
        let folder = try TestSupport.temporaryDirectory()
        let date = Date(timeIntervalSince1970: 1_800_000_000)
        var reserved: Set<String> = []
        let first = OutputNaming.nextURL(in: folder, seed: 7, date: date, reserved: &reserved)
        let second = OutputNaming.nextURL(in: folder, seed: 7, date: date, reserved: &reserved)
        #expect(first != second && second.lastPathComponent.hasSuffix("-7-2.png"))
        try FileManager.default.createDirectory(at: first.deletingLastPathComponent(), withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: first.path, contents: Data())
        var fresh: Set<String> = []
        #expect(OutputNaming.nextURL(in: folder, seed: 7, date: date, reserved: &fresh) == second)
    }
}
