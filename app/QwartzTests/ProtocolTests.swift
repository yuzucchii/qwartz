import Foundation
import Testing

@testable import Qwartz

/// Encoding and decoding against the examples in docs/PROTOCOL.md.
struct ProtocolTests {
    private func object(_ line: Data) throws -> [String: Any] {
        try #require(JSONSerialization.jsonObject(with: line) as? [String: Any])
    }

    @Test func generateIsOneLineWithProtocolNames() throws {
        let params = GenerateParams(
            prompt: "a fox\nin snow", negativePrompt: nil, seed: 7, steps: nil, guidance: nil, width: 768, height: 512,
            initImage: "/tmp/in.png", imageStrength: 0.3, outputPath: "/tmp/out.png", previewEvery: 2)
        let line = try WorkerCommand.generate(params).encodedLine(id: "5")
        #expect(line.last == 0x0A)
        #expect(!line.dropLast().contains(0x0A), "a newline inside a string must be escaped")
        let json = try object(line)
        #expect(json["v"] as? Int == 1)
        #expect(json["id"] as? String == "5")
        #expect(json["cmd"] as? String == "generate")
        #expect(json["prompt"] as? String == "a fox\nin snow")
        #expect(json["init_image"] as? String == "/tmp/in.png")
        #expect(json["image_strength"] as? Double == 0.3)
        #expect(json["output_path"] as? String == "/tmp/out.png")
        #expect(json["preview_every"] as? Int == 2)
        #expect(json["steps"] == nil && json["negative_prompt"] == nil, "nil is left out, which the worker reads as null")
    }

    @Test func editIsOneLineWithProtocolNames() throws {
        let params = EditParams(
            prompt: "make the jacket green", negativePrompt: nil, seed: 7, steps: nil, guidance: nil,
            references: ["/a.png", "/b.png"], maskPath: "/m.png", autoMask: nil, strength: 0.8, outputResolution: 1024,
            width: nil, height: nil, outputPath: "/o.png")
        let line = try WorkerCommand.edit(params).encodedLine(id: "6")
        let json = try object(line)
        #expect(json["cmd"] as? String == "edit")
        #expect(json["references"] as? [String] == ["/a.png", "/b.png"])
        #expect(json["mask_path"] as? String == "/m.png")
        #expect(json["strength"] as? Double == 0.8)
        #expect(json["output_resolution"] as? Int == 1024)
        #expect(json["use_kv_cache"] as? Bool == true)
        #expect(json["use_step_cache"] as? Bool == false)
        #expect(json["auto_mask"] == nil && json["width"] == nil && json["height"] == nil)
        #expect(WorkerCommand.edit(params).isWork)
    }

    @Test func decodesCustomAndUnusableModels() throws {
        let line = #"{"v":1,"id":"2","event":"models","models":[{"key":"custom:mine","family":"qwen21","label":"Mine","default_steps":8,"min_steps":2,"guidance":false,"guidance_range":null,"modes":["edit","img2img","mask","txt2img"],"size_multiple":32,"min_size":128,"max_size":2048,"max_references":10,"rgba":true,"checkpoints":[{"repo":"/m/mine","revision":null,"bits":4,"bytes":300,"cached":true}],"custom":true,"base":"qwen-image-2.1-turbo"}],"unusable":[{"name":"mystery","path":"/m/mystery","problem":"Can't tell which model this is based on."}]}"#
        guard case .models(let list, let unusable) = try EventLine.decode(Data(line.utf8)).event, let mine = list.first else {
            Issue.record("not models"); return
        }
        #expect(mine.isCustom && mine.base == "qwen-image-2.1-turbo" && mine.supportsMask && mine.supportsEdit)
        #expect(unusable == [UnusableModel(name: "mystery", path: "/m/mystery", problem: "Can't tell which model this is based on.")])

        let old = #"{"v":1,"id":"2","event":"models","models":[{"key":"z-image-turbo","family":"z_image","label":"Z-Image Turbo","default_steps":9,"min_steps":1,"guidance":false,"guidance_range":null,"modes":["img2img","txt2img"],"size_multiple":16,"min_size":128,"max_size":2048,"max_references":0,"rgba":false,"checkpoints":[]}]}"#
        guard case .models(let oldList, let none) = try EventLine.decode(Data(old.utf8)).event, let zimage = oldList.first else {
            Issue.record("not models"); return
        }
        #expect(!zimage.isCustom && zimage.base == nil && !zimage.supportsMask && none.isEmpty)

        let ready = #"{"v":1,"id":"1","event":"ready","protocol":1,"pid":1,"families":[],"engine":"fake","models_dir":"/Users/me/.config/qwartz/models"}"#
        guard case .ready(let info) = try EventLine.decode(Data(ready.utf8)).event else { Issue.record("not ready"); return }
        #expect(info.modelsDir == "/Users/me/.config/qwartz/models")
    }

    @Test func loadUsesProtocolNames() throws {
        let params = LoadParams(model: "qwen-image-2.1-turbo", lowRam: true, computePrecision: "float16")
        let json = try object(WorkerCommand.load(params).encodedLine(id: "1"))
        #expect(json["model"] as? String == "qwen-image-2.1-turbo")
        #expect(json["low_ram"] as? Bool == true)
        #expect(json["compute_precision"] as? String == "float16")
        #expect(json["small_text_encoder"] as? Bool == false)
    }

    @Test func cancelAndBareCommands() throws {
        #expect(try object(WorkerCommand.cancel(target: "3").encodedLine(id: "9"))["target"] as? String == "3")
        let hello = try object(WorkerCommand.hello.encodedLine(id: "1"))
        #expect(Set(hello.keys) == ["v", "id", "cmd"])
        #expect(!WorkerCommand.cancel(target: "3").expectsReply)
        #expect(WorkerCommand.generate(TestSupport.generate(into: URL(filePath: "/tmp"))).isWork)
        #expect(!WorkerCommand.stats.isWork)
    }

    @Test func decodesTheProtocolExamples() throws {
        func decode(_ text: String) throws -> EventLine { try EventLine.decode(Data(text.utf8)) }

        let ready = try decode(
            #"{"v":1,"id":"1","event":"ready","protocol":1,"pid":4242,"families":["qwen21","z_image"],"engine":"mflux","mflux":"0.24.0","mlx":"0.32.5","python":"3.13.18","chip":"Apple M5","ram_gb":16,"gpu_working_set_gb":12.7}"#
        )
        guard case .ready(let info) = ready.event else { Issue.record("not ready: \(ready)"); return }
        #expect(ready.id == "1" && info.pid == 4242 && info.ramGb == 16 && info.gpuWorkingSetGb == 12.7 && info.protocolVersion == 1)

        let models = try decode(
            #"{"v":1,"id":"2","event":"models","models":[{"key":"z-image-turbo","family":"z_image","label":"Z-Image Turbo","default_steps":9,"min_steps":1,"guidance":false,"guidance_range":null,"modes":["img2img","txt2img"],"size_multiple":16,"min_size":128,"max_size":2048,"max_references":0,"rgba":false,"checkpoints":[{"repo":"mflux-community/z-image-turbo-mflux-q4","revision":"f427e257","bits":4,"bytes":5902988435,"cached":false}]}]}"#
        )
        guard case .models(let list, _) = models.event, let first = list.first else { Issue.record("not models"); return }
        #expect(first.key == "z-image-turbo" && first.sizeMultiple == 16 && first.defaultCheckpoint?.bytes == 5_902_988_435)
        #expect(first.supportsImageToImage && !first.supportsEdit && first.guidanceRange == nil)

        #expect(
            try decode(#"{"v":1,"id":"3","event":"download_progress","bytes":1048576,"total":5902988435}"#).event
                == .downloadProgress(bytes: 1_048_576, total: 5_902_988_435))
        #expect(
            try decode(#"{"v":1,"id":"5","event":"progress","step":1,"of":9,"elapsed":4.1,"preview_path":null}"#).event
                == .progress(StepProgress(step: 1, of: 9, elapsed: 4.1, previewPath: nil)))
        let done = try decode(
            #"{"v":1,"id":"5","event":"done","path":"/p/5.png","metadata_path":"/p/5.metadata.json","seconds":38.2,"seed":42,"width":1024,"height":1024,"peak_memory_gb":7.9}"#
        )
        #expect(
            done.event
                == .done(JobDone(path: "/p/5.png", metadataPath: "/p/5.metadata.json", seconds: 38.2, seed: 42, width: 1024, height: 1024, peakMemoryGb: 7.9)))
        #expect(try decode(#"{"v":1,"id":"5","event":"cancelled","at_step":3}"#).event == .cancelled(atStep: 3))
        let stats = try decode(#"{"v":1,"id":null,"event":"stats","model":null,"checkpoint":null,"mlx_active_gb":0.0,"mlx_cache_gb":0.0,"mlx_peak_gb":0.0}"#)
        #expect(stats.id == nil && stats.event == .stats(WorkerStats(mlxActiveGb: 0, mlxCacheGb: 0, mlxPeakGb: 0)))
        #expect(
            try decode(#"{"v":1,"id":"5","event":"error","code":"bad_request","message":"width must be a multiple of 32"}"#).event
                == .error(WorkerFailure(code: "bad_request", message: "width must be a multiple of 32")))
        #expect(try decode(#"{"v":1,"id":"9","event":"unloaded"}"#).event == .unloaded)
        #expect(try decode(#"{"v":1,"id":"10","event":"bye"}"#).event == .bye)
    }

    @Test func unknownEventsAndFieldsAreTolerated() throws {
        let future = try EventLine.decode(Data(#"{"v":1,"id":"4","event":"thumbnail","path":"/x.png"}"#.utf8))
        #expect(future.event == .unknown("thumbnail"))
        #expect(!future.event.isTerminal)
        let extra = try EventLine.decode(Data(#"{"v":1,"id":"4","event":"unloaded","new_field":[1,2]}"#.utf8))
        #expect(extra.event == .unloaded)
    }

    @Test func unreadableLinesKeepTheirIdAndWhetherTheyEndTheRequest() {
        func salvage(_ text: String) -> EventLine.Salvage? { EventLine.Salvage.of(Data(text.utf8)) }
        let progress = salvage(#"{"v":1,"id":"4","event":"progress","step":"one"}"#)
        #expect(progress == EventLine.Salvage(id: "4", event: "progress") && progress?.isTerminal == false)
        #expect(salvage(#"{"v":1,"id":"4","event":"download_progress","bytes":"many"}"#)?.isTerminal == false)
        #expect(salvage(#"{"v":1,"id":"4","event":"done","path":5}"#)?.isTerminal == true)
        // No readable event name: taken as terminal, so the request can't hang.
        let nameless = salvage(#"{"v":1,"id":"4","event":7}"#)
        #expect(nameless == EventLine.Salvage(id: "4", event: nil) && nameless?.isTerminal == true)
        #expect(salvage(#"{"v":1,"id":4,"event":"done"}"#)?.id == nil)
        #expect(salvage("[1,2]") == nil && salvage("not json") == nil)
    }

    @Test func linesSplitOnlyOnNewlineBytes() throws {
        // The worker writes non-ASCII raw (ensure_ascii=False), so U+2028, U+2029 and U+0085 can appear inside a line.
        // (json.dumps escapes \r and \n, so those never appear raw.)
        let text = "{\"v\":1,\"id\":\"1\",\"event\":\"error\",\"code\":\"internal\",\"message\":\"a\u{2028}b\u{2029}c\u{85}d\"}\n{\"v\":1,\"id\":\"2\",\"event\":\"bye\"}\npartial\rline"
        var buffer = LineBuffer()
        var lines: [Data] = []
        for byte in Data(text.utf8) {
            if let line = buffer.append(byte) { lines.append(line) }
        }
        #expect(lines.count == 2)
        #expect(try EventLine.decode(lines[0]).event == .error(WorkerFailure(code: "internal", message: "a\u{2028}b\u{2029}c\u{85}d")))
        #expect(try EventLine.decode(lines[1]).event == .bye)
        #expect(buffer.finish() == Data("partial\rline".utf8))
        #expect(buffer.finish() == nil)
    }
}
