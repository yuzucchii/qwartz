import Foundation
import Testing

@testable import Qwartz

/// The chat worker's side of docs/PROTOCOL.md ("Chat worker"): `load` and `chat` on the wire, and the chat events.
struct ChatProtocolTests {
    private func object(_ line: Data) throws -> [String: Any] {
        try #require(JSONSerialization.jsonObject(with: line) as? [String: Any])
    }

    private func decode(_ text: String) throws -> EventLine { try EventLine.decode(Data(text.utf8)) }

    /// A tool schema with camelCase keys of its own, which must reach the template byte for byte.
    private static let tool: JSONValue = [
        "type": "function",
        "function": [
            "name": "generate_image",
            "description": "Make an image on the user's Mac.",
            "parameters": [
                "type": "object",
                "properties": ["prompt": ["type": "string"], "negativePrompt": ["type": "string"]],
                "required": ["prompt"],
                "additionalProperties": false,
            ],
        ],
    ]

    private static func params(
        messages: [ChatMessagePayload], tools: [JSONValue]? = nil, sampling: ChatSampling? = nil, cacheKey: String? = nil
    ) -> ChatParams {
        ChatParams(
            model: "deepseek-v4-qwen3.5-9b", messages: messages, tools: tools, think: true, sampling: sampling,
            maxTokens: 8192, contextLimit: 32768, cacheKey: cacheKey)
    }

    // MARK: Requests

    @Test func toolArgumentKeysSurviveTheWire() throws {
        let call = ToolCallPayload(id: "call_1", name: "generate_image", arguments: ["negativePrompt": 1, "top_k": 2])
        let params = Self.params(
            messages: [
                ChatMessagePayload(role: .user, content: "draw a fox"),
                ChatMessagePayload(role: .assistant, content: "", reasoningContent: "The user wants a fox.", toolCalls: [call]),
                ChatMessagePayload(role: .tool, content: #"{"ok":true}"#, toolCallId: "call_1"),
            ],
            tools: [Self.tool], cacheKey: "6F1C:deepseek-v4-qwen3.5-9b")
        let line = try WorkerCommand.chat(params).encodedLine(id: "3")
        #expect(line.last == 0x0A)
        #expect(!line.dropLast().contains(0x0A), "one line")
        let text = String(decoding: line, as: UTF8.self)
        #expect(!text.contains("negative_prompt") && !text.contains("additional_properties"), "no key was converted")
        // Foundation reads JSON 0 and 1 as booleans and 1.0 as an integer, so the kinds are checked on the text.
        #expect(text.contains(#""additionalProperties":false"#), "a boolean stays a boolean")
        #expect(text.contains(#""negativePrompt":1"#) && text.contains(#""top_k":2"#), "whole numbers stay integers")
        #expect(text.contains(#""think":true"#))

        let json = try object(line)
        let messages = try #require(json["messages"] as? [[String: Any]])
        let calls = try #require(messages[1]["tool_calls"] as? [[String: Any]])
        let arguments = try #require(calls.first?["arguments"] as? [String: Any])
        #expect(Set(arguments.keys) == ["negativePrompt", "top_k"])
        #expect(arguments["negativePrompt"] as? Int == 1 && arguments["top_k"] as? Int == 2)

        let tools = try #require(json["tools"] as? [[String: Any]])
        let function = try #require(tools.first?["function"] as? [String: Any])
        let schema = try #require(function["parameters"] as? [String: Any])
        #expect(Set(schema.keys) == ["type", "properties", "required", "additionalProperties"])
        #expect(schema["additionalProperties"] as? Bool == false)
        #expect(Set(try #require(schema["properties"] as? [String: Any]).keys) == ["prompt", "negativePrompt"])

        // The envelope and the protocol's own fields are snake_case.
        #expect(Set(json.keys) == ["v", "id", "cmd", "model", "messages", "tools", "think", "max_tokens", "context_limit", "cache_key"])
        #expect(json["v"] as? Int == 1 && json["id"] as? String == "3" && json["cmd"] as? String == "chat")
        #expect(json["max_tokens"] as? Int == 8192 && json["context_limit"] as? Int == 32768)
        #expect(json["cache_key"] as? String == "6F1C:deepseek-v4-qwen3.5-9b")

        // A tool call from the worker keeps its argument keys too.
        let event = try decode(
            #"{"v":1,"id":"3","event":"tool_call","call_id":"call_1","name":"generate_image","arguments":{"negativePrompt":"x","top_k":2,"nested":{"camelCase":true,"list":[1.5,null,"s"]}}}"#
        )
        #expect(event.id == "3")
        #expect(
            event.event
                == .toolCall(
                    callId: "call_1", name: "generate_image",
                    arguments: ["negativePrompt": "x", "top_k": 2, "nested": ["camelCase": true, "list": [1.5, .null, "s"]]]))
    }

    /// The template writes each tool with `tool | tojson`, which keeps the order it is given, so the model sees a schema
    /// in the order it was written: plan Task 15's `ImageTool.schema`, as RECON §17's agent eval sent it.
    @Test func toolSchemasKeepTheOrderTheyWereWrittenIn() throws {
        let schema: JSONValue = [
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
        let written = #"{"type":"function","function":{"name":"generate_image","description":"Make an image on the user's Mac with the local image model. Returns the saved file names.","parameters":{"type":"object","properties":{"prompt":{"type":"string","description":"A vivid, detailed description of the image."},"width":{"type":"integer","description":"Width in pixels (default 1024)."},"height":{"type":"integer","description":"Height in pixels (default 1024)."},"seed":{"type":"integer","description":"A seed to repeat a result."},"count":{"type":"integer","description":"How many images, 1 to 4 (default 1)."}},"required":["prompt"]}}}"#
        let call = ToolCallPayload(id: "call_1", name: "generate_image", arguments: ["width": 768, "prompt": "a fox"])
        let params = Self.params(
            messages: [
                ChatMessagePayload(role: .user, content: "draw a fox"),
                ChatMessagePayload(role: .assistant, content: "", reasoningContent: "A fox.", toolCalls: [call]),
                ChatMessagePayload(role: .tool, content: "done", toolCallId: "call_1"),
            ],
            tools: [schema], sampling: ChatSampling(temperature: 0.6), cacheKey: "c:k")
        let text = String(decoding: try WorkerCommand.chat(params).encodedLine(id: "1"), as: UTF8.self)
        #expect(text.contains(#""tools":["# + written + "]"))
        // The rest in PROTOCOL's order. Arguments come from a decoded event, so they have no order of their own;
        // they go out sorted, the same every time.
        #expect(
            text == #"{"v":1,"id":"1","cmd":"chat","model":"deepseek-v4-qwen3.5-9b","messages":[{"role":"user","content":"draw a fox"},"#
                + #"{"role":"assistant","content":"","reasoning_content":"A fox.","tool_calls":[{"id":"call_1","name":"generate_image","arguments":{"prompt":"a fox","width":768}}]},"#
                + #"{"role":"tool","content":"done","tool_call_id":"call_1"}],"tools":["# + written
                + #"],"think":true,"sampling":{"temperature":0.6},"max_tokens":8192,"context_limit":32768,"cache_key":"c:k"}"# + "\n")
    }

    /// The chat line is written by `JSONValue.jsonData()`: strings escaped as JSON requires (control characters
    /// included, so the line stays one line), whole numbers as integers, the rest in Swift's shortest form.
    @Test func theChatLineWriterEscapesAndRoundTrips() throws {
        let tricky = "quote \" backslash \\ slash / newline \n tab \t return \r nul \u{0} bell \u{7} esc \u{1B} sep \u{2028} fox 🦊 é"
        let value: JSONValue = [
            "s": .string(tricky), "n": [0, -3, 0.1, 1e-7, 2.5e300, 4294967295, 0.95], "b": [true, false], "z": .null,
            "empty": ["object": [:], "array": []],
        ]
        let data = try value.jsonData()
        let text = String(decoding: data, as: UTF8.self)
        #expect(!data.contains(0x0A) && !data.contains(0x0D), "one line")
        #expect(text.contains(#"slash / newline \n tab \t return \r nul \u0000 bell \u0007 esc \u001b sep "#))
        #expect(text.contains(#""n":[0,-3,0.1,1e-07,2.5e+300,4294967295,0.95]"#))
        #expect(text.contains(#""b":[true,false],"z":null,"empty":{"object":{},"array":[]}"#))
        #expect(JSONValue(any: try JSONSerialization.jsonObject(with: data)) == value)
        #expect(throws: EncodingError.self) { try JSONValue.array([.number(.infinity)]).jsonData() }
    }

    @Test func messagesCarryOnlyTheirOwnRolesFields() throws {
        let call = ToolCallPayload(id: "call_1", name: "generate_image", arguments: ["prompt": "a fox"])
        let params = Self.params(messages: [
            ChatMessagePayload(role: .system, content: "", reasoningContent: "no", toolCalls: [call], toolCallId: "no"),
            ChatMessagePayload(role: .user, content: "hi", reasoningContent: "no", toolCalls: [call], toolCallId: "no"),
            ChatMessagePayload(role: .assistant, content: "Sure.", reasoningContent: nil, toolCalls: [], toolCallId: "no"),
            ChatMessagePayload(role: .assistant, content: "", reasoningContent: "Thinking.", toolCalls: [call]),
            ChatMessagePayload(role: .tool, content: "done", reasoningContent: "no", toolCalls: [call], toolCallId: "call_1"),
        ])
        let messages = try #require(try object(WorkerCommand.chat(params).encodedLine(id: "1"))["messages"] as? [[String: Any]])
        #expect(messages.map { Set($0.keys) } == [
            ["role", "content"],
            ["role", "content"],
            ["role", "content"],
            ["role", "content", "reasoning_content", "tool_calls"],
            ["role", "content", "tool_call_id"],
        ])
        #expect(messages.map { $0["role"] as? String } == ["system", "user", "assistant", "assistant", "tool"])
        #expect(messages[0]["content"] as? String == "", "content is always a string, never null")
        #expect(messages[3]["reasoning_content"] as? String == "Thinking.")
        #expect(messages[4]["tool_call_id"] as? String == "call_1")
        let calls = try #require(messages[3]["tool_calls"] as? [[String: Any]])
        #expect(calls.count == 1 && calls[0]["id"] as? String == "call_1" && calls[0]["name"] as? String == "generate_image")
    }

    @Test func samplingUsesProtocolNamesAndNilIsLeftOut() throws {
        let sampling = ChatSampling(temperature: 0.7, topP: 0.95, topK: 20, minP: nil, presencePenalty: 1.5, repetitionPenalty: nil)
        let line = try WorkerCommand.chat(Self.params(messages: [.init(role: .user, content: "hi")], sampling: sampling)).encodedLine(id: "1")
        let text = String(decoding: line, as: UTF8.self)
        #expect(text.contains(#""top_k":20"#) && text.contains(#""temperature":0.7"#) && text.contains(#""think":true"#))
        let json = try object(line)
        let wire = try #require(json["sampling"] as? [String: Any])
        #expect(Set(wire.keys) == ["temperature", "top_p", "top_k", "presence_penalty"])
        #expect(wire["temperature"] as? Double == 0.7 && wire["top_p"] as? Double == 0.95)
        #expect(wire["top_k"] as? Int == 20 && wire["presence_penalty"] as? Double == 1.5)
        #expect(json["tools"] == nil && json["cache_key"] == nil, "nil is left out, which the worker reads as null")
        #expect(json["think"] as? Bool == true)
        let blank = try object(WorkerCommand.chat(Self.params(messages: [.init(role: .user, content: "hi")], cacheKey: " ")).encodedLine(id: "1"))
        #expect(blank["cache_key"] == nil, "a blank key means no reuse; the worker refuses one")
    }

    @Test func loadChatIsTheChatWorkersLoad() throws {
        let command = WorkerCommand.loadChat(ChatLoadParams(model: "phi-3.5-mini"))
        let json = try object(command.encodedLine(id: "2"))
        #expect(Set(json.keys) == ["v", "id", "cmd", "model"])
        #expect(json["cmd"] as? String == "load" && json["model"] as? String == "phi-3.5-mini")
        #expect(command.name == "load" && command.isWork && command.expectsReply)
        #expect(WorkerCommand.chat(Self.params(messages: [.init(role: .user, content: "hi")])).isWork)
    }

    @Test func valuesJSONCantHoldAreRefusedNotCrashed() {
        let call = ToolCallPayload(id: "call_1", name: "generate_image", arguments: ["width": .number(.nan)])
        let params = Self.params(messages: [.init(role: .assistant, content: "", toolCalls: [call])])
        #expect(throws: EncodingError.self) { try WorkerCommand.chat(params).encodedLine(id: "1") }
    }

    @Test func jsonValuesRoundTripThroughFoundation() throws {
        let value: JSONValue = [
            "string": "a\nb", "int": 1024, "negative": -3, "double": 0.5, "true": true, "false": false, "null": .null,
            "array": [1, "two", [false]], "object": ["camelCase": ["snake_case": 4294967295]],
        ]
        #expect(JSONValue(any: value.any) == value)
        let data = try JSONSerialization.data(withJSONObject: value.any, options: [.sortedKeys])
        #expect(JSONValue(any: try JSONSerialization.jsonObject(with: data)) == value)
        let text = String(decoding: data, as: UTF8.self)
        #expect(text.contains(#""int":1024"#) && text.contains("4294967295"), "whole numbers go out as integers")
        #expect(text.contains(#""true":true"#) && text.contains(#""false":false"#), "booleans stay booleans, not 1 and 0")
        #expect(JSONValue(any: NSNumber(value: 1)) == .number(1))
        #expect(JSONValue(any: NSNumber(value: true)) == .bool(true))
    }

    // MARK: Events

    @Test func chatDoneIsTerminalDeltasAreNot() throws {
        let progress = try decode(#"{"v":1,"id":"3","event":"prompt_progress","done":0,"total":412}"#).event
        let delta = try decode(#"{"v":1,"id":"3","event":"chat_delta","channel":"reasoning","text":" The user wants"}"#).event
        let call = try decode(#"{"v":1,"id":"3","event":"tool_call","call_id":"call_1","name":"generate_image","arguments":{"prompt":"a lighthouse"}}"#).event
        let callError = try decode(#"{"v":1,"id":"3","event":"tool_call_error","raw":"<tool_call>oops","reason":"No function provided."}"#).event
        #expect(progress == .promptProgress(done: 0, total: 412))
        #expect(delta == .chatDelta(channel: "reasoning", text: " The user\u{2028}wants"))
        #expect(call == .toolCall(callId: "call_1", name: "generate_image", arguments: ["prompt": "a lighthouse"]))
        #expect(callError == .toolCallError(raw: "<tool_call>oops", reason: "No function provided."))
        for event in [progress, delta, call, callError] {
            #expect(!event.isTerminal, "\(event) is not terminal")
        }

        let done = try decode(
            #"{"v":1,"id":"3","event":"chat_done","finish_reason":"tool_calls","prompt_tokens":412,"generation_tokens":187,"prompt_tps":310.5,"generation_tps":21.4,"peak_memory":5.6}"#
        ).event
        #expect(
            done
                == .chatDone(
                    ChatDone(
                        finishReason: "tool_calls", promptTokens: 412, generationTokens: 187, promptTps: 310.5,
                        generationTps: 21.4, peakMemory: 5.6)))
        #expect(done.isTerminal)
        let unmeasured = try decode(
            #"{"v":1,"id":"3","event":"chat_done","finish_reason":"cancelled","prompt_tokens":0,"generation_tokens":0,"prompt_tps":null,"generation_tps":null,"peak_memory":null}"#
        ).event
        #expect(unmeasured == .chatDone(ChatDone(finishReason: "cancelled", promptTokens: 0, generationTokens: 0)))

        // A chat line the app can't read still says whether it ended the request.
        func salvage(_ text: String) -> EventLine.Salvage? { EventLine.Salvage.of(Data(text.utf8)) }
        for name in ["prompt_progress", "chat_delta", "tool_call", "tool_call_error"] {
            #expect(salvage(#"{"v":1,"id":"3","event":"\#(name)","text":5}"#)?.isTerminal == false, "\(name)")
        }
        #expect(salvage(#"{"v":1,"id":"3","event":"chat_done","finish_reason":5}"#)?.isTerminal == true)
        #expect(throws: (any Error).self) {
            try decode(#"{"v":1,"id":"3","event":"tool_call","call_id":"call_1","name":"generate_image","arguments":"a fox"}"#)
        }
    }

    @Test func errorCarriesContextCounts() throws {
        let full = try decode(
            #"{"v":1,"id":"3","event":"error","code":"context_full","message":"This chat is longer than the model's context (33012 of 32768 tokens).","prompt_tokens":33012,"limit":32768}"#
        )
        guard case .error(let failure) = full.event else { Issue.record("not an error: \(full)"); return }
        #expect(failure.code == "context_full" && failure.promptTokens == 33012 && failure.limit == 32768)
        #expect(failure.message == "This chat is longer than the model's context (33012 of 32768 tokens).")

        let plain = try decode(#"{"v":1,"id":"4","event":"error","code":"too_big","message":"Too big."}"#)
        #expect(plain.event == .error(WorkerFailure(code: "too_big", message: "Too big.")))
    }

    @Test func readyWithoutFamiliesDecodes() throws {
        let chat = try decode(
            #"{"v":1,"id":"1","event":"ready","protocol":1,"pid":4243,"role":"chat","engine":"mlxlm","mlx":"0.32.5","mlx_lm":"0.32.2","python":"3.13.18","chip":"Apple M5","ram_gb":16,"gpu_working_set_gb":12.7,"models_dir":"/Users/me/.config/qwartz/models"}"#
        )
        guard case .ready(let info) = chat.event else { Issue.record("not ready: \(chat)"); return }
        #expect(info.role == "chat" && info.families == nil && info.engine == "mlxlm")
        #expect(info.mlxLm == "0.32.2" && info.mlx == "0.32.5" && info.mflux == nil)
        #expect(info.pid == 4243 && info.gpuWorkingSetGb == 12.7 && info.modelsDir == "/Users/me/.config/qwartz/models")

        let image = try decode(
            #"{"v":1,"id":"1","event":"ready","protocol":1,"pid":4242,"role":"image","families":["qwen21","z_image"],"engine":"mflux","mflux":"0.24.0","mlx":"0.32.5","python":"3.13.18","chip":"Apple M5","ram_gb":16,"gpu_working_set_gb":12.7,"models_dir":null}"#
        )
        guard case .ready(let imageInfo) = image.event else { Issue.record("not ready: \(image)"); return }
        #expect(imageInfo.role == "image" && imageInfo.families == ["qwen21", "z_image"] && imageInfo.mlxLm == nil)
    }

    @Test func chatLoadedCarriesTheContextLimit() throws {
        let loaded = try decode(
            #"{"v":1,"id":"2","event":"loaded","model":"deepseek-v4-qwen3.5-9b","checkpoint":"/Users/me/.config/qwartz/models/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit","bits":4,"lazy":false,"context_limit":32768}"#
        )
        #expect(
            loaded.event
                == .loaded(
                    LoadedInfo(
                        model: "deepseek-v4-qwen3.5-9b",
                        checkpoint: "/Users/me/.config/qwartz/models/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit", bits: 4,
                        lazy: false, contextLimit: 32768)))
        let image = try decode(#"{"v":1,"id":"4","event":"loaded","model":"z-image-turbo","checkpoint":"org/z","bits":4,"lazy":true}"#)
        guard case .loaded(let info) = image.event else { Issue.record("not loaded"); return }
        #expect(info.contextLimit == nil)
    }

    @Test func imageModelsCarryTheirMemoryFigures() throws {
        let line = #"{"v":1,"id":"2","event":"models","models":[{"key":"z-image-turbo","family":"z_image","label":"Z-Image Turbo","default_steps":9,"min_steps":1,"guidance":false,"guidance_range":null,"modes":["img2img","txt2img"],"size_multiple":16,"min_size":128,"max_size":2048,"max_references":0,"rgba":false,"checkpoints":[],"custom":false,"base":null,"resident_gb":2.3,"peak_gb":6.6},{"key":"mystery","family":"z_image","label":"M","default_steps":9,"min_steps":1,"guidance":false,"guidance_range":null,"modes":[],"size_multiple":16,"min_size":128,"max_size":2048,"max_references":0,"rgba":false,"checkpoints":[],"resident_gb":null,"peak_gb":null}],"unusable":[]}"#
        guard case .models(let models, _) = try decode(line).event, models.count == 2 else { Issue.record("not models"); return }
        #expect(models[0].residentGb == 2.3 && models[0].peakGb == 6.6)
        #expect(models[1].residentGb == nil && models[1].peakGb == nil)
    }
}
