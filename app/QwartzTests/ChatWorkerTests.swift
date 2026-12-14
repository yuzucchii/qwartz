import Darwin
import Foundation
import Testing

@testable import Qwartz

/// `WorkerClient` with the chat role, against a real chat worker process running the fake chat engine
/// (`--role chat --engine fake`, docs/PROTOCOL.md "Fake chat engine"): no weights, and the models folder holds
/// stand-in folders only.
@Suite(.timeLimit(.minutes(2)))
struct ChatWorkerTests {
    private static let big = TestSupport.ChatFolder.big
    private static let small = TestSupport.ChatFolder.small

    /// A chat worker on a temporary models folder holding the big built-in (thinking and tools).
    private func started(stepDelay: Double = 0.005) async throws -> (WorkerClient, URL) {
        let models = try TestSupport.temporaryDirectory()
        let folder = try TestSupport.makeChatModelFolder(in: models, key: Self.big)
        let client = WorkerClient(configuration: TestSupport.fakeChatConfiguration(models: models, stepDelay: stepDelay))
        try await client.start()
        return (client, folder)
    }

    @discardableResult
    private func load(_ client: WorkerClient, _ key: String = big) async throws -> LoadedInfo {
        let reply = try await client.request(.loadChat(ChatLoadParams(model: key)))
        guard case .loaded(let info) = reply else { throw WorkerError.unexpectedReply("\(reply)") }
        return info
    }

    private func chat(
        _ messages: [ChatMessagePayload], tools: [JSONValue]? = nil, think: Bool = false, model: String = big,
        contextLimit: Int = 4096
    ) -> WorkerCommand {
        .chat(
            ChatParams(
                model: model, messages: messages, tools: tools, think: think, sampling: nil, maxTokens: 512,
                contextLimit: contextLimit, cacheKey: "test-chat:\(model)"))
    }

    /// Every event of a request, in order, the terminal one included.
    private func events(of job: WorkerJob) async throws -> [WorkerEvent] {
        var all: [WorkerEvent] = []
        for try await event in job.events { all.append(event) }
        return all
    }

    private func text(_ events: [WorkerEvent], channel wanted: String) -> String {
        events.compactMap { event -> String? in
            guard case .chatDelta(let channel, let text) = event, channel == wanted else { return nil }
            return text
        }.joined()
    }

    private func done(_ events: [WorkerEvent]) -> ChatDone? {
        guard case .chatDone(let done) = events.last else { return nil }
        return done
    }

    private static let tool: JSONValue = [
        "type": "function",
        "function": [
            "name": "generate_image",
            "description": "Make an image on the user's Mac.",
            "parameters": [
                "type": "object", "properties": ["prompt": ["type": "string"]], "required": ["prompt"],
                "additionalProperties": false,
            ],
        ],
    ]

    @Test func startsAndReportsRole() async throws {
        let models = try TestSupport.temporaryDirectory()
        let recording = try TestSupport.makeRecordingWorker()
        var configuration = TestSupport.fakeChatConfiguration(models: models, stepDelay: 0.005)
        configuration.workerDirectory = recording.directory
        let client = WorkerClient(configuration: configuration)
        let ready = try await client.start()
        #expect(ready.role == "chat" && ready.families == nil && ready.engine == "fake")
        #expect(ready.mflux == nil && ready.mlx == nil && ready.mlxLm == nil)
        #expect(ready.modelsDir == models.path && ready.gpuWorkingSetGb == 12.7)
        #expect(await client.state == .idle)
        guard case .stats(let stats) = try await client.request(.stats) else { Issue.record("no stats"); return }
        #expect(stats.model == nil && stats.checkpoint == nil)
        let pid = try #require(await client.pid)
        await client.stop()
        #expect(await client.state == .stopped)
        #expect(kill(pid, 0) != 0, "the chat worker process is gone")
        let launches = recording.launches()
        #expect(launches.count == 1)
        #expect(launches.first?.hasPrefix("-m qwartz --role chat --engine fake --fake-step-delay 0.005 --models-dir ") == true)
        #expect(launches.first?.contains(models.path) == true)
    }

    @Test func loadChatThenStream() async throws {
        let (client, folder) = try await started()
        defer { Task { await client.stop() } }
        let info = try await load(client)
        #expect(info.model == Self.big && info.checkpoint == folder.path && info.bits == 4 && !info.lazy)
        #expect(info.contextLimit == 32768)
        #expect(await client.state == .idle)

        let job = try await client.send(chat([ChatMessagePayload(role: .user, content: "hello there")], think: true))
        #expect(await client.state == .busy)
        let all = try await events(of: job)
        #expect(Array(all.prefix(2)) == [.promptProgress(done: 1, total: 2), .promptProgress(done: 2, total: 2)])
        #expect(text(all, channel: "reasoning") == "Thinking about it.")
        #expect(text(all, channel: "answer") == "You said: hello there")
        let channels = all.compactMap { event -> String? in
            if case .chatDelta(let channel, _) = event { return channel }
            return nil
        }
        #expect(channels == ["reasoning", "reasoning", "reasoning", "answer", "answer", "answer", "answer"], "deltas in order")
        let finished = try #require(done(all))
        #expect(finished.finishReason == "stop" && finished.promptTokens == 2 && finished.generationTokens == 7)
        #expect(finished.peakMemory == 6.1)
        #expect(await client.state == .idle)
    }

    @Test func toolCallRoundTrip() async throws {
        let (client, _) = try await started()
        defer { Task { await client.stop() } }
        try await load(client)
        let user = ChatMessagePayload(role: .user, content: "draw a lighthouse at dusk")
        let first = try await events(of: client.send(chat([user], tools: [Self.tool], think: true)))
        let calls = first.compactMap { event -> ToolCallPayload? in
            guard case .toolCall(let id, let name, let arguments) = event else { return nil }
            return ToolCallPayload(id: id, name: name, arguments: arguments)
        }
        #expect(calls == [ToolCallPayload(id: "call_1", name: "generate_image", arguments: ["prompt": "draw a lighthouse at dusk"])])
        #expect(done(first)?.finishReason == "tool_calls")
        #expect(text(first, channel: "answer").isEmpty)

        // The tool loop sends the whole transcript back, ending with the assistant turn and the tool's result.
        let result = #"{"ok":true,"model":"z-image-turbo","images":[{"file":"lighthouse.png"}],"seconds":6.1}"#
        let transcript = [
            ChatMessagePayload(role: .system, content: "You are running locally in Qwartz."),
            user,
            ChatMessagePayload(
                role: .assistant, content: "", reasoningContent: text(first, channel: "reasoning"), toolCalls: calls),
            ChatMessagePayload(role: .tool, content: result, toolCallId: "call_1"),
        ]
        let second = try await events(of: client.send(chat(transcript, tools: [Self.tool], think: true)))
        #expect(text(second, channel: "answer") == "Here is what I made: \(result.prefix(60))")
        #expect(!second.contains { if case .toolCall = $0 { true } else { false } }, "a tool result never triggers another call")
        #expect(done(second)?.finishReason == "stop")

        // A call that doesn't parse.
        let bad = try await events(of: client.send(chat([ChatMessagePayload(role: .user, content: "badcall now")], tools: [Self.tool])))
        #expect(bad.contains(.toolCallError(raw: "<tool_call>oops", reason: "No function provided.")))
        #expect(done(bad)?.finishReason == "tool_calls")

        // Call ids count on through the worker session.
        let again = try await events(of: client.send(chat([ChatMessagePayload(role: .user, content: "an image of a fox")], tools: [Self.tool])))
        #expect(again.contains { if case .toolCall("call_2", _, _) = $0 { true } else { false } })
    }

    /// The app writes the chat line itself (`JSONValue.jsonData()`): the worker's Python reads every escape back, in
    /// a message and in a tool schema, and its tool call brings the text back unchanged.
    @Test func escapedTextSurvivesTheWorker() async throws {
        let (client, _) = try await started()
        defer { Task { await client.stop() } }
        try await load(client)
        let tricky = "quote \" backslash \\ slash / newline \n tab \t nul \u{0} esc \u{1B} sep \u{2028} fox 🦊 é"
        let echo = try await events(of: client.send(chat([ChatMessagePayload(role: .user, content: tricky)])))
        #expect(text(echo, channel: "answer") == "You said: \(tricky)")
        #expect(done(echo)?.finishReason == "stop")

        let tool: JSONValue = [
            "type": "function", "function": ["name": "generate_image", "description": .string(tricky), "parameters": ["type": "object"]],
        ]
        let drawn = try await events(of: client.send(chat([ChatMessagePayload(role: .user, content: "draw " + tricky)], tools: [tool])))
        #expect(drawn.contains(.toolCall(callId: "call_1", name: "generate_image", arguments: ["prompt": .string("draw " + tricky)])))
    }

    @Test func cancelEndsWithCancelled() async throws {
        let (client, _) = try await started(stepDelay: 0.2)
        defer { Task { await client.stop() } }
        try await load(client)
        let job = try await client.send(chat([ChatMessagePayload(role: .user, content: "one two three four five six")]))
        var all: [WorkerEvent] = []
        var cancelled = false
        for try await event in job.events {
            if case .chatDelta = event, !cancelled {
                cancelled = true
                await client.cancelActiveWork()
            }
            all.append(event)
        }
        let finished = try #require(done(all), "a cancelled chat still ends with chat_done")
        #expect(finished.finishReason == "cancelled")
        #expect(finished.generationTokens < 8, "the reply stopped early")
        #expect(await client.state == .idle)

        // The model stays loaded.
        let next = try await events(of: client.send(chat([ChatMessagePayload(role: .user, content: "hi")])))
        #expect(done(next)?.finishReason == "stop" && text(next, channel: "answer") == "You said: hi")
    }

    @Test func chatErrorsCarryTheirCodesAndCounts() async throws {
        let (client, _) = try await started()
        defer { Task { await client.stop() } }
        await #expect(throws: WorkerError.failed(WorkerFailure(code: "not_loaded", message: "No chat model is loaded; send load first."))) {
            try await client.request(chat([ChatMessagePayload(role: .user, content: "hi")]))
        }
        do {
            try await load(client, Self.small)
            Issue.record("Phi isn't installed in this models folder")
        } catch WorkerError.failed(let failure) {
            #expect(failure.code == "model_missing")
        }
        try await load(client)
        let long = Array(repeating: "word", count: 300).joined(separator: " ")
        do {
            _ = try await client.request(chat([ChatMessagePayload(role: .user, content: long)], contextLimit: 256))
            Issue.record("a prompt over the context limit should fail")
        } catch WorkerError.failed(let failure) {
            #expect(failure.code == "context_full" && failure.promptTokens == 300 && failure.limit == 256)
        }
        #expect(await client.state == .idle)
    }

    @Test func eachWorkerRefusesTheOthersCommands() async throws {
        let (chatClient, _) = try await started()
        defer { Task { await chatClient.stop() } }
        do {
            _ = try await chatClient.request(.models)
            Issue.record("the chat worker has no models command")
        } catch WorkerError.failed(let failure) {
            #expect(failure.code == "unknown_command")
        }

        let image = WorkerClient(configuration: TestSupport.fakeConfiguration())
        try await image.start()
        defer { Task { await image.stop() } }
        #expect(await image.ready?.role == "image" && image.configuration.role == .image)
        do {
            _ = try await image.request(chat([ChatMessagePayload(role: .user, content: "hi")]))
            Issue.record("the image worker has no chat command")
        } catch WorkerError.failed(let failure) {
            #expect(failure.code == "unknown_command")
        }
        #expect(await image.state == .idle, "the refused work command doesn't leave the client busy")
    }

    @Test func imageAndChatWorkersRunSideBySide() async throws {
        let output = try TestSupport.temporaryDirectory()
        let image = WorkerClient(configuration: TestSupport.fakeConfiguration(stepDelay: 0.05))
        let models = try TestSupport.temporaryDirectory()
        try TestSupport.makeChatModelFolder(in: models, key: Self.big)
        let chatClient = WorkerClient(configuration: TestSupport.fakeChatConfiguration(models: models, stepDelay: 0.05))
        defer {
            Task {
                await image.stop()
                await chatClient.stop()
            }
        }
        async let imageReady = image.start()
        async let chatReady = chatClient.start()
        let (imageInfo, chatInfo) = try await (imageReady, chatReady)
        #expect(imageInfo.role == "image" && chatInfo.role == "chat" && imageInfo.pid != chatInfo.pid)

        guard case .loaded = try await image.request(.load(LoadParams(model: "z-image-turbo", lowRam: true))) else {
            Issue.record("the image model didn't load")
            return
        }
        try await load(chatClient)
        let imageJob = try await image.send(.generate(TestSupport.generate(into: output, steps: 30)))
        let chatJob = try await chatClient.send(chat([ChatMessagePayload(role: .user, content: "tell me a long story please")]))
        do {
            var killed = false
            for try await event in chatJob.events {
                if case .chatDelta = event, !killed {
                    killed = true
                    await chatClient.sendSignal(SIGKILL)
                }
            }
            Issue.record("the chat should fail when its worker dies")
        } catch WorkerError.exited(let exit) {
            #expect(exit.signaled && exit.status == SIGKILL)
        }
        guard case .crashed = await chatClient.state else { Issue.record("the chat worker should be crashed"); return }

        // The image worker carries on with its job, and stays usable.
        var steps = 0
        var finished: JobDone?
        for try await event in imageJob.events {
            switch event {
            case .progress: steps += 1
            case .done(let done): finished = done
            default: break
            }
        }
        #expect(steps == 30)
        #expect(finished.map { FileManager.default.fileExists(atPath: $0.path) } == true)
        #expect(await image.state == .idle)
        guard case .stats = try await image.request(.stats) else { Issue.record("the image worker should still answer"); return }
    }
}
