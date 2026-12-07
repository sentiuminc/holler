import Foundation
import os

/// A loaded Holler model. Thread-safe: all inference is serialized through
/// an internal actor, and `configuration` is guarded by a lock.
public final class HollerModel: Sendable {
    private let actor: InferenceActor
    private let configurationLock: OSAllocatedUnfairLock<HollerConfiguration>

    /// Settings applied to every new `stream()`, `synthesize()` and `makeSession()` call.
    /// Changing it does not affect generations that are already running.
    public var configuration: HollerConfiguration {
        get { configurationLock.withLock { $0 } }
        set { configurationLock.withLock { $0 = newValue } }
    }

    private init(actor: InferenceActor, configuration: HollerConfiguration) {
        self.actor = actor
        self.configurationLock = OSAllocatedUnfairLock(initialState: configuration)
    }

    /// Load a Holler model from a Hugging Face repo or a local directory.
    ///
    /// - Parameter repo: `sentiuminc/holler-0.6b` (bf16, default),
    ///   `sentiuminc/holler-0.6b-6bit`, or a path to a local checkpoint.
    public static func load(
        repo: String = "sentiuminc/holler-0.6b",
        configuration: HollerConfiguration = HollerConfiguration()
    ) async throws -> HollerModel {
        let actor = InferenceActor()
        try await actor.loadModel(repo: repo)
        return HollerModel(actor: actor, configuration: configuration)
    }

    public var voices: [String] {
        get async { await actor.voices }
    }

    public var isLoaded: Bool {
        get async { await actor.isLoaded }
    }

    public var sampleRate: Int {
        get async { await actor.sampleRate }
    }

    /// Stream audio for one piece of text, with leading silence trimmed and
    /// failed generations retried.
    ///
    /// Retry strategy: the first attempt streams chunks directly to the caller
    /// for low time-to-first-audio. If it produces no speech at all, later
    /// attempts collect their chunks first, so audio from a failed attempt is
    /// never yielded.
    public func stream(
        _ text: String,
        voice: String
    ) -> AsyncThrowingStream<HollerAudioChunk, Error> {
        let config = self.configuration
        let actor = self.actor
        let wordCount = text.split(separator: " ").count

        return AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let voices = await actor.voices
                    if !voices.isEmpty, !voices.contains(voice) {
                        throw HollerError.invalidVoice(voice, available: voices)
                    }

                    let sampleRate = await actor.sampleRate
                    let retry = RetryController(config: config)

                    // First attempt: stream chunks straight through.
                    var streamedSamples = 0
                    let aborted = try await actor.generateStreamProcessed(
                        text: text,
                        voice: voice,
                        config: config,
                        temperature: config.temperature,
                        cacheState: nil,
                        resetDecoder: true
                    ) { chunk in
                        streamedSamples += chunk.samples.count
                        continuation.yield(chunk)
                    }

                    // Finished normally, or aborted after audio was already
                    // yielded (we can't take it back): done.
                    if !aborted || streamedSamples > 0 {
                        continuation.finish()
                        return
                    }

                    guard config.maxRetries > 0 else {
                        continuation.finish(throwing: HollerError.allRetriesFailed(attempts: 1))
                        return
                    }

                    // Retries: collect chunks, only yield a successful attempt.
                    var attempt = 1
                    while true {
                        try Task.checkCancellation()
                        let temp = retry.temperature(forAttempt: attempt, baseTemperature: config.temperature)
                        var collected: [HollerAudioChunk] = []
                        _ = try await actor.generateStreamProcessed(
                            text: text,
                            voice: voice,
                            config: config,
                            temperature: temp,
                            cacheState: nil,
                            resetDecoder: true
                        ) { chunk in
                            collected.append(chunk)
                        }

                        let totalSamples = collected.reduce(0) { $0 + $1.samples.count }
                        let decision = retry.evaluate(
                            attempt: attempt,
                            baseTemperature: config.temperature,
                            totalSamples: totalSamples,
                            sampleRate: sampleRate,
                            wordCount: wordCount
                        )

                        switch decision {
                        case .accept:
                            for chunk in collected { continuation.yield(chunk) }
                            continuation.finish()
                            return
                        case .retry:
                            attempt += 1
                        case .giveUp:
                            if collected.isEmpty {
                                continuation.finish(throwing: HollerError.allRetriesFailed(attempts: attempt + 1))
                            } else {
                                for chunk in collected { continuation.yield(chunk) }
                                continuation.finish()
                            }
                            return
                        }
                    }
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// Create a speech session for LLM integration.
    /// Feed text with `session.feed()`, consume audio from `session.audio`.
    /// The talker KV cache carries over between sentences for natural prosody.
    public func makeSession(voice: String) -> SpeechSession {
        SpeechSession(actor: actor, voice: voice, configuration: configuration)
    }

    /// Synthesize complete audio (collects all streamed chunks).
    public func synthesize(_ text: String, voice: String) async throws -> HollerAudio {
        var allSamples: [Float] = []
        let sr = await actor.sampleRate

        for try await chunk in stream(text, voice: voice) {
            allSamples.append(contentsOf: chunk.samples)
        }

        return HollerAudio(samples: allSamples, sampleRate: sr)
    }

    /// Release the model and its GPU memory.
    public func unload() async {
        await actor.unloadModel()
    }
}
