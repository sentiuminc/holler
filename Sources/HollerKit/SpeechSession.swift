import Foundation
import MLXAudioTTS
import os

/// Streaming text-to-speech session for LLM output: feed text as it arrives,
/// get audio back sentence by sentence, with the talker KV cache carried over
/// between sentences for continuous prosody.
///
/// ```swift
/// let session = model.makeSession(voice: "kit")
///
/// let playback = Task {
///     for try await chunk in session.audio {
///         player.scheduleBuffer(chunk.samples)
///     }
/// }
///
/// for await token in llmStream {
///     session.feed(token)
/// }
/// await session.finish()
/// try await playback.value
/// ```
///
/// Thread-safe: `feed`, `finish` and `cancel` can be called from any task.
/// Generation runs on a single background task that owns the KV cache.
public final class SpeechSession: Sendable {
    private struct State: Sendable {
        var buffer = SentenceBuffer()
        var cancelled = false
        var finished = false
        var generationStartDate: Date?
    }

    private let state: OSAllocatedUnfairLock<State>
    private let config: HollerConfiguration
    private let sentenceContinuation: AsyncStream<String>.Continuation
    private let audioContinuation: AsyncThrowingStream<HollerAudioChunk, Error>.Continuation
    private let generationTask: Task<Void, Never>

    /// Audio output. Yields chunks as sentences are synthesized and finishes
    /// after `finish()` once all queued text has been spoken.
    public let audio: AsyncThrowingStream<HollerAudioChunk, Error>

    /// When the first sentence started generating.
    public var generationStartDate: Date? {
        state.withLock { $0.generationStartDate }
    }

    init(actor: InferenceActor, voice: String, configuration: HollerConfiguration) {
        let (audioStream, audioContinuation) = AsyncThrowingStream<HollerAudioChunk, Error>.makeStream()
        let (sentenceStream, sentenceContinuation) = AsyncStream<String>.makeStream()
        self.audio = audioStream
        self.audioContinuation = audioContinuation
        self.sentenceContinuation = sentenceContinuation
        self.config = configuration

        let state = OSAllocatedUnfairLock(initialState: State())
        self.state = state
        let isCancelled: @Sendable () -> Bool = { state.withLock { $0.cancelled } }

        self.generationTask = Task {
            var synthesizer = SentenceSynthesizer(
                actor: actor,
                voice: voice,
                config: configuration,
                output: audioContinuation,
                isCancelled: isCancelled
            )
            for await sentence in sentenceStream {
                guard !isCancelled() else { break }
                state.withLock { s in
                    if s.generationStartDate == nil { s.generationStartDate = Date() }
                }
                await synthesizer.synthesize(sentence)
            }
            if !isCancelled() {
                audioContinuation.finish()
            }
        }
    }

    deinit {
        // Let the generation task drain and exit if the session is dropped
        // without calling finish() or cancel().
        sentenceContinuation.finish()
    }

    /// Feed text (any chunk size: characters, words, LLM tokens). Complete
    /// sentences are queued for generation immediately; returns without waiting.
    public func feed(_ text: String) {
        let sentences: [String]? = state.withLock { s in
            guard !s.cancelled, !s.finished else { return nil }
            let sentences = s.buffer.append(text)
            // Yield under the lock so sentence order matches feed order.
            for sentence in sentences { sentenceContinuation.yield(sentence) }
            return sentences
        }
        guard let sentences else {
            config.log?("[session] feed after finish/cancel (dropped): \"\(text)\"")
            return
        }
        for sentence in sentences {
            config.log?("[session] sentence ready: \"\(sentence)\"")
        }
    }

    /// Signal that no more text will arrive. Flushes any buffered partial
    /// sentence and waits until all audio has been generated.
    public func finish() async {
        let remainder: String?? = state.withLock { s in
            guard !s.cancelled, !s.finished else { return .none }
            s.finished = true
            let remaining = s.buffer.flush()
            if let remaining { sentenceContinuation.yield(remaining) }
            sentenceContinuation.finish()
            return .some(remaining)
        }
        guard let remainder else { return }
        if let remainder { config.log?("[session] flush remainder: \"\(remainder)\"") }
        await generationTask.value
        config.log?("[session] finished")
    }

    /// Stop immediately: discard buffered text, stop generation, and finish
    /// the audio stream.
    public func cancel() {
        state.withLock { s in
            s.cancelled = true
            s.buffer = SentenceBuffer()
        }
        sentenceContinuation.finish()
        generationTask.cancel()
        audioContinuation.finish()
    }
}

/// Per-sentence generation with KV cache carryover and retries.
/// Owned by the session's generation task, so its mutable state is never shared.
private struct SentenceSynthesizer {
    let actor: InferenceActor
    let voice: String
    let config: HollerConfiguration
    let output: AsyncThrowingStream<HollerAudioChunk, Error>.Continuation
    let isCancelled: @Sendable () -> Bool

    private var cacheState = Qwen3TTSModel.TalkerCacheState()
    private var isFirstSentence = true

    init(
        actor: InferenceActor,
        voice: String,
        config: HollerConfiguration,
        output: AsyncThrowingStream<HollerAudioChunk, Error>.Continuation,
        isCancelled: @escaping @Sendable () -> Bool
    ) {
        self.actor = actor
        self.voice = voice
        self.config = config
        self.output = output
        self.isCancelled = isCancelled
    }

    /// Retry semantics (same as the Python server):
    /// - First attempt uses the carried-over cache and decoder state.
    /// - Retries use a fresh cache and decoder with a higher temperature.
    /// - A first attempt with no speech poisons the cache, so it is reset.
    mutating func synthesize(_ text: String) async {
        let resetDecoder = isFirstSentence
        let wordCount = text.split(separator: " ").count
        let retry = RetryController(config: config)
        var attempt = 0

        config.log?("[session] synthesize: \"\(text)\" (firstSentence=\(isFirstSentence))")

        while !isCancelled() {
            let temp = retry.temperature(forAttempt: attempt, baseTemperature: config.temperature)
            let useCache: Qwen3TTSModel.TalkerCacheState? = attempt == 0 ? cacheState : nil
            let useReset = attempt == 0 ? resetDecoder : true

            if attempt > 0 {
                config.log?("[session] retry \(attempt)/\(config.maxRetries) temp=\(String(format: "%.1f", temp)) (fresh cache+decoder)")
            }

            do {
                var totalSamples = 0
                let output = self.output
                let isCancelled = self.isCancelled
                let aborted = try await actor.generateStreamProcessed(
                    text: text,
                    voice: voice,
                    config: config,
                    temperature: temp,
                    cacheState: useCache,
                    resetDecoder: useReset
                ) { chunk in
                    guard !isCancelled() else { return }
                    totalSamples += chunk.samples.count
                    output.yield(chunk)
                }

                if isCancelled() { return }

                if !aborted || totalSamples > 0 {
                    // Completed, or stopped on trailing silence after speech
                    // was already streamed (it can't be taken back).
                    config.log?("[session] done: \(totalSamples) samples, aborted=\(aborted)")
                    isFirstSentence = false
                    return
                }

                // No speech at all: the carried-over cache is poisoned.
                if attempt == 0 {
                    config.log?("[session] first attempt produced no speech, resetting cache")
                    cacheState = Qwen3TTSModel.TalkerCacheState()
                }

                let decision = retry.evaluate(
                    attempt: attempt,
                    baseTemperature: config.temperature,
                    totalSamples: totalSamples,
                    sampleRate: await actor.sampleRate,
                    wordCount: wordCount
                )
                config.log?("[session] retry decision: \(decision) (attempt=\(attempt))")

                switch decision {
                case .accept:
                    isFirstSentence = false
                    return
                case .retry:
                    attempt += 1
                case .giveUp:
                    config.log?("[session] all retries failed for: \"\(text)\"")
                    isFirstSentence = true
                    return
                }
            } catch {
                config.log?("[session] error: \(error)")
                if !isCancelled() {
                    output.finish(throwing: error)
                }
                return
            }
        }
    }
}
