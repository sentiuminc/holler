import Foundation
import Testing
@testable import HollerKit

/// The streaming pipeline is pure logic over sample buffers, so it can be
/// tested without loading a model.
@Suite("StreamingPipeline")
struct StreamingPipelineTests {

    let sampleRate = 24000
    /// One streaming chunk: 3 codec tokens at 12.5 Hz = 240 ms.
    let chunkSize = 5760

    /// Config with the AGC off, so tests see the raw samples.
    func rawConfig() -> HollerConfiguration {
        var config = HollerConfiguration()
        config.targetLUFS = nil
        return config
    }

    func silence(_ count: Int) -> [Float] { [Float](repeating: 0, count: count) }

    func tone(_ count: Int, amplitude: Float = 0.3) -> [Float] {
        (0..<count).map { amplitude * sinf(2 * .pi * 220 * Float($0) / Float(sampleRate)) }
    }

    // MARK: - Before speech

    @Test("Leading silent chunks are dropped")
    func leadingSilenceDropped() {
        var pipeline = StreamingPipeline(config: rawConfig(), sampleRate: sampleRate)
        #expect(pipeline.processChunk(silence(chunkSize)).isEmpty)
        #expect(pipeline.processChunk(silence(chunkSize)).isEmpty)
        #expect(!pipeline.aborted)
        #expect(pipeline.totalSamplesYielded == 0)
    }

    @Test("First speech chunk is trimmed to the onset minus 150 ms pre-roll")
    func onsetTrim() {
        var pipeline = StreamingPipeline(config: rawConfig(), sampleRate: sampleRate)
        // 200 ms of silence, then 40 ms of speech
        let chunk = silence(4800) + tone(960)
        let out = pipeline.processChunk(chunk)
        #expect(out.count == 1)
        // Speech starts at sample 4800; 150 ms pre-roll = 3600 samples, so output
        // starts near sample 1200 (onset detection works in 10 ms windows).
        let start = chunk.count - out[0].count
        #expect((720...1200).contains(start))
        #expect(pipeline.totalSamplesYielded == out[0].count)
    }

    @Test("Aborts when no speech arrives within silentAbortTokens")
    func preSpeechAbort() {
        // 16 tokens / 3 tokens per chunk = 5 chunks
        var pipeline = StreamingPipeline(config: rawConfig(), sampleRate: sampleRate)
        for _ in 0..<4 { _ = pipeline.processChunk(silence(chunkSize)) }
        #expect(!pipeline.aborted)
        _ = pipeline.processChunk(silence(chunkSize))
        #expect(pipeline.aborted)
        #expect(pipeline.processChunk(tone(chunkSize)).isEmpty, "nothing is yielded after an abort")
    }

    // MARK: - After speech

    @Test("A pause inside speech is held back, then released when speech resumes")
    func midSpeechPauseKept() {
        var pipeline = StreamingPipeline(config: rawConfig(), sampleRate: sampleRate)
        _ = pipeline.processChunk(tone(chunkSize))
        #expect(pipeline.processChunk(silence(chunkSize)).isEmpty)
        let out = pipeline.processChunk(tone(chunkSize))
        #expect(out.count == 2)
        #expect(out[0] == silence(chunkSize))
        #expect(out[1].count == chunkSize)
    }

    @Test("Trailing silence ends the generation and is discarded")
    func trailingSilenceAbort() {
        var pipeline = StreamingPipeline(config: rawConfig(), sampleRate: sampleRate)
        _ = pipeline.processChunk(tone(chunkSize))
        let yieldedBefore = pipeline.totalSamplesYielded
        for _ in 0..<5 {
            #expect(pipeline.processChunk(silence(chunkSize)).isEmpty)
        }
        #expect(pipeline.aborted)
        #expect(pipeline.totalSamplesYielded == yieldedBefore)
    }

    @Test("Carryover sentences start with a 150–250 ms pause instead of the model's own silence")
    func carryoverPause() {
        var pipeline = StreamingPipeline(config: rawConfig(), sampleRate: sampleRate, isCarryover: true)
        #expect(pipeline.processChunk(silence(chunkSize)).isEmpty)
        let out = pipeline.processChunk(tone(chunkSize))
        #expect(out.count == 2)
        #expect((3600...6000).contains(out[0].count))
        #expect(out[0].allSatisfy { $0 == 0 })
    }

    // MARK: - Loudness

    @Test("AGC raises quiet speech and never exceeds the 0.9 peak ceiling")
    func agcGainAndCeiling() {
        var config = HollerConfiguration()
        config.targetLUFS = -20
        var pipeline = StreamingPipeline(config: config, sampleRate: sampleRate)

        let quiet = tone(chunkSize, amplitude: 0.02)
        let inputRMS = rms(quiet)
        var outputs: [[Float]] = []
        for _ in 0..<10 { outputs += pipeline.processChunk(quiet) }

        #expect(rms(outputs.last!) > inputRMS * 2, "quiet speech should be boosted")

        let loud = tone(chunkSize, amplitude: 0.99)
        for _ in 0..<5 {
            for chunk in pipeline.processChunk(loud) {
                #expect(chunk.map { abs($0) }.max()! <= 0.9 + 1e-5)
            }
        }
    }

    func rms(_ samples: [Float]) -> Float {
        (samples.reduce(0) { $0 + $1 * $1 } / Float(samples.count)).squareRoot()
    }
}
