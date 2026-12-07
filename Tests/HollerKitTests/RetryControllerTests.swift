import Testing
@testable import HollerKit

@Suite("RetryController")
struct RetryControllerTests {

    let sampleRate = 24000

    func controller(maxRetries: Int = 3) -> RetryController {
        var config = HollerConfiguration()
        config.maxRetries = maxRetries
        config.retryTemperatureStep = 0.1
        config.minAudioSecondsPerWord = 0.08
        return RetryController(config: config)
    }

    @Test("Enough audio for the word count is accepted")
    func acceptsLongEnoughAudio() {
        // 10 words × 0.08 s = 0.8 s minimum = 19,200 samples
        let decision = controller().evaluate(
            attempt: 0, baseTemperature: 0.7,
            totalSamples: 19_200, sampleRate: sampleRate, wordCount: 10
        )
        #expect(decision == .accept)
    }

    @Test("Too-short audio is retried with a higher temperature")
    func retriesShortAudio() {
        let decision = controller().evaluate(
            attempt: 0, baseTemperature: 0.7,
            totalSamples: 12_000, sampleRate: sampleRate, wordCount: 10
        )
        guard case .retry(let temperature) = decision else {
            Issue.record("expected .retry, got \(decision)")
            return
        }
        #expect(abs(temperature - 0.8) < 0.0001)
    }

    @Test("No audio is never accepted, even for empty text")
    func zeroSamplesNeverAccepted() {
        let decision = controller().evaluate(
            attempt: 0, baseTemperature: 0.7,
            totalSamples: 0, sampleRate: sampleRate, wordCount: 0
        )
        #expect(decision != .accept)
    }

    @Test("Gives up once maxRetries is reached")
    func givesUpAfterMaxRetries() {
        let retry = controller(maxRetries: 2)
        let args = (base: Float(0.7), samples: 0, words: 5)
        #expect(retry.evaluate(attempt: 1, baseTemperature: args.base, totalSamples: args.samples,
                               sampleRate: sampleRate, wordCount: args.words) != .giveUp)
        #expect(retry.evaluate(attempt: 2, baseTemperature: args.base, totalSamples: args.samples,
                               sampleRate: sampleRate, wordCount: args.words) == .giveUp)
    }

    @Test("maxRetries = 0 gives up on the first failure")
    func noRetries() {
        let decision = controller(maxRetries: 0).evaluate(
            attempt: 0, baseTemperature: 0.7,
            totalSamples: 0, sampleRate: sampleRate, wordCount: 5
        )
        #expect(decision == .giveUp)
    }

    @Test("Retry temperature steps up and is capped at 1.0")
    func temperatureSchedule() {
        let retry = controller()
        #expect(retry.temperature(forAttempt: 0, baseTemperature: 0.7) == 0.7)
        #expect(abs(retry.temperature(forAttempt: 2, baseTemperature: 0.7) - 0.9) < 0.0001)
        #expect(retry.temperature(forAttempt: 10, baseTemperature: 0.7) == 1.0)
    }
}
