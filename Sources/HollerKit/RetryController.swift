/// Decides whether a generation attempt is good enough, should be retried,
/// or should be given up on.
public struct RetryController: Sendable {
    public let maxRetries: Int
    public let temperatureStep: Float
    public let minAudioSecondsPerWord: Float

    public init(config: HollerConfiguration) {
        self.maxRetries = config.maxRetries
        self.temperatureStep = config.retryTemperatureStep
        self.minAudioSecondsPerWord = config.minAudioSecondsPerWord
    }

    public enum Decision: Equatable, Sendable {
        case accept
        case retry(temperature: Float)
        case giveUp
    }

    /// Sampling temperature for a given attempt. Attempt 0 uses the base
    /// temperature; each retry adds `temperatureStep`, capped at 1.0.
    public func temperature(forAttempt attempt: Int, baseTemperature: Float) -> Float {
        guard attempt > 0 else { return baseTemperature }
        return min(baseTemperature + Float(attempt) * temperatureStep, 1.0)
    }

    /// Evaluate a finished attempt. Audio shorter than
    /// `wordCount × minAudioSecondsPerWord` counts as a failed generation.
    public func evaluate(
        attempt: Int,
        baseTemperature: Float,
        totalSamples: Int,
        sampleRate: Int,
        wordCount: Int
    ) -> Decision {
        let minSamples = Int(Float(wordCount) * minAudioSecondsPerWord * Float(sampleRate))

        if totalSamples > 0, totalSamples >= minSamples {
            return .accept
        }

        guard attempt < maxRetries else {
            return .giveUp
        }

        return .retry(temperature: temperature(forAttempt: attempt + 1, baseTemperature: baseTemperature))
    }
}
