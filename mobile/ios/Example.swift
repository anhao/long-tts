import Foundation
import LongTTS

private enum SpeechError: LocalizedError {
    case missingModel
    case synthesis(String)

    var errorDescription: String? {
        switch self {
        case .missingModel: return "找不到 long-tts-FP16.bin"
        case .synthesis(let message): return message
        }
    }

    // 立即复制当前线程上的错误，避免下一次调用覆盖它。
    static func lastError() -> SpeechError {
        let message: UnsafePointer<CChar>? = long_tts_error()
        return .synthesis(message.map { String(cString: $0) } ?? "语音合成失败")
    }
}

/// 在后台线程调用。返回 24 kHz、单声道、有符号 16 位 PCM 采样。
func synthesize(_ text: String, style: Int32 = 0, threads: Int32 = 2) throws -> [Int16] {
    guard let path = Bundle.main.path(forResource: "long-tts-FP16", ofType: "bin") else {
        throw SpeechError.missingModel
    }
    guard let engine = long_tts_open(path, threads) else {
        throw SpeechError.lastError()
    }
    defer { long_tts_close(engine) }

    var pcm: UnsafeMutablePointer<Int16>?
    var count = 0
    guard long_tts_synthesize(engine, text, style, &pcm, &count) == 0, let pcm else {
        throw SpeechError.lastError()
    }
    defer { long_tts_free(pcm) }
    return Array(UnsafeBufferPointer(start: pcm, count: count))
}
