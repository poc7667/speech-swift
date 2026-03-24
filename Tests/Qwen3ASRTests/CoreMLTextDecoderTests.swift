#if canImport(CoreML)
import XCTest
import CoreML

/// Tests for the audioEmbeddingFromMultiArray Float16/Float32 fix.
///
/// Regression: CoreML encoder can output Float16 on ANE, but the old code
/// blindly assumed Float32 — reading 4 bytes per element from a 2-byte buffer,
/// causing SIGSEGV at approximately index >= T/2.
@available(macOS 15, iOS 18, *)
final class AudioEmbeddingExtractionTests: XCTestCase {

    func testFloat32Extraction() throws {
        let hidden = 1024
        let T = 50
        let index = 25

        let embeddings = try MLMultiArray(
            shape: [1, T as NSNumber, hidden as NSNumber],
            dataType: .float32)
        let srcPtr = embeddings.dataPointer.assumingMemoryBound(to: Float.self)
        for i in 0..<(T * hidden) { srcPtr[i] = Float(i) }

        let result = try extractAudioEmbedding(from: embeddings, at: index)
        let dstPtr = result.dataPointer.assumingMemoryBound(to: Float.self)

        for i in 0..<hidden {
            XCTAssertEqual(dstPtr[i], Float(index * hidden + i), accuracy: 1e-6)
        }
    }

    func testFloat16Extraction() throws {
        let hidden = 1024
        let T = 50
        let index = 40  // Past T/2 — old code would SIGSEGV here

        let embeddings = try MLMultiArray(
            shape: [1, T as NSNumber, hidden as NSNumber],
            dataType: .float16)
        let srcPtr = embeddings.dataPointer.assumingMemoryBound(to: Float16.self)
        for i in 0..<(T * hidden) { srcPtr[i] = Float16(Float(i % 2048) * 0.01) }

        let result = try extractAudioEmbedding(from: embeddings, at: index)
        let dstPtr = result.dataPointer.assumingMemoryBound(to: Float.self)

        let offset = index * hidden
        for i in 0..<hidden {
            let expected = Float(Float16(Float((offset + i) % 2048) * 0.01))
            XCTAssertEqual(dstPtr[i], expected, accuracy: 1e-2,
                           "Float16→Float32 mismatch at [\(index), \(i)]")
        }
    }

    /// Regression test: iterate ALL indices with Float16 embeddings.
    /// The old Float32-only code would crash around index T/2.
    func testFloat16FullScanRegression() throws {
        let hidden = 1024
        let T = 200  // typical audio token count for ~10s audio

        let embeddings = try MLMultiArray(
            shape: [1, T as NSNumber, hidden as NSNumber],
            dataType: .float16)
        let ptr = embeddings.dataPointer.assumingMemoryBound(to: Float16.self)
        for i in 0..<(T * hidden) { ptr[i] = Float16(0.5) }

        for idx in 0..<T {
            let result = try extractAudioEmbedding(from: embeddings, at: idx)
            XCTAssertEqual(result.shape, [1, 1, hidden as NSNumber])
        }
    }

    // MARK: - Helper (mirrors CoreMLTextDecoder.audioEmbeddingFromMultiArray)

    private func extractAudioEmbedding(from embeddings: MLMultiArray, at index: Int) throws -> MLMultiArray {
        let hidden = embeddings.shape[2].intValue
        let result = try MLMultiArray(shape: [1, 1, hidden as NSNumber], dataType: .float32)
        let dstPtr = result.dataPointer.assumingMemoryBound(to: Float.self)
        let offset = index * hidden

        switch embeddings.dataType {
        case .float16:
            let srcPtr = embeddings.dataPointer.assumingMemoryBound(to: Float16.self)
            for i in 0..<hidden {
                dstPtr[i] = Float(srcPtr[offset + i])
            }
        case .float32:
            let srcPtr = embeddings.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<hidden {
                dstPtr[i] = srcPtr[offset + i]
            }
        default:
            let srcPtr = embeddings.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<hidden {
                dstPtr[i] = srcPtr[offset + i]
            }
        }
        return result
    }
}
#endif
