import Foundation
import Darwin

/// Only the physical endpoints are simulated. Exercise Jetlink's Swift USB reader,
/// session dispatcher, MLX worker and reply framing with the Python Jetlink client.
final class TestPipes: BulkPipes {
  func read(into buffer: UnsafeMutableRawPointer, count: Int, timeout: TimeInterval) throws -> Int {
    let n = Darwin.read(0, buffer, min(count, 16384))
    guard n > 0 else { throw LinkError.closed("test endpoint closed") }
    return n
  }
  func write(from buffer: UnsafeRawPointer, count: Int, timeout: TimeInterval) throws -> Int {
    Darwin.write(1, buffer, count)
  }
  func abort() {}
  func close() {}
}

/// No ONNX engine should be used by this session.
final class UnusedBackend: EngineBackend {
  let name = "test", suffix = "test", runtimeVersion = "1"
  func deviceTag() -> String { "test" }
  func deriveSpec(model: URL, sha256: String, nbytes: Int64, frameSkip: Int) throws -> ModelSpec { fatalError() }
  func build(model: URL, artifact: URL, report: @escaping ProgressFn, metaExtra: [String: Any]) throws { fatalError() }
  func load(artifact: URL, report: @escaping ProgressFn) throws -> any Engine { fatalError() }
}

@main
struct Smoke {
  static func main() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let cache = try ServerCache(root: root, backend: UnusedBackend())
    defer { try? FileManager.default.removeItem(at: root) }
    let transport = USBTransport(pipes: TestPipes())
    let session = Session(transport: transport, host: EngineHost(cache: cache))
    defer { session.close() }
    let count = CommandLine.arguments.dropFirst().first.flatMap(Int.init) ?? 3
    for _ in 0..<count { try session.handle(transport.recv()) }
  }
}
