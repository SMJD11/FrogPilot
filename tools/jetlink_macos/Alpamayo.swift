#if os(macOS)
import Darwin
import Foundation

/// Owned and called by one Jetlink USB session, on its service thread.
final class Alpamayo {
  private var child: Process?
  private var fd: Int32 = -1
  private let worker: URL?
  private let python = FileManager.default.homeDirectoryForCurrentUser
    .appendingPathComponent("Documents/alpamayo_mac_test/alpamayo1.5/mlx_venv/bin/python")

  init(worker: URL? = Bundle.main.url(forResource: "worker", withExtension: "py")) {
    self.worker = worker
  }

  private func status(_ value: String) {
    NotificationCenter.default.post(name: .init("AlpamayoUSB"), object: value)
  }

  private func stop() {
    if fd >= 0 { Darwin.close(fd); fd = -1 }
    if let child, child.isRunning { child.terminate() }
    child = nil
  }

  deinit {
    if child != nil { status("Waiting for FrogPilot over USB") }
    stop()
  }

  private func start() throws {
    guard let worker, FileManager.default.isExecutableFile(atPath: python.path) else {
      throw Failure("Check Documents/alpamayo_mac_test and Documents access")
    }
    var pair: [Int32] = [-1, -1]
    guard socketpair(AF_UNIX, SOCK_STREAM, 0, &pair) == 0 else { throw Failure("Cannot open local worker channel") }
    fd = pair[0]
    let input = FileHandle(fileDescriptor: pair[1], closeOnDealloc: true)
    defer { try? input.close() }
    var yes: Int32 = 1
    var timeout = timeval(tv_sec: 120, tv_usec: 0)
    let size = socklen_t(MemoryLayout<timeval>.size)
    guard fcntl(fd, F_SETFD, FD_CLOEXEC) == 0,
          setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &yes, 4) == 0,
          setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, size) == 0,
          setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, size) == 0
    else { throw Failure("Cannot configure local worker channel") }
    let process = Process()
    process.executableURL = python
    process.arguments = ["-I", "-B", worker.path]
    process.standardInput = input
    process.standardOutput = FileHandle.nullDevice
    process.standardError = FileHandle.nullDevice
    process.environment = ProcessInfo.processInfo.environment.merging(["HF_HUB_OFFLINE": "1"]) { _, new in new }
    status("Loading Alpamayo 2 Edge · MLX + ANE")
    try process.run()
    child = process
  }

  struct Failure: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
  }

  private func transfer(_ data: UnsafeMutableRawBufferPointer, write: Bool) throws {
    var at = 0
    while at < data.count {
      let ptr = data.baseAddress!.advanced(by: at)
      let n = write ? Darwin.send(fd, ptr, data.count - at, 0) : Darwin.recv(fd, ptr, data.count - at, 0)
      if n < 0 && errno == EINTR { continue }
      guard n > 0 else { throw Failure("Worker unavailable · check MLX environment and Documents access") }
      at += n
    }
  }

  private func header(_ data: Data, kinds: [UInt16]) throws -> (Int, Int, UInt16) {
    try data.withUnsafeBytes { b in
      guard b.count >= 16, b.loadUnaligned(as: UInt32.self) == 0x4d504c41,
            b.loadUnaligned(fromByteOffset: 4, as: UInt16.self) == 1 else { throw Failure("Invalid ALPM header") }
      let kind = b.loadUnaligned(fromByteOffset: 6, as: UInt16.self)
      let meta = Int(b.loadUnaligned(fromByteOffset: 8, as: UInt32.self))
      let body = Int(b.loadUnaligned(fromByteOffset: 12, as: UInt32.self))
      guard kinds.contains(kind), meta <= 65536, body <= 2 * 576 * 320 * 3 else { throw Failure("Invalid ALPM envelope") }
      return (meta, body, kind)
    }
  }

  func exchange(_ request: Data) throws -> Data {
    do {
      let (meta, body, kind) = try header(request, kinds: [1, 3])
      guard request.count == 16 + meta + body, body == (kind == 3 ? 0 : 2 * 576 * 320 * 3)
      else { throw Failure("Bad USB request size") }
      if child?.isRunning != true {
        stop()
        guard kind == 3 else { throw Failure("Handshake required") }
        try start()
      }
      var outgoing = request
      try outgoing.withUnsafeMutableBytes { try transfer($0, write: true) }
      var reply = Data(count: 16)
      try reply.withUnsafeMutableBytes { try transfer($0, write: false) }
      let (length, payload, _) = try header(reply, kinds: [2, 4])
      var tail = Data(count: length + payload)
      try tail.withUnsafeMutableBytes { try transfer($0, write: false) }
      guard let info = try JSONSerialization.jsonObject(with: tail.prefix(length)) as? [String: Any]
      else { throw Failure("Invalid worker reply") }
      if let error = info["error"] as? String {
        status(error)
      } else {
        let preset = info["preset"] as? String ?? ""
        let nav = info["navigation"] as? Bool == true ? "Mapbox instruction received" : "No maneuver"
        let detail = (info["latency_ms"] as? NSNumber).map { "\($0) ms · \(nav)" } ?? "Ready"
        status("Alpamayo \(preset) · \(detail)")
      }
      reply.append(tail)
      return reply
    } catch {
      stop()
      status(error.localizedDescription)
      throw error
    }
  }
}
#endif
