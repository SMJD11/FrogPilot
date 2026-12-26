import Foundation
import JetlinkONNX

// Offline CARLA-only conversion using Jetlink's split Core ML graph preparation.
let source = URL(fileURLWithPath: CommandLine.arguments[1])
let directory = URL(fileURLWithPath: CommandLine.arguments[2])
let _ = try CoreMLPreparation.prepare(
  source: source, into: directory, layout: .split, policyOnNeuralEngine: true,
  cacheKey: { CoreMLPreparation.cacheKey(stem: directory.lastPathComponent, part: $0) })
