import Foundation

/// Shared compute-placement choice for Core AI synthesis runtimes whose
/// stages do not declare individual preferences. Families with finer
/// placement vocabularies (ANE/CPU/GPU per stage) keep their own types.
public enum GladeComputePolicy: String, Sendable {
  case automatic, gpu, cpu
}
