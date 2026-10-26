/// Join durable diagnostic writes before an owned command exits or the host
/// exports its logs. Inference itself never waits on journal filesystem I/O.
public enum GladeDiagnostics {
  public static func flushLogs() async {
    await ModelPreparationLog.flush()
    await TTSGenerationLog.flush()
  }
}
