import Foundation
import Glade
import MLX

package enum MOSSLocalDiagnostics {
    package static func checkVoice(encoder: URL, codec: URL, fixture: URL) throws -> [String: Float] {
        let values = try loadArrays(url:fixture.appending(path:"voice.safetensors"))
        guard let waveform = values["waveform"], let reference = values["encoder_hidden_states"],
              let expectedCodes = values["codes"] else { throw TTSError.invalidRequest("Missing native voice fixture") }
        let pcm = waveform[0].transposed(1,0).asArray(Float.self)
        let network = try MOSSReferenceNetwork(directory:encoder)
        var blocks: [MLXArray] = []
        for start in stride(from:0,to:pcm.count,by:7680*16) {
            blocks.append(network.encode(Array(pcm[start..<min(pcm.count,start+7680*16)])))
        }
        let hidden = concatenated(blocks,axis:0), expected = reference[0].transposed(1,0)
        guard hidden.shape == expected.shape else { throw TTSError.invalidRequest("Voice encoder shape differs from native") }
        let delta = hidden-expected
        let error = sqrt((delta*delta).sum()/(expected*expected).sum()).item(Float.self)
        let quantizer = try MOSSReferenceQuantizer(codecDirectory:codec,codebooks:12)
        let codes = try quantizer.encode(latent:hidden.transposed(1,0).asArray(Float.self),frames:hidden.dim(0))
        let native = expectedCodes.transposed(1,2,0).asType(.int32).asArray(Int32.self)
        guard codes.count == native.count, error.isFinite, error < 0.001 else {
            throw TTSError.invalidRequest("Voice encoder differs from native FP32: \(error)")
        }
        let agreement = Float(zip(codes,native).filter { $0 == $1 }.count)/Float(codes.count)
        return ["encoder_hidden_relative_rms":error,"code_agreement":agreement,"code_frames":Float(hidden.dim(0))]
    }
    package static func check(directory:URL, fixture:URL) throws -> [String:Float] {
            let values = try loadArrays(url:fixture.appending(path:"language.safetensors"))
            let text = "Sunlight pours through the trees. A gentle breeze moves across the clearing. Welcome to Glade."
            let model = try MOSSLocalLanguage(directory:directory.appending(path:"language"))
            let processor = try MOSSLocalTextProcessor(tokenizerURL:directory.appending(path:"language/tokenizer.json"))
            let rows = try processor.prompt(text:text)
            guard rows == values["rows"]!.asArray(Int32.self) else { throw TTSError.invalidRequest("Swift prompt differs from upstream") }
            let (hidden,cacheA) = try model.prefill(rows)
            var state = MOSSLanguage.LayerCache(), position = 0
            let first = model.localHidden(values["local_input"]!.asType(.float16),history:&state,position:&position)
            let second = model.localHidden(values["second_input"]!.asType(.float16),history:&state,position:&position)
            func rms(_ actual:MLXArray,_ expected:MLXArray) -> Float {
                let difference = actual.asType(.float32)-expected.asType(.float32)
                return sqrt((difference*difference).sum()/(expected*expected).sum()).item(Float.self)
            }
            let all = values["global_hidden"]!, expected = all[0...,(all.dim(1)-1)..<all.dim(1),0...]
            var report = ["global_relative_rms":rms(hidden,expected),"local_first_relative_rms":rms(first,values["local_hidden"]!.reshaped(1,2560)),
                          "local_second_relative_rms":rms(second,values["second_hidden"]!.reshaped(1,2560))]
            let (_,cacheB) = try model.prefill(processor.prompt(text:"The meeting starts at nine."))
            func fork(_ cache:MOSSLocalLanguage.Cache) -> MOSSLocalLanguage.Cache {
                var result = cache; result.layers = cache.layers.map { $0.fork(prefix:cache.length) }; return result
            }
            var singleA = fork(cacheA), singleB = fork(cacheB), caches = [cacheA,cacheB]
            let teacher:[Int32] = [151656]+(0..<12).map { Int32($0+17) }
            let a = model.hidden(MLXArray(teacher,[1,1,13]),cache:&singleA)
            let b = model.hidden(MLXArray(teacher,[1,1,13]),cache:&singleB)
            eval(a,b)
            var merged = model.merge(&caches)
            let combined = model.hidden(MLXArray(teacher+teacher,[2,1,13]),cache:&merged)
            report["batched_global_relative_rms"] = rms(combined,concatenated([a,b]))
            model.compact(&merged,keep:[1])
            let retired = model.hidden(MLXArray(teacher,[1,1,13]),cache:&merged)
            let reference = model.hidden(MLXArray(teacher,[1,1,13]),cache:&singleB)
            report["retired_global_relative_rms"] = rms(retired,reference)
            var localBatch = MOSSLanguage.LayerCache(), localPosition = 0
            let pair = concatenated([values["local_input"]!,values["local_input"]!]).asType(.float16)
            let localPair = model.localHidden(pair,history:&localBatch,position:&localPosition)
            report["batched_local_relative_rms"] = rms(localPair,concatenated([first,first]))
            for name in ["batched_global_relative_rms","retired_global_relative_rms","batched_local_relative_rms"] {
                guard report[name]!.isFinite, report[name]! < 0.01 else { throw TTSError.invalidRequest("Local batch check failed: \(name)") }
            }
            if let control = try? loadArrays(url:fixture.appending(path:"mlx-global.safetensors"))["hidden"] {
                return report.merging(["swift_vs_mlx_relative_rms":rms(hidden,control)]) { first,_ in first }
            }
            return report
    }
}
