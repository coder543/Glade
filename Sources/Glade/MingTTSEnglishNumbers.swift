import Foundation

/// Ming's English pre-normalization, before its released FST tagger/verbalizer.
enum MingTTSEnglishNumbers {
  private static let small = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen",
  ]
  private static let tens = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
  ]
  private static let scales = [
    "", "thousand", "million", "billion", "trillion", "quadrillion",
    "quintillion", "sextillion", "septillion", "octillion", "nonillion", "decillion",
  ]
  private static let units = [
    "ms": "milliseconds", "s": "seconds", "hz": "hertz", "khz": "kilohertz",
    "mhz": "megahertz", "ghz": "gigahertz", "kb": "kilobytes", "mb": "megabytes",
    "gb": "gigabytes", "tb": "terabytes", "kbps": "kilobits per second",
    "mbps": "megabits per second", "gbps": "gigabits per second", "bps": "bits per second",
    "cm": "centimeters", "km": "kilometers", "kg": "kilograms", "v": "volts",
    "a": "amperes", "w": "watts", "°c": "degrees celsius", "°f": "degrees fahrenheit",
  ]
  static func integer(_ input: String, andWord: Bool = false) -> String? {
    guard !input.isEmpty, input.allSatisfy({ $0.isASCII && $0.isNumber }) else { return nil }
    var digits = input
    var groups: [Int] = []
    while digits.first == "0" && digits.count > 1 { digits.removeFirst() }
    while !digits.isEmpty {
      let count = min(3, digits.count)
      groups.append(Int(digits.suffix(count))!)
      digits.removeLast(count)
    }
    guard groups.count <= scales.count else { return nil }
    if groups.allSatisfy({ $0 == 0 }) { return "zero" }
    func underThousand(_ number: Int) -> String {
      var parts: [String] = []
      if number >= 100 { parts += [small[number / 100], "hundred"] }
      let rest = number % 100
      if rest > 0 {
        if !parts.isEmpty && andWord { parts.append("and") }
        parts.append(
          rest < 20 ? small[rest] : tens[rest / 10] + (rest % 10 == 0 ? "" : "-" + small[rest % 10])
        )
      }
      return parts.joined(separator: " ")
    }
    let active = groups.indices.reversed().filter { groups[$0] != 0 }
    return active.enumerated().map { offset, index in
      let join = offset == 0 ? "" : (andWord && index == 0 && groups[index] < 100 ? " and " : ", ")
      return join + underThousand(groups[index]) + (index == 0 ? "" : " " + scales[index])
    }.joined()
  }
  private static func number(_ value: String, andWord: Bool = false) -> String? {
    let negative = value.hasPrefix("-")
    let unsigned = negative ? String(value.dropFirst()) : value
    let parts = unsigned.split(separator: ".", omittingEmptySubsequences: false)
    guard parts.count <= 2,
      let whole = integer(parts[0].isEmpty ? "0" : String(parts[0]), andWord: andWord)
    else { return nil }
    var result = (negative ? "minus " : "") + whole
    if parts.count == 2 {
      guard !parts[1].isEmpty, parts[1].allSatisfy({ $0.isASCII && $0.isNumber }) else {
        return nil
      }
      result += " point " + parts[1].map { small[$0.wholeNumberValue!] }.joined(separator: " ")
    }
    return result
  }
  private static func ordinal(_ word: String) -> String {
    let irregular = [
      "one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
      "nine": "ninth", "twelve": "twelfth",
    ]
    let parts = word.split(separator: " ", omittingEmptySubsequences: false).map(String.init)
    guard let last = parts.last else { return word }
    let dash = last.split(separator: "-").map(String.init)
    let suffix = dash.last!
    let replacement =
      irregular[suffix]
      ?? (suffix.hasSuffix("y") ? String(suffix.dropLast()) + "ieth" : suffix + "th")
    return (parts.dropLast() + [(dash.dropLast() + [replacement]).joined(separator: "-")]).joined(
      separator: " ")
  }
  static func normalize(_ text: String) -> String {
    var result = MingText.replacing(text, #"([0-9][0-9,]+[0-9])"#) {
      $0[1].replacingOccurrences(of: ",", with: "")
    }
    result = MingText.replacing(
      result,
      #"(?i)\b(-?\d+(?:\.\d+)?)\s*(ms|s|Hz|kHz|MHz|GHz|kb|mb|gb|tb|KB|MB|GB|TB|bps|kbps|Mbps|Gbps|cm|km|kg|V|A|W|°C|°F)\b"#
    ) {
      " " + (number($0[1]) ?? $0[1]) + " " + (units[$0[2].lowercased()] ?? $0[2].lowercased()) + " "
    }
    for (pattern, singular, plural) in [
      (#"£(-?[0-9,]*[0-9]+(?:\.[0-9]+)?)"#, "pound", "pounds"),
      (#"\$(-?[0-9.,]*[0-9]+(?:\.[0-9]+)?)"#, "dollar", "dollars"),
    ] {
      result = MingText.replacing(result, pattern) {
        " " + (number($0[1]) ?? $0[1]) + " " + (abs(Double($0[1]) ?? 0) == 1 ? singular : plural)
          + " "
      }
    }
    result = MingText.replacing(result, #"([0-9]+)/([0-9]+)"#) {
      guard let numerator = integer($0[1], andWord: true),
        let denominator = integer($0[2], andWord: true)
      else { return $0[0] }
      let singular = Int($0[1]) == 1
      let fraction =
        Int($0[2]) == 2
        ? (singular ? "half" : "halves")
        : Int($0[2]) == 4 ? (singular ? "quarter" : "quarters") : ordinal(denominator)
      return " " + numerator + " " + fraction + " "
    }
    result = MingText.replacing(result, #"(-?[0-9.,]*[0-9]+)%"#) {
      " " + (number($0[1]) ?? $0[1]) + " percent "
    }
    result = MingText.replacing(result, #"\b[0-9]+(st|nd|rd|th)\b"#) {
      // Upstream intentionally calls number_to_words on the ordinal's integer.
      " " + (integer(String($0[0].dropLast(2)), andWord: true) ?? $0[0]) + " "
    }
    result = MingText.replacing(result, #"\b([a-zA-Z]+)([-]?)([0-9]+(?:\.[0-9]+)?)\b"#) {
      $0[1] + " " + (number($0[3], andWord: true) ?? $0[3])
    }
    result = MingText.replacing(result, #"\b-?[0-9]+(?:\.[0-9]+)?\b"#) {
      " " + (number($0[0]) ?? $0[0]) + " "
    }
    return MingText.trimmed(MingText.replace(result, #"\s+"#, " "))
  }
}
