import Foundation

/// English num2words conventions used by Misaki. Integer strings are grouped
/// directly, so numerals are not silently rounded through a floating-point cast.
enum MisakiNumbers {
  static let small = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
    "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
  ]
  static let tens = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
  ]
  static let scales = [
    "", "thousand", "million", "billion", "trillion", "quadrillion", "quintillion", "sextillion",
    "septillion", "octillion", "nonillion", "decillion", "undecillion", "duodecillion",
    "tredecillion", "quattuordecillion", "quindecillion", "sexdecillion", "septdecillion",
    "octodecillion", "novemdecillion", "vigintillion", "unvigintillion", "duovigintillion",
    "trevigintillion", "quattuorvigintillion", "quinvigintillion", "sexvigintillion",
    "septvigintillion", "octovigintillion", "novemvigintillion", "trigintillion", "untrigintillion",
    "duotrigintillion", "tretrigintillion", "quattuortrigintillion", "quintrigintillion",
    "sextrigintillion", "septtrigintillion", "octotrigintillion", "novemtrigintillion",
    "quadragintillion", "unquadragintillion", "duoquadragintillion", "trequadragintillion",
    "quattuorquadragintillion", "quinquadragintillion", "sexquadragintillion",
    "septquadragintillion", "octoquadragintillion", "novemquadragintillion", "quinquagintillion",
    "unquinquagintillion", "duoquinquagintillion", "trequinquagintillion",
    "quattuorquinquagintillion", "quinquinquagintillion", "sexquinquagintillion",
    "septquinquagintillion", "octoquinquagintillion", "novemquinquagintillion", "sexagintillion",
    "unsexagintillion", "duosexagintillion", "tresexagintillion", "quattuorsexagintillion",
    "quinsexagintillion", "sexsexagintillion", "septsexagintillion", "octosexagintillion",
    "novemsexagintillion", "septuagintillion", "unseptuagintillion", "duoseptuagintillion",
    "treseptuagintillion", "quattuorseptuagintillion", "quinseptuagintillion",
    "sexseptuagintillion", "septseptuagintillion", "octoseptuagintillion", "novemseptuagintillion",
    "octogintillion", "unoctogintillion", "duooctogintillion", "treoctogintillion",
    "quattuoroctogintillion", "quinoctogintillion", "sexoctogintillion", "septoctogintillion",
    "octooctogintillion", "novemoctogintillion", "nonagintillion", "unnonagintillion",
    "duononagintillion", "trenonagintillion", "quattuornonagintillion", "quinnonagintillion",
    "sexnonagintillion", "septnonagintillion", "octononagintillion", "novemnonagintillion",
    "centillion",
  ]
  static func cardinal(_ input: String) -> [String]? {
    var digits = input
    let negative = digits.hasPrefix("-")
    if negative { digits.removeFirst() }
    guard !digits.isEmpty, digits.allSatisfy({ $0.isASCII && $0.isNumber }) else { return nil }
    while digits.count > 1 && digits.first == "0" { digits.removeFirst() }
    var groups: [Int] = []
    while !digits.isEmpty {
      let count = min(3, digits.count)
      groups.append(Int(digits.suffix(count))!)
      digits.removeLast(count)
    }
    guard groups.count <= scales.count else { return nil }
    var result: [String] = negative ? ["minus"] : []
    for index in groups.indices.reversed() where groups[index] != 0 {
      if !result.isEmpty, index == 0, groups[index] < 100 { result.append("and") }
      result += underThousand(groups[index])
      if index > 0 { result.append(scales[index]) }
    }
    return result.isEmpty ? ["zero"] : result
  }
  private static func underThousand(_ value: Int) -> [String] {
    var value = value
    var result: [String] = []
    if value >= 100 {
      result += [small[value / 100], "hundred"]
      value %= 100
      if value > 0 { result.append("and") }
    }
    if value >= 20 {
      result.append(tens[value / 10])
      value %= 10
      if value > 0 { result.append(small[value]) }
    } else if value > 0 || result.isEmpty {
      result.append(small[value])
    }
    return result
  }
  static func ordinal(_ input: String) -> [String]? {
    guard var words = cardinal(input), !input.hasPrefix("-"), let last = words.last else {
      return nil
    }
    let irregular = [
      "zero": "zeroth", "one": "first", "two": "second", "three": "third", "five": "fifth",
      "eight": "eighth", "nine": "ninth", "twelve": "twelfth",
    ]
    words[words.count - 1] =
      irregular[last] ?? (last.hasSuffix("y") ? String(last.dropLast()) + "ieth" : last + "th")
    return words
  }
  static func year(_ input: String) -> [String]? {
    guard let value = Int(input), value >= 0 else { return cardinal(input) }
    let high = value / 100
    let low = value % 100
    if high == 0 || high >= 100 || (high % 10 == 0 && low < 10) { return cardinal(input) }
    return cardinal(String(high))!
      + (low == 0 ? ["hundred"] : (low < 10 ? ["oh"] : []) + cardinal(String(low))!)
  }
  static func decimal(_ input: String) -> [String]? {
    guard let value = Double(input), value.isFinite else { return nil }
    if value.rounded(.towardZero) == value { return cardinal(String(format: "%.0f", value)) }
    let normalized = String(value)
    let formatter = NumberFormatter()
    formatter.locale = Locale(identifier: "en_US_POSIX")
    formatter.numberStyle = .decimal
    formatter.usesGroupingSeparator = false
    formatter.maximumFractionDigits = 100
    formatter.minimumFractionDigits = 0
    let expanded =
      normalized.lowercased().contains("e")
      ? formatter.string(from: NSNumber(value: value)) ?? normalized : normalized
    let pieces = expanded.split(separator: ".", omittingEmptySubsequences: false)
    guard pieces.count == 2, let first = cardinal(String(pieces[0])) else { return nil }
    return first + ["point"] + pieces[1].compactMap { $0.wholeNumberValue.map { small[$0] } }
  }
}
