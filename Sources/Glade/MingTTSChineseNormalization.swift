// Derived from inclusionAI/Ming-3.0-tts TalkerRE (MIT).
// Keep category scoring and rule order synchronized with the pinned upstream.
import Foundation

struct MingTTSChineseNormalization: Sendable {
  private let configuration: [String: [String: String]]

  init(configurationURL: URL) throws {
    configuration = try JSONDecoder().decode(
      [String: [String: String]].self, from: Data(contentsOf: configurationURL))
  }

  func normalize(_ input: String) -> String {
    let characters = configuration["char_map0", default: [:]]
    var text = input.unicodeScalars.map { characters[String($0)] ?? String($0) }.joined()
    let proper = configuration["proper_noun", default: [:]]
    let names = proper.keys.sorted { $0.count > $1.count }
    if !names.isEmpty {
      text = Self.replace(
        text,
        pattern: "(?<!\\d)(" + names.map(NSRegularExpression.escapedPattern).joined(separator: "|")
          + ")(?!\\d)"
      ) { proper[$0] ?? $0 }
    }
    text = Self.normalizeSerialNumbers(text)
    var base: [Node] = []
    let punctuation = Set("-~～:：.+x*/÷=≥≤><")
    for scalar in text.unicodeScalars {
      let character = Character(String(scalar))
      let kind: Kind =
        scalar.properties.generalCategory == .decimalNumber
        ? .digit
        : punctuation.contains(character) ? .punctuation : .character
      if base.last?.kind == kind {
        base[base.count - 1].text.append(character)
      } else {
        base.append(Node(kind, String(character)))
      }
    }
    base.append(Node(.character, ""))
    var stack: [Node] = []
    var lastCharacter = -1
    for index in base.indices where base[index].kind == .character {
      if base[lastCharacter + 1].kind == .punctuation {
        stack.append(base[lastCharacter + 1])
        lastCharacter += 1
      }
      if index - lastCharacter > 3 {
        if index > 0 && base[index - 1].kind == .punctuation {
          stack.append(Node(.group, children: Array(base[(lastCharacter + 1)..<(index - 1)])))
          stack.append(base[index - 1])
        } else {
          stack.append(Node(.group, children: Array(base[(lastCharacter + 1)..<index])))
        }
      } else {
        stack.append(contentsOf: base[(lastCharacter + 1)..<index])
      }
      stack.append(base[index])
      lastCharacter = index
    }
    var index = 0
    while index < stack.count {
      guard stack[index].kind == .group else {
        index += 1
        continue
      }
      let selected = Self.classify(stack, index)
      if selected.score >= 0 {
        Self.convertGroup(&stack, index, kind: selected.kind)
        index += 1
        continue
      }
      let digits = stack[index].children
      let midpoint = Double(digits.count) / 2
      let ranges = digits.indices.filter { Self.ranges.contains(digits[$0].text) }.sorted {
        abs(Double($0) - midpoint) < abs(Double($1) - midpoint)
      }
      if let middle = ranges.first {
        var candidate =
          Array(stack[..<index]) + [
            Node(.group, children: Array(digits[..<middle])), Node(.character, "至"),
            Node(.group, children: Array(digits[(middle + 1)...])),
          ] + Array(stack[(index + 1)...])
        let left = Self.classify(candidate, index)
        let right = Self.classify(candidate, index + 2)
        if left.score >= 0 && right.score >= 0 && left.kind == right.kind {
          Self.convertGroup(&candidate, index, kind: left.kind)
          Self.convertGroup(&candidate, index + 2, kind: right.kind)
          stack = candidate
          index += 3
          continue
        }
      }
      stack.replaceSubrange(index...index, with: digits)
      index += digits.count
    }
    index = 0
    while index < stack.count {
      if stack[index].kind == .character && stack[index].text.isEmpty {
        stack.remove(at: index)
        continue
      }
      guard [.digit, .decimal].contains(stack[index].kind) else {
        index += 1
        continue
      }
      let changed =
        affix(&stack, index, map: "money", before: true, kind: .money)
        || Self.dateSuffix(&stack, index)
        || affix(&stack, index, map: "money", before: false, kind: .money)
        || measureBefore(&stack, index)
        || affix(&stack, index, map: "measure_after", before: false, kind: .measureAfter)
        || Self.percent(&stack, index)
        || affix(&stack, index, map: "serial_before", before: true, kind: .serialBefore)
        || affix(&stack, index, map: "serial_after", before: false, kind: .serialAfter)
        || Self.order(&stack, index)
      if !changed { index += 1 }
    }
    index = 0
    while index < stack.count {
      let current = stack[index]
      if [.decimal, .fraction, .money, .measureBefore, .measureAfter, .percent].contains(
        current.kind),
        index >= 1, stack[index - 1].kind == .punctuation,
        Self.ranges.contains(stack[index - 1].text)
      {
        if index >= 2
          && (stack[index - 2].kind == current.kind
            || ([.measureBefore, .money].contains(stack[index - 2].kind)
              && [.measureAfter, .money].contains(current.kind)))
        {
          stack[index - 1] = Node(.character, "至")
        } else if index >= 2 && stack[index - 2].kind == .digit {
          current.range = stack[index - 2]
          stack.removeSubrange((index - 2)..<index)
          index -= 1
          continue
        } else if index < 2 || stack[index - 2].kind == .character {
          stack[index - 1] = Node(.character, stack[index - 1].text == "-" ? "负" : "大约")
        }
      } else if [.date, .time, .ip].contains(current.kind), index >= 2,
        stack[index - 1].kind == .punctuation, Self.ranges.contains(stack[index - 1].text),
        stack[index - 2].kind == current.kind
      {
        stack[index - 1] = Node(.character, "至")
      }
      index += 1
    }
    // These source rules call methods that only REDigit implements. TalkerTN
    // catches the resulting error and preserves the entire pre-rule string.
    if stack.contains(where: {
      ([.serialBefore, .serialAfter].contains($0.kind) && $0.children[0].kind != .digit)
        || ($0.kind == .date && $0.children[0].kind != .digit)
        || ($0.kind != .digit && $0.containsUnsupportedDigits)
    }) {
      return input
    }
    return stack.map { $0.kind == .digit ? $0.text : $0.render() }.joined()
  }

  private func measureBefore(_ stack: inout [Node], _ index: Int) -> Bool {
    if affix(&stack, index, map: "measure_before", before: true, kind: .measureBefore) {
      return true
    }
    if index > 0, stack[index - 1].kind == .measureAfter, stack[index - 1].tag == "等于" {
      stack[index] = Node(.measureBefore, children: [stack[index]])
      return true
    }
    return false
  }

  private func affix(_ stack: inout [Node], _ index: Int, map: String, before: Bool, kind: Kind)
    -> Bool
  {
    let adjacent = index + (before ? -1 : 1)
    guard stack.indices.contains(adjacent),
      [.character, .punctuation].contains(stack[adjacent].kind)
    else { return false }
    let table = configuration[map, default: [:]]
    let text = stack[adjacent].text
    for length in Set(table.keys.map(\.count)).sorted(by: >) where length <= text.count {
      let matched = String(before ? text.suffix(length) : text.prefix(length))
      guard let replacement = table[matched] else { continue }
      let boundary = before ? matched.first : matched.last
      if let boundary, Self.asciiLetter(boundary), length < text.count {
        let other = before ? text.dropLast(length).last : text.dropFirst(length).first
        if let other, Self.asciiLetter(other) { continue }
      }
      stack[adjacent].text = String(before ? text.dropLast(length) : text.dropFirst(length))
      stack[index] = Node(kind, children: [stack[index]], tag: replacement)
      return true
    }
    return false
  }

  private static let ranges: Set<String> = ["-", "~", "～"]
  private static let operators = [
    "+": "加", "-": "减", "x": "乘", "*": "乘", "/": "除", "÷": "除", "=": "等于", "≥": "大于等于", "≤": "小于等于",
    ">=": "大于等于", "<=": "小于等于", ">": "大于", "<": "小于",
  ]
  private static let noon = [
    "a m": "上午", "a.m.": "上午", "am": "上午", "A M": "上午", "AM": "上午", "p m": "下午", "p.m.": "下午",
    "pm": "下午", "P M": "下午", "PM": "下午",
  ]

  private static func classify(_ stack: [Node], _ index: Int) -> (kind: Kind, score: Int) {
    let digits = stack[index].children
    let values = digits.map(\.text)
    var candidates: [(Kind, Int)] = []
    candidates.append(
      (
        .date,
        values.count == 5 && values[1] == values[3] && [".", "-", "/"].contains(values[1])
          && values[0].count == 4 && month(values[2]) && day(values[4]) ? 80 : -1
      ))
    candidates.append((.decimal, values.count == 3 && values[1] == "." ? 50 : -1))
    let beforeNoon =
      index > 1
      && ["早上", "上午", "中午", "下午", "晚上", "傍晚", "凌晨", "半夜"].contains(
        String(stack[index - 1].text.suffix(2)))
    let afterNoon =
      index + 1 < stack.count
      && (2...4).contains { noon[String(stack[index + 1].text.prefix($0))] != nil }
    let shortTime =
      values.count == 3 && [":", "："].contains(values[1]) && values[0].count < 3
      && values[2].count < 3
    let longTime =
      values.count == 5 && [":", "："].contains(values[1]) && [":", "："].contains(values[3])
      && [0, 2, 4].allSatisfy { values[$0].count < 3 }
    candidates.append(
      (.time, shortTime || longTime ? (beforeNoon || afterNoon ? 90 : longTime ? 80 : 60) : -1))
    let version = values.count == 5 && values[1] == "." && values[3] == "."
    let versionPrefix =
      index >= 1
      && (stack[index - 1].text.hasSuffix("v") || stack[index - 1].text.hasSuffix("V")
        || stack[index - 1].text.contains("版本"))
    candidates.append((.version, version ? (versionPrefix ? 90 : 50) : -1))
    candidates.append(
      (.ip, values.count == 7 && [1, 3, 5].allSatisfy { values[$0] == "." } ? 50 : -1))
    let fraction =
      (values.count == 3 && values[1] == "/")
      || (values.count == 5 && ranges.contains(values[1]) && values[3] == "/")
    candidates.append((.fraction, fraction ? 50 : -1))
    var phone = -1
    if values.count == 3 && values[1] == "-"
      && ((values[0].count == 3 && values[2].count == 8)
        || (values[0].count == 4 && [7, 8].contains(values[2].count)))
    {
      phone = 80
    }
    if values.count == 5
      && (values[0] == "400" || ([3, 4].contains(values[0].count) && values[0].hasPrefix("0")))
      && values[1] == "-" && values[3] == "-" && [3, 4].contains(values[2].count)
      && values[4].count == 4
    {
      phone = 90
    }
    candidates.append((.phone, phone))
    let ops = Set(values.enumerated().filter { !$0.offset.isMultiple(of: 2) }.map(\.element))
    let formula = values.count >= 3 && ops != ["-"] && ops.allSatisfy { operators[$0] != nil }
    candidates.append((.formula, formula ? (ops.contains("=") ? 85 : 10) : -1))
    // Python's stable score sort chooses the later category for a tied score.
    return candidates.reduce((kind: Kind.character, score: -2)) { best, item in
      item.1 >= best.score ? (item.0, item.1) : best
    }
  }

  private static func convertGroup(_ stack: inout [Node], _ index: Int, kind: Kind) {
    let digits = stack[index].children
    let numbers = digits.enumerated().filter { $0.offset.isMultiple(of: 2) }.map(\.element)
    var tag = ""
    if kind == .time && index + 1 < stack.count {
      for length in 2...4 {
        if let found = noon[String(stack[index + 1].text.prefix(length))] {
          tag = found
          stack[index + 1].text = String(stack[index + 1].text.dropFirst(length))
          break
        }
      }
    }
    let node = Node(kind, children: kind == .formula ? digits : numbers, tag: tag)
    if kind == .date { node.tag = "号" }
    if kind == .decimal { node.text = digits[0].text + "." + digits[2].text }
    if kind == .fraction && numbers.count == 3 {
      node.range = numbers[0]
      node.children = Array(numbers.dropFirst())
    }
    stack[index] = node
  }

  private static func dateSuffix(_ stack: inout [Node], _ index: Int) -> Bool {
    let value = stack[index]
    if index + 5 < stack.count, value.kind == .digit, stack[index + 2].kind == .digit,
      stack[index + 4].kind == .digit,
      stack[index + 1].text == "年", stack[index + 3].text == "月", month(stack[index + 2].text),
      day(stack[index + 4].text),
      let suffix = stack[index + 5].text.first, ["日", "号"].contains(String(suffix))
    {
      let node = Node(
        .date, children: [value, stack[index + 2], stack[index + 4]], tag: String(suffix))
      stack[index + 5].text.removeFirst()
      stack.replaceSubrange(index..<(index + 5), with: [node])
      return true
    }
    if index + 3 < stack.count, value.kind == .digit, stack[index + 2].kind == .digit,
      stack[index + 1].text == "年", stack[index + 3].text.hasPrefix("月"),
      month(stack[index + 2].text)
    {
      let node = Node(.date, children: [value, stack[index + 2], Node(.digit, "")])
      stack[index + 3].text.removeFirst()
      stack.replaceSubrange(index..<(index + 3), with: [node])
      return true
    }
    if index + 3 < stack.count, value.kind == .digit, stack[index + 2].kind == .digit,
      stack[index + 1].text == "月", month(value.text), day(stack[index + 2].text),
      let suffix = stack[index + 3].text.first, ["日", "号"].contains(String(suffix))
    {
      let node = Node(
        .date, children: [Node(.digit, ""), value, stack[index + 2]], tag: String(suffix))
      stack[index + 3].text.removeFirst()
      stack.replaceSubrange(index..<(index + 3), with: [node])
      return true
    }
    if index + 1 < stack.count, stack[index + 1].text.hasPrefix("年"), value.text.count == 4 {
      stack[index] = Node(.date, children: [value, Node(.digit, ""), Node(.digit, "")])
      stack[index + 1].text.removeFirst()
      return true
    }
    return false
  }

  private static func percent(_ stack: inout [Node], _ index: Int) -> Bool {
    guard index + 1 < stack.count, stack[index + 1].text.hasPrefix("%") else { return false }
    stack[index + 1].text.removeFirst()
    stack[index] = Node(.percent, children: [stack[index]])
    return true
  }

  private static func order(_ stack: inout [Node], _ index: Int) -> Bool {
    guard stack[index].text.count < 2, index + 2 < stack.count, stack[index + 1].text == ".",
      stack[index + 2].text.hasPrefix(" ")
    else { return false }
    stack[index] = Node(.order, children: [stack[index]])
    return true
  }

  private static func month(_ text: String) -> Bool {
    guard let value = Int(text), (1...12).contains(value) else { return false }
    return text == String(value) || (value < 10 && text == "0" + String(value))
  }

  private static func day(_ text: String) -> Bool {
    guard let value = Int(text), (1...31).contains(value) else { return false }
    return text == String(value) || (value < 10 && text == "0" + String(value))
  }

  private static func asciiLetter(_ character: Character) -> Bool {
    character.isASCII && character.isLetter
  }

  private static func replace(_ text: String, pattern: String, transform: (String) -> String)
    -> String
  {
    guard let expression = try? NSRegularExpression(pattern: pattern) else { return text }
    var result = text
    let source = text as NSString
    for match in expression.matches(in: text, range: NSRange(location: 0, length: source.length))
      .reversed()
    {
      guard let range = Range(match.range, in: result) else { continue }
      result.replaceSubrange(range, with: transform(source.substring(with: match.range)))
    }
    return result
  }

  private static func normalizeSerialNumbers(_ text: String) -> String {
    guard
      let expression = try? NSRegularExpression(
        pattern: "(?=[A-Z0-9-]*[A-Z])(?=[A-Z0-9-]*[0-9])[A-Z0-9-]+")
    else { return text }
    let source = text as NSString
    var result = ""
    var previousEnd = 0
    for match in expression.matches(in: text, range: NSRange(location: 0, length: source.length)) {
      let prefix = source.substring(
        with: NSRange(location: previousEnd, length: match.range.location - previousEnd))
      let serial = source.substring(with: match.range)
      result += prefix
      let labelled = ["SN", "sn", "序列号", "序列"].contains { prefix.contains($0) }
      var classes: [Character] = []
      for character in serial {
        let kind: Character = character.isNumber ? "0" : character.isLetter ? "A" : "-"
        if classes.last != kind { classes.append(kind) }
      }
      result +=
        labelled || classes.count > 5
        ? serial.map { character in
          character == "-" ? "杠" : Node.digits(String(character), yao: true)
        }.joined() : serial
      previousEnd = NSMaxRange(match.range)
    }
    result += source.substring(from: previousEnd)
    return result
  }

  private enum Kind {
    case character, digit, punctuation, group, date, decimal, time, version, ip, fraction, phone,
      formula
    case money, measureBefore, measureAfter, percent, serialBefore, serialAfter, order
  }

  private final class Node {
    var kind: Kind
    var text: String
    var children: [Node]
    var tag: String
    var range: Node?

    var containsUnsupportedDigits: Bool {
      (kind == .digit
        && text.unicodeScalars.contains {
          $0.properties.generalCategory == .decimalNumber && !(48...57).contains($0.value)
        })
        || children.contains { $0.containsUnsupportedDigits }
        || range?.containsUnsupportedDigits == true
    }

    init(_ kind: Kind, _ text: String = "", children: [Node] = [], tag: String = "") {
      self.kind = kind
      self.text = text
      self.children = children
      self.tag = tag
    }

    func render() -> String {
      switch kind {
      case .character, .punctuation: return text
      case .digit: return Self.number(text)
      case .decimal:
        return ranged(children[0].render() + "点" + Self.digits(children[1].text))
      case .date:
        return
          (children[0].text.isEmpty
          ? "" : Self.digits(String(children[0].text.drop(while: { $0 == "0" }))) + "年")
          + (children[1].text.isEmpty ? "" : children[1].render() + "月")
          + (children[2].text.isEmpty ? "" : children[2].render() + (tag.isEmpty ? "号" : tag))
      case .time:
        var result =
          tag + (["02", "2"].contains(children[0].text) ? "两" : children[0].render()) + "点"
        let minute = children[1]
        let second = children.count > 2 ? children[2] : nil
        if ["0", "00"].contains(minute.text)
          && (second == nil || ["0", "00"].contains(second!.text))
        {
          return result + "整"
        }
        func part(_ value: Node, unit: String) -> String {
          if ["0", "00"].contains(value.text) { return "零" + unit }
          return (value.text.count == 1 || value.text.hasPrefix("0") ? "零" : "") + value.render()
            + unit
        }
        result += part(minute, unit: "分")
        if let second { result += part(second, unit: "秒") }
        return result
      case .version: return children.map { $0.render() }.joined(separator: "点")
      case .ip: return children.map { Self.digits($0.text, yao: true) }.joined(separator: "点")
      case .fraction: return ranged(children[1].render() + "分之" + children[0].render())
      case .phone: return children.map { Self.digits($0.text, yao: true) }.joined()
      case .formula:
        return children.enumerated().map {
          $0.offset.isMultiple(of: 2)
            ? $0.element.render()
            : MingTTSChineseNormalization.operators[$0.element.text, default: $0.element.text]
        }.joined()
      case .money, .measureAfter: return ranged(children[0].render()) + tag
      case .measureBefore: return tag + ranged(children[0].render())
      case .percent: return "百分之" + ranged(children[0].render())
      case .serialBefore: return tag + Self.digits(children[0].text, yao: true)
      case .serialAfter: return Self.digits(children[0].text, yao: true) + tag
      case .order: return children[0].render()
      case .group: return children.map { $0.render() }.joined()
      }
    }

    private func ranged(_ rendered: String) -> String {
      (range.map { $0.render() + "至" } ?? "") + rendered
    }

    static func digits(_ text: String, yao: Bool = false) -> String {
      let table = Array(yao ? "零幺二三四五六七八九" : "零一二三四五六七八九")
      return text.map { character in
        guard character.isASCII, let digit = character.wholeNumberValue, (0...9).contains(digit)
        else { return String(character) }
        return String(table[digit])
      }.joined()
    }

    static func number(_ text: String) -> String {
      let units = ["", "万", "亿", "兆", "京", "垓", "秭", "穰", "沟", "涧", "正", "载", "极"]
      var remaining = text
      var result = ""
      for unit in units {
        guard !remaining.isEmpty else { break }
        let chunk = fourDigits(String(remaining.suffix(4)))
        if !chunk.isEmpty { result = chunk + unit + result }
        remaining = String(remaining.dropLast(min(4, remaining.count)))
      }
      if !remaining.isEmpty { result = digits(remaining, yao: true) + result }
      return result.isEmpty ? "零" : result
    }

    private static func fourDigits(_ text: String) -> String {
      var remaining = String(text.drop(while: { $0 == "0" }))
      if remaining.count == 2 && remaining.first == "1" {
        return "十" + (remaining.last == "0" ? "" : digits(String(remaining.suffix(1))))
      }
      var result = ""
      while !remaining.isEmpty {
        if remaining.first == "0" {
          remaining = String(remaining.drop(while: { $0 == "0" }))
          if !remaining.isEmpty { result += "零" }
          continue
        }
        let character = String(remaining.prefix(1))
        switch remaining.count {
        case 4: result += (character == "2" ? "两" : digits(character)) + "千"
        case 3: result += (character == "2" ? "两" : digits(character)) + "百"
        case 2: result += digits(character) + "十"
        default: result += digits(character)
        }
        remaining.removeFirst()
      }
      return result
    }
  }
}
