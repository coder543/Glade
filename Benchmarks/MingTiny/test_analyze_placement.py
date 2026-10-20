"""Model-free capture-completeness and nested-scope attribution controls."""

import copy
import unittest

from analyze_placement import analyze_events, collect_scopes


def interval(category, name, identifier, start, end, message="", process="ming-tiny-bench (42)"):
    base = dict(subsystem="Glade", category=category, name=name, identifier=identifier,
                message=message, process=process)
    return [dict(base, time=start, **{"event-type": "Begin"}),
            dict(base, time=end, **{"event-type": "End"})]


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.events = interval("MingTinyLanguage", "Prefill", 1, 0, 100)
        self.events += interval("MingTinyAudio", "Flow sampler", 1, 100, 300)
        for i in range(10):
            self.events += interval("MingTinyAudio", "Audio graph", i + 2,
                                    110 + i * 18, 120 + i * 18, "flow")
        self.events += interval("MingTinyAudio", "Audio graph", 12, 300, 350, "codec-0")
        self.report = dict(reference_audio=None, runs=[dict(stage_calls={
            "language/prefill": 1, "language/decode": 0, "flow": 1,
            "codec-0": 1, "prepare/flow": 1, "istft": 1})])

    def analyze(self, **kwargs):
        return analyze_events(kwargs.get("events", self.events), kwargs.get("ane", []),
                              kwargs.get("gpu", []), kwargs.get("report", self.report))

    def test_nested_flow_hardware_is_counted_only_at_the_leaf(self):
        ane = [{"event-label": "Neural Engine Prediction", "start": 112, "duration": 5}]
        report = self.analyze(ane=ane)
        self.assertEqual(report["stages"]["audio/flow"]["ane_intervals"], 1)
        self.assertNotIn("ane_intervals", report["containers"]["flow_sampler"])
        self.assertEqual(report["hardware"]["ane"]["attributed_intervals"], 1)
        self.assertEqual(report["containers"]["flow_sampler"]["graph_calls_per_sampler"], 10)

    def test_language_and_audio_may_reuse_ids(self):
        self.assertEqual(len(collect_scopes(self.events, "ming-tiny-bench")), 4)

    def test_gpu_process_and_partial_overlap_are_not_misattributed(self):
        gpu = [dict(process="ming-tiny-bench (42)", start=20, duration=10),
               dict(process="other-app (99)", start=20, duration=10),
               dict(process="ming-tiny-bench (42)", start=95, duration=20)]
        report = self.analyze(gpu=gpu)
        self.assertEqual(report["stages"]["language/prefill"]["gpu_intervals"], 1)
        self.assertEqual(report["hardware"]["gpu"]["unattributed_intervals"], 1)

    def test_truncated_or_extra_capture_rejected(self):
        for events in (self.events[:-1], self.events + interval(
                "MingTinyLanguage", "Prefill", 1, 400, 450)):
            with self.assertRaises(ValueError):
                self.analyze(events=events)

    def test_wrong_report_count_rejected(self):
        report = copy.deepcopy(self.report)
        report["runs"][0]["stage_calls"]["flow"] = 2
        with self.assertRaisesRegex(ValueError, "counts"):
            self.analyze(report=report)

    def test_flow_graph_outside_sampler_rejected(self):
        events = copy.deepcopy(self.events)
        for event in events:
            if event["identifier"] == 2 and event["category"] == "MingTinyAudio":
                event["time"] += 300
        with self.assertRaisesRegex(ValueError, "ten flow"):
            self.analyze(events=events)

    def test_acoustic_reference_requires_graph_count_evidence(self):
        report = copy.deepcopy(self.report)
        report["reference_audio"] = "voice.wav"
        with self.assertRaisesRegex(ValueError, "reference latent count"):
            self.analyze(report=report)

    def test_overlapping_leaves_are_rejected(self):
        events = copy.deepcopy(self.events)
        for event in events:
            if event["category"] == "MingTinyLanguage" and event["event-type"] == "End":
                event["time"] = 115
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            self.analyze(events=events)

    def test_unknown_timed_stage_is_not_silently_dropped(self):
        report = copy.deepcopy(self.report)
        report["runs"][0]["stage_calls"]["mystery_graph"] = 1
        with self.assertRaisesRegex(ValueError, "Unexpected timed"):
            self.analyze(report=report)


if __name__ == "__main__":
    unittest.main()
