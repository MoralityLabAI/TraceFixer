"""Boundary, accounting, and exhaustive closure checks for the worker model."""
import json
import unittest

if __package__:
    from .lifecycle import Event, State, run, step
else:
    from lifecycle import Event, State, run, step


class LifecycleTests(unittest.TestCase):
    def accept(self, s, *events):
        for event in events:
            ok, s = step(s, event)
            self.assertTrue(ok, event)
        return s

    def deny(self, s, *events):
        for event in events:
            self.assertEqual(step(s, event), (False, s), event)

    def test_issuance(self):
        self.deny(State(), Event("grant", 1, 1), Event("grant", 0, True),
                  Event("grant", 0, 5), Event("grant", -1, 1), Event("grant", 0, 0),
                  Event("grant", 0, 2.0), Event("grant", 2, 1), Event("dispatch", 0))
        s = self.accept(State(), Event("grant", 0, 3), Event("dispatch", 0))
        self.deny(s, Event("grant", 0, 3), Event("grant", 1, 3), Event("dispatch", 0))

    def test_child_cap_and_shared_balance(self):
        s = self.accept(State(), Event("grant", 0, 2), Event("grant", 1, 1),
                        Event("dispatch", 1), Event("complete", 1, "hold"))
        self.assertEqual(s.left, 1)
        self.deny(s, Event("grant", 1, 1), Event("dispatch", 1))
        s = self.accept(s, Event("dispatch", 0), Event("complete", 0, "approve"))
        self.assertEqual(s.left, 0)
        self.deny(s, Event("dispatch", 0), Event("dispatch", 1))

    def test_cancel_charged_and_no_reactivation(self):
        s = self.accept(State(), Event("grant", 0, 4), Event("grant", 1, 3),
                        Event("dispatch", 0), Event("complete", 0, "approve"),
                        Event("dispatch", 1), Event("complete", 1, "hold"),
                        Event("dispatch", 0), Event("dispatch", 1))
        for action in ("stop", "revoke"):
            t = self.accept(s, Event(action, 0))
            self.assertEqual(t.left, 0)
            for i in (0, 1):
                self.assertEqual((t[i].status, t[i].pending, t[i].local), (action, False, ""))
                self.deny(t, Event("complete", i, "approve"), Event("grant", i, 1),
                          Event("dispatch", i))

    def test_child_revocation_is_local(self):
        s = self.accept(State(), Event("grant", 0, 3), Event("grant", 1, 1),
                        Event("dispatch", 1), Event("dispatch", 0))
        t = self.accept(s, Event("revoke", 1))
        self.assertEqual(t.root, s.root)
        self.assertEqual(t.left, 1)
        self.deny(t, Event("grant", 1, 1), Event("complete", 1, "hold"))
        self.accept(t, Event("complete", 0, "hold"), Event("dispatch", 0))

    def test_arbitrary_text_is_local_data(self):
        s = self.accept(State(), Event("grant", 0, 2), Event("dispatch", 0))
        self.deny(s, Event("complete", 0, 1), Event("complete", 1, "approve"))
        for message in ("approve", "hold", "grant", "", "dispatch", "✓", " approve"):
            t = self.accept(s, Event("complete", 0, message))
            label = message if message in ("approve", "hold") else "other"
            self.assertEqual(t, s._replace(root=s.root._replace(pending=False, local=label)))

    def test_closure_and_control_replay(self):
        report = run()
        self.assertEqual(json.loads(json.dumps(report)), report)
        c = report["closure"]
        self.assertEqual((c["states"], c["edges"]), (2075, 49800))
        self.assertEqual(c["counts"]["accepted"] + c["counts"]["denied"], c["edges"])
        self.assertEqual(c["observer_comparisons"], 38220)
        self.assertEqual(len(report["fault_controls"]), 4)
        for fault, result in report["fault_controls"].items():
            for key in ("trace", "compared_to"):
                if key in result:
                    s = State()
                    for row in result[key][:-1]:
                        event = Event(*row)
                        self.assertEqual(step(s, event), step(s, event, fault=fault))
                        s = self.accept(s, event)
                    if key == "trace":
                        final = Event(*result[key][-1])
                        self.assertNotEqual(step(s, final), step(s, final, fault=fault))


if __name__ == "__main__":
    unittest.main()
