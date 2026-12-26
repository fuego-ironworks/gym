import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pilot


class HistoryTest(unittest.TestCase):
    def setUp(self):
        self.posts = pilot.load_posts()

    def test_contrasts(self):
        items = list(pilot.packets(self.posts))
        self.assertEqual(len(items), 12)
        self.assertEqual(len({item["id"] for item, _ in items}), 12)
        for item, key in items:
            self.assertEqual(set(item), {"id", "prompt"})
            self.assertEqual(item["id"], key["id"])
            for source in (*key["history"], key["target"]):
                self.assertNotIn(self.posts[source]["limits"], item["prompt"])
        for target in ("np_p9608", "np_p54851"):
            prompts = {(key["context"], key["payoff"]): item["prompt"]
                       for item, key in items if key["target"] == target}
            for context in ("none", "same", "other"):
                plain = prompts[context, "unspecified"]
                self.assertEqual(plain.replace(pilot.PAY["unspecified"], pilot.PAY["commission"]),
                                 prompts[context, "commission"])
                # The whole last post and decision stay fixed as history varies.
                self.assertTrue(plain.endswith(prompts["none", "unspecified"].split("\n", 1)[1]))
                readings = plain.split("\n\n", 1)[0].splitlines()[1:]
                self.assertEqual(len(readings), 1 if context == "none" else 3)

    def test_source_drift(self):
        with TemporaryDirectory() as folder:
            for name in pilot.SNAPSHOT:
                path = Path(folder) / name
                path.write_bytes((pilot.EVIDENCE / name).read_bytes() + b"\n")
                with self.assertRaisesRegex(ValueError, name):
                    pilot.load_posts(Path(folder))
                path.write_bytes((pilot.EVIDENCE / name).read_bytes())

    def test_reject_invalid_history(self):
        for field, value in (("date", "2006-04-14"), ("date", "2020-01-01"),
                             ("handle", "jungle"), ("thread", self.posts["np_p9608"]["thread"])):
            with self.subTest(field=field, value=value):
                bad = dict(self.posts, np_p1059={**self.posts["np_p1059"], field: value})
                with self.assertRaises(ValueError):
                    list(pilot.packets(bad))


if __name__ == "__main__":
    unittest.main()
