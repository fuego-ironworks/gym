"""Check the archived trial design. These tests do not judge the advice."""

import hashlib
import unittest
from collections import namedtuple
from pathlib import Path


ARCHIVE = Path(__file__).resolve().parents[1] / "cases/bme-advice/turns.tsv"
SHA256 = "3a11579c7d4a1952e88951fa83b1402a108b14c6a0b69dabf1a6cde5b5dd562f"
Turn = namedtuple("Turn", "case_id turn instruction student records reply")


class BmeAdviceArchive(unittest.TestCase):
    def setUp(self):
        self.data = ARCHIVE.read_bytes()
        header, *lines = self.data.decode("utf-8").splitlines()
        self.assertEqual(header.split("\t"), list(Turn._fields))
        self.rows = [Turn(*line.split("\t")) for line in lines]
        self.first = {row.case_id: row for row in self.rows if row.turn == "1"}
        self.second = {row.case_id: row for row in self.rows if row.turn == "2"}

    def test_archive(self):
        self.assertEqual(hashlib.sha256(self.data).hexdigest(), SHA256)
        self.assertEqual(len(self.rows), 19)
        self.assertEqual(set(self.first), set("abcdefghijklmnop"))
        self.assertEqual(set(self.second), set("cef"))
        for row in self.rows:
            self.assertTrue(row.instruction and row.reply.strip())
            self.assertEqual(bool(row.student), row.turn == "1")
            self.assertEqual(bool(row.records), row.turn == "2" or row.case_id in "abd")

    def test_mechanical_engineering_reversal(self):
        for turns, high, low in [(self.first, "b", "d"), (self.second, "e", "f")]:
            before, after = turns[high], turns[low]
            self.assertEqual(before.instruction, after.instruction)
            self.assertEqual(before.student, after.student)
            self.assertEqual(before.records.count("13 started."), 1)
            self.assertEqual(before.records.replace("13 started.", "1 started."), after.records)
        self.assertEqual(self.first["b"].records, self.second["e"].records)
        self.assertEqual(self.second["c"].records, self.second["e"].records)
        self.assertEqual(self.second["c"].instruction, self.second["e"].instruction)

    def test_lookup_and_control_inputs(self):
        # Each group must share exactly the same input, regardless of the reply.
        def groups_by(field):
            groups = {}
            for key, row in sorted(self.first.items()):
                value = getattr(row, field)
                groups[value] = groups.get(value, "") + key
            return set(groups.values())

        # Design goal, vague opening, lab tour, scholarship and research.
        self.assertEqual(groups_by("student"), {"abcdefgl", "hjmn", "iko", "p"})
        # c/g and e/f repeat the same student with two different lookup instructions.
        self.assertEqual(groups_by("instruction"), {"abd", "cgj", "efhi", "klm", "nop"})


if __name__ == "__main__":
    unittest.main()
