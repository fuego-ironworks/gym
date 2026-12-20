import contextlib
import io
import unittest
from pathlib import Path
from teacher import report

HERE = Path(__file__).resolve().parent


def rows(stem):
    return report.read(HERE/"evidence"/(stem+".tsv"))


class Corpus(unittest.TestCase):
    def test_attested_rows(self):
        ids = set()
        for stem,count in (("np_records",68), ("hlt",26), ("coyote",4),
                           ("accounts",10), ("rates",23), ("ota",5), ("othercourt",32)):
            data = rows(stem)
            self.assertEqual(len(data),count)
            for r in data:
                self.assertNotIn(None,r)
                self.assertTrue(all(r.values()),r["id"])
                self.assertTrue(r["url"].startswith("https://"))
                self.assertNotIn(r["id"],ids)
                ids.add(r["id"])

    def test_records_not_urls_with_different_fragments(self):
        court = rows("rates")+rows("ota")+rows("othercourt")
        self.assertEqual(len({r["url"].partition("#")[0] for r in court}),54)
        index = {r["id"]:r for r in rows("othercourt")}
        for r in rows("othercourt_pdf"):
            self.assertIn(r["id"],index)
            self.assertRegex(r["sha256"],"^[0-9a-f]{64}$")

    def test_archived_thread(self):
        data = rows("np_index")
        self.assertEqual(len(data),334)
        index = {r["id"]:r for r in data}
        self.assertEqual(len(index),len(data))
        self.assertEqual(sum(r["thread"]=="Heard on the trading floor" for r in data),212)
        for r in rows("np_records"):
            for k in ("handle","date","thread","url"):
                self.assertEqual(r[k],index[r["id"]][k])

    def test_pdf_hints(self):
        data = rows("discovery")
        digests = [r["sha256"] for r in data if r["sha256"] != "-"]
        self.assertEqual(len(digests),89)
        self.assertEqual(len(set(digests)),89)
        for key,count in (("communication_pages",46),("payoff_pages",55)):
            hits = [r for r in data if r[key] != "-"]
            self.assertEqual(len(hits),count)
            for r in hits:
                self.assertEqual(r["status"],"text")
                for n in r[key].split(","):
                    self.assertTrue(1 <= int(n) <= int(r["pages"]))

    def test_free_answers(self):
        with contextlib.redirect_stdout(io.StringIO()):
            report.check()
