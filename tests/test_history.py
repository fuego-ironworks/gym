"""No downloads required. Random fixtures exercise tensor operations only."""
from pathlib import Path
import sys
import tempfile
import unittest

try:
    import torch
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, Qwen3Config, Qwen3ForCausalLM
except ImportError as error:
    if __name__ == "__main__":
        raise
    raise unittest.SkipTest("run this module directly with the Geiger CPU dependencies") from error

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"llm"/"models"))
try:
    from history_sft import QA, corpus, digest, examples, schedule, table
    from history_deform import difference, shake
finally:
    sys.path.pop(0)


class TinyTokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(x) % 31+1 for x in text]

    def apply_chat_template(self, turns, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt
        return [35] + self.encode(turns[0]["content"]) + [36]

    def decode(self, tokens, **kwargs):
        return " ".join(map(str, tokens))


def tiny(cls, config):
    conf = config(vocab_size=40, hidden_size=16, num_attention_heads=2, num_hidden_layers=1,
                  intermediate_size=32, num_key_value_heads=2, max_position_embeddings=128,
                  head_dim=8, attention_dropout=0., hidden_dropout=0., eos_token_id=0)
    conf._attn_implementation = "eager"
    return cls(conf).eval()


class History(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(5)

    def test_score_matches_unpadded_autoregression_and_updates(self):
        for cls, conf, mode in [(GPTNeoXForCausalLM, GPTNeoXConfig, "base"),
                                (Qwen3ForCausalLM, Qwen3Config, "chat")]:
            m = tiny(cls, conf)
            qa = QA(m, TinyTokenizer(), mode)
            pairs = [qa.pair("A", "longer"), qa.pair("a big question", "x")]
            scores = qa.scores(pairs)
            self.assertEqual(pairs[0][1][-1], 0)
            for (p, a), score in zip(pairs, scores):
                full = m(torch.tensor([p+a[:-1]])).logits[0].log_softmax(-1)
                reference = sum(full[len(p)-1+j, token] for j, token in enumerate(a))
                torch.testing.assert_close(score, reference)
            initial = digest(m)
            (-scores.sum()).backward()
            torch.optim.AdamW(m.parameters()).step()
            self.assertNotEqual(initial, digest(m))
            outputs = list(qa.generate(["A", "a big question"], cap=4))
            self.assertEqual(outputs, [next(qa.generate([q], cap=4)) for q in ("A", "a big question")])

    def test_curvature_and_replay(self):
        # f(t) = 3+2t+5t^2
        self.assertEqual(difference(3, 2, .5, 5.25, 3.25), (2., 10., 1.25, 1.25))
        from safetensors.torch import save_model
        m = tiny(GPTNeoXForCausalLM, GPTNeoXConfig)
        with torch.no_grad():
            # Keep signed zeros in a parameter with no gradient on these prompts.
            m.get_input_embeddings().weight[39].fill_(-0.0)
        qa = QA(m, TinyTokenizer(), "base")
        pairs = [qa.pair("where", a) for a in ("up", "down")]
        before = digest(m)
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            table(d/"parameters.tsv", "step sha256", [(0, before)])
            save_model(m, str(d/"step-0.safetensors"))
            (-qa.scores(pairs)[0]).backward()
            torch.optim.AdamW(m.parameters(), lr=.001).step()
            save_model(m, str(d/"step-1.safetensors"))
            rows, parts = shake(qa, pairs, 0, d, ["test"], 1)
            self.assertEqual(digest(m), before)
            self.assertEqual(len(rows), 8)
            self.assertEqual(rows[0][4], rows[4][4])
            self.assertAlmostEqual(rows[0][6], sum(r[-1] for r in parts if r[1] == "optimizer"))
            self.assertAlmostEqual(rows[2][7], rows[2][13], places=4)

    def test_balanced_exposure_and_derangement(self):
        ids = list(schedule(7, 19, 3))
        self.assertEqual(ids, list(schedule(7, 19, 3)))
        self.assertEqual(sorted(ids[7:14]), list(range(7)))
        facts = [dict(id=i, q1="p"+i, q2="q"+i, test="t"+i, why="w"+i,
                      explanation="because "+i, answer=i, foil="z")
                 for i in ("08a", "08b", "08c", "08d", "08e", "08f")]
        real, probes = examples(facts, [], "real", 7)
        corrupt, again = examples(facts, [], "shuffled", 7)
        self.assertEqual(again, probes)
        self.assertEqual(sorted(r[-1] for r in real), sorted(r[-1] for r in corrupt))
        self.assertTrue(all(i != target for i, _, target, _, _ in corrupt))
        omitted, again = examples(facts, [], "omit", 7)
        self.assertEqual({r[0] for r in omitted}, {"08a", "08f"})
        self.assertEqual(probes, again)
        self.assertFalse({r[3] for r in real} & {r[2] for r in probes if r[1] == "reword"})

    def test_reject_duplicated_test_question_and_orphan(self):
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            for f, kind, i in [("controls", "changed", "C"), ("transfer", "transfer", "T")]:
                table(d/(f+".tsv"), "id group support question answer foil",
                      [(i, kind, "01,02", i, "a", "b")])
            file = d/"facts.tsv"
            table(file, "id kind url q1 q2 why test answer foil",
                  [["01", "excerpt", "https://a", "a1", "a2", "a3", "a1", "s", "t"]])
            with self.assertRaisesRegex(ValueError, "premises"):
                corpus(d)
            with file.open("a") as stream:
                stream.write("02\texcerpt\thttps://b\tb1\tb2\tb3\tb4\tu\tv\n")
            with self.assertRaisesRegex(ValueError, "reused"):
                corpus(d)


if __name__ == "__main__":
    unittest.main()
