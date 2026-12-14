"""Exercise the two Qwen modes without loading weights."""

from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm" / "models"))

from bme_cpu_chat import ChatSettings, chat_prompt


class ChatTests(unittest.TestCase):
    def test_template_toggles_only_the_thinking_prefill(self):
        tokenizer = Mock()
        for reasoning in (False, True):
            suffix = "" if reasoning else "<think>\n\n</think>\n\n"
            tokenizer.apply_chat_template.return_value = "case\n<|im_start|>assistant\n" + suffix
            chat_prompt(tokenizer, "case", reasoning)
            tokenizer.apply_chat_template.assert_called_with(
                [{"role": "user", "content": "case"}],
                tokenize=False, add_generation_prompt=True, enable_thinking=reasoning,
            )
        with self.assertRaisesRegex(ValueError, "reasoning mode"):
            chat_prompt(tokenizer, "case", False)  # Deliberately ignore the switch.

    def test_both_modes_pin_the_same_sampling_parameters(self):
        for reasoning, allowance in ((False, 0), (True, 2048)):
            settings = ChatSettings.for_mode("reversals", reasoning, seed=7)
            self.assertEqual(settings, ChatSettings(1024, allowance, 7))
            self.assertEqual(settings.generation_args, {
                "max_new_tokens": 1024 + allowance, "do_sample": True,
                "temperature": 0.6, "top_k": 20, "top_p": 0.95,
            })

    def test_reversal_limits_leave_instruction_pilot_unchanged(self):
        self.assertEqual(ChatSettings.for_mode("instruction", False, 7), ChatSettings(320, 0, 7))
        self.assertEqual(ChatSettings.for_mode("instruction", True, 7), ChatSettings(320, 1024, 7))

    def test_late_close_allows_full_answer_without_moving_historical_prefix(self):
        settings = ChatSettings.for_mode("reversals", True, 7)
        tokenizer = Mock()
        tokenizer.decode.side_effect = lambda tokens, **kw: "".join(map(str, tokens))
        ids = [4] * 2047 + [6] + [1] * 1024 + [0]
        row = settings.response(tokenizer, ids, close_id=6, stops={9})
        self.assertEqual(row["first_160_tokens"], "4" * 160)
        self.assertEqual(row["answer_start"], 2048)
        self.assertEqual(row["final_answer"], "1" * 1024)
        self.assertEqual(len(row["generated_ids"]), 3072)
        self.assertEqual(settings.limit([4] * 2048 + [6], 6), 2048)

    def record(self, ids, reasoning=4):
        tokenizer = Mock()
        tokenizer.decode.side_effect = lambda tokens, **kw: "".join(map(str, tokens))
        return ChatSettings(3, reasoning, seed=7).response(tokenizer, ids, close_id=6, stops={9})

    def test_same_answer_allowance_and_no_batch_padding(self):
        off = self.record([1, 2, 3, 0], reasoning=0)
        on = self.record([4, 6, 1, 2, 3, 0, 0])
        self.assertEqual(off["final_answer"], "123")
        self.assertEqual(on["final_answer"], off["final_answer"])
        self.assertEqual(on["answer_start"], 2)
        self.assertEqual(on["generated_ids"], [4, 6, 1, 2, 3])
        self.assertEqual(on["answer_status"], "truncated")
        self.assertEqual(off["answer_start"], 0)

    def test_closing_at_limit_preserves_answer_and_eos(self):
        row = self.record([4, 4, 4, 6, 1, 9, 0])
        self.assertEqual(row["generated_ids"], [4, 4, 4, 6, 1, 9])
        self.assertEqual(row["final_answer"], "1")
        self.assertEqual(row["answer_status"], "eos")

    def test_exhausted_reasoning_or_empty_answer_never_becomes_advice(self):
        for ids in ([4, 4, 4, 4, 6, 1], [4, 9, 0], [4, 6, 9]):
            row = self.record(ids)
            self.assertIsNone(row["final_answer"])
            self.assertEqual(row["answer_status"], "no-final-answer")

    def test_first_160_total_tokens_are_separate_from_the_answer(self):
        row = self.record([4] * 160 + [6, 1, 9], reasoning=200)
        self.assertEqual(row["first_160_tokens"], "4" * 160)
        self.assertEqual(row["final_answer"], "1")
