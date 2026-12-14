"""Qwen3 chat formatting and per-response token limits for the CPU comparison."""

from dataclasses import dataclass


def chat_prompt(tokenizer, text, reasoning):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False, add_generation_prompt=True, enable_thinking=reasoning,
    )
    # In the pinned template only the disabled mode prefills the empty block.
    suffix = "<|im_start|>assistant\n" + ("" if reasoning else "<think>\n\n</think>\n\n")
    if not prompt.endswith(suffix):
        raise ValueError("Qwen chat template did not apply the requested reasoning mode")
    return prompt


@dataclass(frozen=True)
class ChatSettings:
    answer_limit: int
    reasoning_limit: int
    seed: int

    @classmethod
    def for_mode(cls, mode, reasoning, seed):
        # The separate 47-response instruction pilot retains its original limits.
        answer_limit, reasoning_limit = {
            "instruction": (320, 1024),
            "reversals": (1024, 2048),
        }[mode]
        return cls(answer_limit, reasoning_limit if reasoning else 0, seed)

    @property
    def generation_args(self):
        # Keep the pinned Qwen sampling distribution fixed across the two modes.
        return dict(max_new_tokens=self.total, do_sample=True, temperature=0.6,
                    top_k=20, top_p=0.95)

    @property
    def total(self):
        return self.reasoning_limit + self.answer_limit

    def answer_start(self, tokens, close_id):
        if not self.reasoning_limit:
            return 0
        try:
            return tokens.index(close_id, 0, self.reasoning_limit) + 1
        except ValueError:
            return None

    def limit(self, tokens, close_id):
        start = self.answer_start(tokens, close_id)
        return self.reasoning_limit if start is None else start + self.answer_limit

    def response(self, tokenizer, tokens, close_id, stops):
        # Shorter rows in a batch get padded until the last row finishes.
        tokens = tokens[:self.limit(tokens, close_id)]
        eos = next((i for i, token in enumerate(tokens) if token in stops), None)
        if eos is not None:
            tokens = tokens[:eos + 1]
        start = self.answer_start(tokens, close_id)

        def decode(ids):
            return tokenizer.decode(ids, skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False)

        answer = decode(tokens[start:eos]).strip() if start is not None else ""
        return {
            "reasoning": bool(self.reasoning_limit),
            "generated_ids": tokens,
            "stop": "eos" if eos is not None else "length",
            "output": decode(tokens),
            "first_160_tokens": decode(tokens[:160]),
            "answer_start": start,
            "final_answer": answer or None,
            "answer_status": ("no-final-answer" if not answer else
                              "truncated" if eos is None else "eos"),
        }
