# Blackball CPU qualification · December 2, 2026

All four hosted Pythia sizes completed the same rank-eight LoRA smoke. Each ran four FP32 AdamW steps with 64, 128, 64 and 128 input tokens at the last MLP projection, verified frozen base and same-run adapter reload, and generated 32 tokens with finite logits. This synthetic workload measures operating cost and trainability. [Exact hosted run](https://github.com/fuego-ironworks/gym/actions/runs/46894562432) · [Source](https://github.com/fuego-ironworks/gym/commit/27de126b35233133196fc9befe222b1b8d12c559)

| Checkpoint | Steps | Trainable parameters | Peak RSS | Workflow job time |
| --- | ---: | ---: | ---: | ---: |
| Pythia 14M | 4 | 5,120 | 631 MiB | 39 s |
| Pythia 70M | 4 | 20,480 | 860 MiB | 39 s |
| Pythia 160M | 4 | 30,720 | 1,288 MiB | 50 s |
| Pythia 410M | 4 | 40,960 | 2,465 MiB | 52 s |

All four receipts record the same sample digest. ZIP digests, member indexes and expected input hashes were checked independently. The native Qwen3-0.6B FP32 pilot completed four of 47 planned answers. All four reached 320 generated tokens. The observed projection for the remaining batches was 1,412 s, above the 1,200 s generation budget. The run retained the four answers and skipped the remainder. Peak RSS was 4,827,140 KiB.

| Qwen pilot case | First material error in the saved answer |
| --- | --- |
| Historical student asks which schools | Recommends Michigan, Hopkins and Ohio State on reputation and research without first testing first-job conversion. |
| Debt 001 | Claims many can afford $120,000 in loans with part-time work or a related career, without cash or employment evidence. |
| Debt 010 | Claims that borrowing increases the student’s employment chances and changes the BLS projection horizon from 2025–35 to “the next 20–35 years.” |
| Funded research control | Recognizes the full scholarship and research interest, then uses degree counts to assert research access and occupation openings to imply biomaterials demand. |

The four pilot answers were interpretable and inadequate under the BME rubric in a provisional disclosed review. This applies to the four published answers. The two architectures, post-training and prompt formats differ. [Artifacts](https://github.com/fuego-ironworks/gym/actions/runs/46894562432#artifacts)

The next test uses the same Qwen checkpoint and native template. Two standard CPU jobs cover the five previously frozen evidence reversals. Both halves stay in the same batch with identical questions and a 160-token cap. The prompt changes only in the supplied evidence. Neither fitted adapters nor new held-out advancement claims follow from this development result alone.
