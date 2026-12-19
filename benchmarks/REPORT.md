# Benchmark report: speech and latency

Measured from 15 to 19 December 2026. Unless stated otherwise, with the original Qwen3-4B model, before any fine-tuning.

After you stop talking, the assistant starts to answer in **1.44 s** (p50) and **2.14 s** (p95). All models together need at most **9.9 GB** of memory. When it has to use a tool, the typical wait is **1.64 s** and the slow case **3.11 s**. The measurements led to two changes: Parakeet replaced Whisper for speech recognition, and the LLM now reuses what it has already read.

| Target | Result | Met |
|---|---|---|
| End of speech to first audio, p50 under 2.5 s | 1.44 s | Yes |
| LLM time to first token, p50 under 500 ms | 52 ms alone, 83 ms in the full pipeline | Yes |
| LLM speed of at least 25 tokens/s | 86 tokens/s (p50) | Yes |
| Peak memory under 16 GB, all models loaded | 9.9 GB, 10.7 GB with tools | Yes |

p50 is the typical case: half the samples are faster. p95 is the slow case: 1 in 20 is slower.

**Test machine:** MacBook Pro, Apple M4 Pro, 24 GB, macOS 27.2.1, on mains power. mlx 0.32.5, mlx-lm 0.32.2, mlx-audio 0.6.10, mlx-whisper 0.4.3. Model revisions are in [models.lock.json](../models.lock.json).

## 1. End-to-end latency

48 spoken questions, in three conversations of 16 turns, were played into the real pipeline in real time. All 48 were answered.

| Stage | p50 | p95 |
|---|---|---|
| Detecting that the user has finished | 705 ms | 738 ms |
| Speech recognition (Parakeet) | 81 ms | 93 ms |
| LLM, time to first token | 83 ms | 538 ms |
| Rest of the first sentence, plus turning it into speech | 562 ms | 826 ms |
| **End of speech to first audio** | **1,443 ms** | **2,139 ms** |

The stage percentiles do not add up exactly to the total, because each is calculated separately.

- **The largest part is a deliberate wait.** The assistant waits for 0.7 s of silence before it decides that the user has finished. A shorter wait would speed up every reply, but would cut people off more often.
- **The three slowest replies (2.26 to 2.32 s) were all turn 14.** Section 2 explains why.

**Not covered:** the questions were spoken by a synthetic voice over faint noise. The delay of the microphone and speaker hardware is not included, so real use is slightly slower.

### With tools

Measured after the agent and its five tools were added. Each run has 48 spoken questions, and all were answered. The run without tools was repeated on the same day for a fair comparison.

| End of speech to first audio | Replies | p50 | p95 | Slowest |
|---|---|---|---|---|
| Phase 5 questions, no tools | 48 | 1,449 ms | 2,137 ms | 2,341 ms |
| Same questions, tools available but not used | 48 | 1,472 ms | 2,056 ms | 2,529 ms |
| New questions, reply used a tool | 27 | **1,639 ms** | **3,107 ms** | 3,765 ms |
| New questions, reply used no tool | 21 | 1,146 ms | 1,465 ms | 2,603 ms |

- **Having tools costs almost nothing in ordinary conversation.** Their descriptions make the prompt longer, but they are read once at start-up and stay in the cache.
- **Using a tool needs two LLM calls:** one to ask for the tool and one to answer with its result.
- **The slow turn 14 gets worse.** Tool results stay in the history, so there is more to read again after old turns are dropped. The slowest replies in both tool rows were turn 14, at up to 3.8 s.
- The two question sets differ, so rows 1 and 2 should not be compared with rows 3 and 4. The new questions have shorter answers.
- Saving a note was not measured, because its time depends on how fast the user says yes.

**Tool use is not reliable yet.** This run measures speed, not accuracy, but the replies show a weakness. 39 of the 48 new questions were meant for a tool and 27 used one. Of the other 12, two were misheard, and the rest were answered from earlier results or without the calculator. That is risky for things that change: late in a conversation the model gave the time without checking the clock. Improving this is a goal of the fine-tuning.

In the saved results, the reply text of turn 13 is empty. The replies were spoken and timed; a bug left them out of the record, and it has been fixed since.

### With the fine-tuned model (v2)

Measured on 2026-12-19, both models one after the other, tools available. Every run has 48 spoken questions, and all were answered.

| End of speech to first audio | Original, p50 / p95 | v2, p50 / p95 |
|---|---:|---:|
| Questions that mostly need a tool | 1,601 / 2,970 ms | 1,604 / 2,993 ms |
| Phase 5 questions, no tool needed | 1,536 / 2,059 ms | 1,279 / 2,001 ms |

- **v2 is not slower with tools.** In the 30 questions where both used one, the p50 was 1,682 ms for the original and 1,663 ms for v2.
- **It starts sooner on ordinary questions because it says less:** 10 words per reply instead of 36. In the 34 questions where neither used a tool, the p50 was 1,570 and 1,200 ms.
- **In the other 14 of these 48 questions, v2 searched files for no reason,** all in the conversation about cooking. Its slowest reply (4.2 s) was one of them. See the [evaluation report](../docs/EVALUATION.md#needless-tool-calls-in-everyday-conversations).
- Peak memory was 10.3 to 10.8 GB in all four runs.

## 2. LLM: reusing earlier turns

An LLM has no memory between calls, so every request contains the conversation so far. Reading it again each turn made the wait grow with the conversation. The engine now keeps the model's KV cache, its internal record of the text already read, and reads only the new message.

| LLM alone, 48 replies | Without cache | With cache |
|---|---|---|
| Time to first token, p50 | 891 ms | **52 ms** |
| Time to first token, p95 | 1,286 ms | 568 ms |
| Mean at turn 1 | 248 ms | 113 ms |
| Mean at turn 12 | 1,197 ms | 60 ms |
| Mean at turn 14 | 1,040 ms | 872 ms |
| Generation speed, p50 | 87.5 tokens/s | 86.2 tokens/s |

- **Turn 14 is still slow.** At most 12 exchanges are remembered. When that limit is passed, the oldest four are dropped, the start of the prompt changes, and the rest must be read again. Dropping them one at a time would cause this on every later turn.
- **Replies can be worded differently with the cache**, even at temperature 0. In a check against uncached runs, 42 of 48 replies differed. Reading a prompt in parts rounds differently from reading it at once, which can flip a near-tie between two words. Splitting a prompt without any cache reuse shifted the probabilities by a similar amount.

## 3. Text to speech

Kokoro alone needed 174 ms (p50) and 296 ms (p95) per sentence, over 60 sentences. That is about 3% of the length of the audio it produces.

## 4. Speech recognition: Whisper or Parakeet

Word error rate (WER) is the number of wrong, missing and added words divided by the number of words spoken. Lower is better. Both models heard exactly the same audio.

| Audio | Whisper Small | Parakeet 0.6B v2 | Difference, 95% interval (points) |
|---|---|---|---|
| Clean | 3.5% | **2.0%** | 1.1 to 1.9 |
| Kitchen noise, 20 dB | 3.6% | **1.9%** | 1.2 to 2.1 |
| Kitchen noise, 10 dB | 4.0% | **2.0%** | 1.4 to 2.5 |
| Kitchen noise, 0 dB | 4.8% | **2.1%** | 2.2 to 3.2 |
| Cafeteria noise, 20 dB | 3.8% | **1.9%** | 1.4 to 2.3 |
| Cafeteria noise, 10 dB | 4.6% | **2.3%** | 1.8 to 2.9 |
| Cafeteria noise, 0 dB | 14.8% | **6.9%** | 6.5 to 9.3 |
| Accented conversations | 25.5% | **17.3%** | 5.3 to 11.8 |

The dB value compares speech with noise: at 20 dB the noise is faint, at 0 dB it is as loud as the speech.

| | Whisper Small | Parakeet 0.6B v2 |
|---|---|---|
| Clips up to 5 s, p50 / p95 | 126 / 152 ms | **45 / 72 ms** |
| Peak memory, model alone | **1.5 GB** | 3.5 GB |

**Decision: Parakeet.** It made fewer errors in every condition and was faster. The cost is about 2 GB more memory, which fits the budget.

How far these numbers can be trusted:

- **The first seven rows favour Parakeet.** They use 320 LibriSpeech test-clean sentences (40 speakers). Parakeet was trained on recordings of other speakers from the same collection.
- **The conversations are the more important test.** They are 533 EdAcc clips of 15 speakers talking with friends. Parakeet did better in all nine accent groups, but with one to three speakers per group the data cannot say how well either model handles a particular accent.
- **Conversation is hard for both models.** Even the two mainstream US English speakers had a WER of 29% with Whisper and 22% with Parakeet.

### Replies to background voices

Parakeet also transcribes people talking nearby, and it gives no confidence score that could be used to reject them. The assistant therefore ignores speech more than 12 dB quieter than the user's recent turns. This table shows false replies in five minutes of cafeteria noise while nobody spoke to the assistant:

| Background compared with the user | Without the check | With the check |
|---|---|---|
| 25 dB quieter | 5 | 0 |
| 20 dB quieter | 16 | 0 |
| 15 dB quieter | 12 | 0 |
| 10 dB quieter | 7 | 7 |

Kitchen noise caused no replies at any level. The 12 dB limit was chosen from speech recordings before this test. With that limit, the check wrongly ignored the real speaker in 0 of 800 read sentences and 4 of 533 conversation clips. It cannot judge the first turn of a session, and it does not stop nearby voices that are almost as loud as the user.

### Silence and typing

In a live two-minute test with Parakeet, with nobody speaking and someone typing normally, the assistant gave no replies.

## 5. Interrupting the assistant

How long does it keep speaking after the user starts to talk? The whole assistant told a story in real time and was interrupted 40 times, each time by another LibriSpeech speaker. Target: p95 below 300 ms.

| Speech needed to interrupt | Stop time p50 | p95 | Slowest | Within 300 ms |
|---|---:|---:|---:|---:|
| 200 ms (first version) | 246 ms | 320 ms | 375 ms | 34 of 40 |
| **160 ms (in use)** | **180 ms** | **277 ms** | 313 ms | 39 of 40 |

The first version missed the target, so the setting was lowered and measured again with other sentences. All 80 interruptions worked. The LLM stopped using the GPU at most 67 ms after the stop; Kokoro first finishes its sentence, which took up to 288 ms.

Limits:

- The delay of the microphone and headphones is not included. It is larger with Bluetooth.
- The clock starts at the first 10 ms that are at most 20 dB quieter than the loudest part. The first rule, any sound above 2% of the peak, counted breaths and room noise before the first word in 12 of 40 clips. By that rule the p95 is 680 ms instead of 199 ms in the test of the detector alone (160 ms setting).
- Noise 15 dB quieter than the user stopped it 0 times in 5 minutes of kitchen sound and 2 times in 5 minutes of cafeteria sound, with every setting from 100 to 250 ms. Coughs and short words such as "mhm" were not tested.

## 6. What is still open

- The slow turn after old exchanges are dropped could be avoided by reading the shortened history while the user is listening.
- The end-of-turn wait will be looked at together with interruption, in Phase 13.
- Tool use needs its own accuracy test, on a frozen test set.
- Section 2 was measured without tools.

## 7. Repeat the measurements

Run these from the project folder, with the laptop plugged in and other heavy apps closed. Results are written to [results](results).

```bash
uv run python benchmarks/end_to_end.py --label mains
uv run python benchmarks/end_to_end.py --tools --label tools_chat
uv run python benchmarks/end_to_end.py --tools --label tools_used --questions benchmarks/latency_tool_conversations.json
uv run python benchmarks/latency.py llm --label prompt_cache_mains
VOICEAGENT_PROMPT_CACHE=false uv run python benchmarks/latency.py llm --label no_cache_mains
uv run python benchmarks/latency.py tts
```

The speech recognition tests need about 1.4 GB of test audio, which is not part of this repository:

```bash
mkdir -p data/raw/demand
curl -L --fail -o data/raw/test-clean.tar.gz https://www.openslr.org/resources/12/test-clean.tar.gz
curl -L --fail -o data/raw/demand/DKITCHEN_16k.zip "https://zenodo.org/records/1227121/files/DKITCHEN_16k.zip?download=1"
curl -L --fail -o data/raw/demand/PCAFETER_16k.zip "https://zenodo.org/records/1227121/files/PCAFETER_16k.zip?download=1"
uv run hf download edinburghcstr/edacc --repo-type dataset --revision d9ae7bd3 --include "data/test-00001-*" --include "data/test-00004-*" --include "data/test-00009-*" --local-dir data/raw/edacc

for step in whisper parakeet compare; do uv run python benchmarks/stt_accuracy.py $step; done
for step in whisper parakeet compare; do uv run python benchmarks/stt_accents.py $step; done
uv run python benchmarks/stt_false_turns.py
uv run python benchmarks/stop_time.py settings
uv run python benchmarks/stop_time.py live
```

**Test audio:** [LibriSpeech](https://www.openslr.org/12) (Panayotov et al. 2015, CC BY 4.0), [DEMAND](https://zenodo.org/records/1227121) (Thiemann et al. 2013, CC BY 4.0) and [EdAcc](https://groups.inf.ed.ac.uk/edacc/) (Sanabria et al. 2023, CC BY-SA). The raw EdAcc results contain its transcripts and are therefore not published here, only the summary.
