# weight-space-cannot-stop

Ask Qwen3.5-0.8B for cos 0° with its reasoning switched on. Within the first 1,100 characters it writes the answer, 1. Then it checks the answer, and checks it again, 286 times round the same loop, until it reaches its limit of 32,768 tokens with no answer written. With its reasoning switched off, the same model answers in 470 tokens and is right. With reasoning on, it runs out of tokens like this on 92% of MATH-500 answers.

MIT CSAIL's post [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) reports that GPT-6 Astra, editing this model's weights by hand with no training, raised its MATH-500 score from 7.9 to 48.1. This repository replicates that edit, asks what it changes, and tries to do better by the same means.

The edit holds up: rebuilt bit for bit, it scores 51.2 in our pipeline. But the unedited model with its thinking switched off, at the same token limit, scores 50.2, and on MATH-500 we cannot tell the two apart. The edit's gain there sits in the answers that used to run out. We were not the only ones to find this. Several groups ran the same control independently, among them [Steering Out of the Loop](https://arxiv.org/abs/2611.38097) and a [preregistered check](https://arxiv.org/abs/2612.05890), and the paper's section on concurrent work lists them all.

The tie is narrower than it sounds. At the model card's own setting for text, thinking off drops to 45.6, and on GSM8K, MMLU-Pro and IFEval the edit stays ahead (68.0 against 57.8 on GSM8K).

So this repository is mostly about what comes after that. With no weight change at all and the reasoning left on, cutting the reasoning where it starts to loop, forcing the answer and holding "Wait" down at decoding scores 56.1, above the edit. A penalty on "Wait" written into one neuron, computed in closed form, takes the edit to 59.6, about what the same penalty does at the sampler. A second neuron, meant to end stuck reasoning, adds nothing we could establish, and read token by token it mostly stays silent. A program that searches for such edits ranks Astra's two layers first by itself, and on a second looping model finds only the same penalty. The whole story is in the paper, [paper/weight_space_edits.pdf](paper/weight_space_edits.pdf), also on Zenodo at [doi.org/10.5281/zenodo.25061477](https://doi.org/10.5281/zenodo.25061477).

The repository is about 6,400 lines of Python in 51 files, with the per-problem marks of every benchmark run and each of the 29 edits as an exact diff against the public weights. The edits were computed by Claude, the way Astra computed the post's, which is why the folder is called claude_edit. The study is finished, and nothing here trains a model.

## install

The two checks in the quick start need only Python 3.12 or later: no packages, no model, no GPU.

Rebuilding an edit needs numpy and the public base model:

```
python3 -m venv venv
venv/bin/pip install numpy huggingface_hub
venv/bin/hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir models/base
```

Running the model needs Linux, a CUDA GPU, the environment every run used, and Astra's edited model beside the base:

```
venv/bin/pip install -r evidence/packages.txt
venv/bin/hf download RikiyaT/Qwen3.5-0.8B-weight-space-programming --revision d1671a178705bcab7644806d23c535517f35723b --local-dir models/edited
```

## quick start

Print the paper's benchmark table from the stored marks:

```
python3 claude_edit/final_table.py
```

```
| Benchmark | Base (post) | Astra (post) | Astra (our run) | Thinking off (32,768) | Editor | Astra + Wait neuron | Stacked | ...
| MATH-500 | 7.9 | 48.1 | 51.2 | 50.2 | 56.8 | 59.6 | 61.6 | +10.4 (1.0) | +5.5 (1.1) |
| GSM8K | 13.8 | 67.1 | 68.0 | 57.8 | 66.1 | 71.5 | 70.7 | +2.7 (0.8) | -1.9 (0.9) |
```

Then every MATH-500 run of the decoding controls, each paired by problem against the edits and thinking off:

```
python3 analysis/decoding_report.py math500
```

```
Astra's edit                 n 500  score  51.2  | vs unedited, thinking on: +42.8 (1.7)  | vs thinking off:  +1.0 (1.2)  | ...
thinking off                 n 500  score  50.2  | vs unedited, thinking on: +41.8 (1.6)  | vs Astra's edit:  -1.0 (1.2)  | ...
unedited, -4, forced, box    n 500  score  56.1  | vs unedited, thinking on: +47.6 (1.7)  | vs Astra's edit:  +4.9 (1.2)  | ...
```

A number in brackets is a paired standard error, in points.

## rebuild an edit

The authors' own script rebuilds an edit from its diff and checks the sha256 of every tensor. For the stacked edit (Astra's two layers plus our two neurons):

```
venv/bin/python evidence/release_code/apply_edit.py models/base/model.safetensors-00001-of-00001.safetensors evidence/edits/s2_t50 /tmp/stacked
```

```
model.language_model.layers.15.mlp.down_proj.weight: rebuilt (sparse, 65,260 entries changed), hash OK
...
5 tensors -> /tmp/stacked
```

The same command rebuilds Astra's edit from upstream/edit_p50c, and any of the 29 edits in evidence/edits, which evidence/edits/INDEX.tsv lists with their hashes.

To see how the neurons are computed, read claude_edit/neurons.py and claude_edit/design.py. Each neuron is three vectors solved in closed form. Run on another machine, design.py gives the same gate and up rows bit for bit, and output columns that differ in a handful of their 1,024 entries, in the lowest bits, because the linear solver is not the same everywhere. The diffs are the exact record.

## what is where

| Folder or file | What is in it |
|---|---|
| claude_edit/ | The hand edit. forward.py is the forward-pass tool every practice pass went through, with the same limits Astra had. The detector*.py files fit the detectors, neurons.py and design.py build the neurons, and passes/ holds every practice pass, counted in passes/ledger.jsonl. |
| auto_edit/ | The automatic editor. loop.py runs the rounds, edits.py decides from stored answers, engine.py runs the model. |
| evaluate_controls.py, evaluate_loop_close.py, other_eval.py | The control runs around the authors' evaluate.py, the loop closer replayed on stored answers, and our rebuilt MMLU-Pro, GPQA and IFEval graders. |
| analysis/ | The scripts behind the paper's tables, and the checks run on the weights. |
| jobs/ | The Slurm job scripts of the cluster runs. |
| paper/ | The paper's source and PDF. paper/figures/figure_data.py writes the data behind its figures from the stored results. |
| results_local/ | Each run's per-problem marks and scores, copied from the results/ folder the jobs wrote. |
| texts_local/ | The MMLU-Pro and IFEval prompts the non-math runs used. |
| post_logs/ | The authors' evaluation logs for the unedited model and Astra's 50-pass edit. |
| upstream/ | The authors' evaluation code and Astra's edit, unchanged. |
| evidence/ | The edit diffs, the package list, the authors' diff scripts, the rules and predictions written before each run (preregistered.md), and the authors' release set beside ours, kind by kind (release_comparison.md). |
| practice/ | The practice problems: MATH train, GSM8K train and AIME. None of them is in a benchmark. |

## how the runs were made

Every model run went through Slurm on a GPU cluster, and each job wrote its marks and texts under results/RUN/. We keep the job scripts as the record of how each run was made. They will not run as they are on another machine, because they expect four things in the project folder:

- the environment, packed as venv.tar by jobs/setup.sbatch;
- the authors' exp8_math folder from their release (github.com/RikiyaT/lm_understand-logs), with upstream/mathqa.py placed at weightenv/lmo/tasks/mathqa.py, where their evaluate.py imports its grader from;
- the two models of the install section;
- the benchmark files under data/bench/, which prep_benchmarks.py writes.

What each one runs:

- jobs/eval.sbatch runs the authors' evaluate.py on the math sets, and jobs/other.sbatch runs other_eval.py on MMLU-Pro, GPQA Diamond and IFEval.
- jobs/gpu.sbatch runs any other script that needs the model: claude_edit/forward.py for one practice pass from a request in claude_edit/requests/, and auto_edit/loop.py for the editor's whole loop inside one job.
- claude_edit/build_edits.sbatch builds a family of edits on the CPU.
- jobs/controls.sbatch runs evaluate_controls.py: thinking off at each sampling, the penalties on repeated tokens, and the modes that keep every MATH-500 text.
- jobs/loop_close.sbatch runs the loop closer on those texts.
- jobs/cpu.sbatch runs what needs no GPU: the checks on the weights in analysis/, and the graders of the answers stated in cut reasoning and of the forced box.

Every model other than the two downloads is the base with an edit folder of tensors written over it.

## answer texts

The answer texts are 3.4 GB unpacked, so they live outside this repository, in one archive on Zenodo, [weight-space-cannot-stop-texts.tar](https://doi.org/10.5281/zenodo.25061157) (0.4 GB, gzipped files at the same paths as here). Unpack it beside the project folder, copy its contents in, and unzip them in place:

```
tar -xf weight-space-cannot-stop-texts.tar
cp -R weight-space-cannot-stop-texts/. weight-space-cannot-stop/
find weight-space-cannot-stop -name '*.gz' -exec gunzip {} +
```

What the archive holds:

- for the benchmark runs made with the authors' evaluate.py, the first 20 problems of each shard, about a quarter of each set, as in the authors' own runs;
- for the MATH-500 reruns behind the finishing table and the loop closer, all 2,000 answers;
- for the IFEval and MMLU-Pro runs that saved texts, every sample;
- every practice answer of the hand edit, in full, and the editor's answers for its start and final models on Qwen3.5-2B;
- the arrays the neurons were designed from.

The correctness mark of every benchmark answer, kept or not, is in this repository.

## what is not here

We would rather say this plainly than have you look for it.

- The outputs of five runs stayed on the cluster and are in neither place: the wrong-answer test, the hidden-state reads the detectors were fitted on, the 1,024-problem practice runs, and the editor's answers on Qwen3.5-0.8B and on DeepSeek-R1-Distill-Qwen-1.5B. Their numbers in the paper come from the log each run wrote as it finished.
- GPQA Diamond's questions, and the answers written to them, are left out, as in the authors' release. The per-question marks are kept by question id.
- No person has checked our reading of the authors' logs. The paper's appendix points each fact to its file, so you can.

## license

The code is under the MIT License, and everything else made for this study is under CC BY 4.0. The authors' files in upstream/, evidence/release_code/ and post_logs/ keep their own license. See LICENSE.
