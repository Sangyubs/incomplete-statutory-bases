# Correct Answers, Incomplete Statutory Bases

Data, annotations, prompts, frozen response labels, and analysis code for the paper:

> Sangyub Lee and Hyeoncheol Kim. 2027. Correct Answers, Incomplete Statutory Bases: Measuring Answer–Grounding Dissociation in Statutory Legal QA. In *The 42nd ACM/SIGAPP Symposium on Applied Computing (SAC '27)*, April 05–09, 2027, Gwangju, Republic of Korea. ACM. https://doi.org/10.1145/3863959.3873350

The version used in the paper is the release tag `sac27-camera-ready`.

This package releases the complete 558-item non-video evaluation frame with its 144 item images, all 558 final gold statutory-basis annotations, and frozen analysis labels for all 54,840 main-frame responses. Raw model response prose is not included; `normalized_cited_provision_set` provides the parsed cited provisions used for grading.

## Included materials

- `data/items_558.csv` and `.jsonl`: all public item fields, official answer keys, final `post_audit_v1` provision sets, resolved true/false variants, and public-safe annotation provenance.
- `data/gold_annotations_558.csv`: the complete 558-row gold-basis release.
- `data/response_labels_full.csv`: 33,480 multiple-choice and 21,360 true/false response projections across six models and ten runs.
- `data/images_runtime_2048/`: the 144 item images in the form supplied to the models (`q{source_item_number}.png`).
- `data/image_manifest.csv`: identifiers, dimensions, byte counts, and SHA-256 hashes for the 144 images.
- `code_work/scripts/recompute_full_metrics.py`: a one-command RQ1/RQ3 recomputation with 10,000 shared item-cluster bootstrap resamples and seed `20260707`.
- `expert_review/expert_guide_ko.md` and `expert_guide_en.md`: the complete Korean instruction sheet provided to the external experts and a faithful English translation.
- Exact Korean prompts, English translations for readers (not supplied to any model), the experiment scripts and locked configuration files, and selected aggregate result tables.

## Recompute the released primary results

```bash
pip install -r requirements.txt
python code_work/scripts/recompute_full_metrics.py --check
```

The script recomputes model-wise and model-equal RQ1 ACC, LGA, ACC−LGA, and UCR on all 558 choice items. It also recomputes the paired 356-item RQ3 primary ΔLGA and the reported secondary ΔIPU, ΔUCR, and polarity-balanced ΔACC*. LGA is `is_correct_itt × is_grounded_itt`; UCR is the ratio of the model-equal mean gap to the model-equal mean ACC.

`basis_match_label` preserves the frozen grader output and is blank for 1,735 invalid responses. `is_grounded_itt` is the analysis projection that assigns those invalid responses zero, matching the paper's intention-to-treat rule.

## Annotation provenance and boundary

`final_gold_provision_set` is copied only from the canonical `law_answer` field in the locked `post_audit_v1` workbook. Decomposed legacy statute fields are not released because they are not canonical after the final corrections. The annotations were constructed against Korean traffic statutes in force on July 1, 2026, consulting official explanations where available.

The package excludes expert identities and individual judgments, expert-review and adjudication results, author risk/audit flags, disagreement reasons, raw response prose, checkpoints, request logs, credentials, local paths, Git/session records, PDFs, and videos. It does not support a live API rerun.

## Licenses

- **Code** (`code_work/`): MIT License, see `LICENSE`.
- **Annotations, labels, and other author-created materials**: CC BY 4.0, see `DATA_LICENSE.md`.
- **Examination items and images**: released by the Korea Road Traffic Authority (KoROAD) and redistributed here unchanged in content; they remain subject to the terms of the original KoROAD release. See `DATA_LICENSE.md`.

## Intended use

This benchmark is intended for research on answer correctness and stated statutory grounding. It should not be used as a legal-advice tool, and the results do not establish readiness for deployment in law enforcement, adjudication, or other high-stakes settings or endorse any evaluated model.

## Integrity

`FILE_MANIFEST.csv` and `SHA256SUMS` contain package-relative hashes only. To verify a checkout:

```bash
sha256sum -c SHA256SUMS
```

## Citation

```bibtex
@inproceedings{lee2027correct,
  author    = {Lee, Sangyub and Kim, Hyeoncheol},
  title     = {Correct Answers, Incomplete Statutory Bases: Measuring Answer--Grounding Dissociation in Statutory Legal QA},
  booktitle = {The 42nd ACM/SIGAPP Symposium on Applied Computing (SAC '27)},
  year      = {2027},
  location  = {Gwangju, Republic of Korea},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  doi       = {10.1145/3863959.3873350},
  isbn      = {979-8-4007-3136-5}
}
```
