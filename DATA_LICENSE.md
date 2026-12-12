# Data License

This package contains two kinds of material with different terms.

## 1. Author-created materials — CC BY 4.0

The following are licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/):

- the statutory-basis annotations (`data/gold_annotations_558.csv` and the `final_gold_provision_set`, annotation-provenance, and true/false-variant fields of `data/items_558.csv` and `.jsonl`);
- the frozen response labels (`data/response_labels_full.csv`);
- the prompts and their English translations (`prompts/`);
- the expert-review instructions (`expert_review/`);
- the aggregate result tables, schemas, manifests, and documentation (`statistics/`, `provenance/`, `data/*.schema.json`, `data/field_schema.csv`, `data/image_manifest.csv`, and the top-level documentation files).

When using these materials, please cite the paper listed in `README.md`.

## 2. Examination items and images — original KoROAD terms

The examination content reproduced in `data/items_558.csv`, `data/items_558.jsonl`, and `data/images_runtime_2048/` (question text, options, official answer keys, situation descriptions, and item images) was publicly released by the Korea Road Traffic Authority (KoROAD) through the Korean Public Data Portal:

https://www.data.go.kr/data/15054986/fileData.do

The portal lists the permitted-use scope of this dataset as unrestricted ("이용허락범위 제한 없음"). This content is not covered by the CC BY 4.0 license above and remains subject to the terms of the original KoROAD release. The images are provided in the resized form supplied to the evaluated models.

## 3. Code — MIT License

The code under `code_work/` is licensed under the MIT License; see `LICENSE`.
