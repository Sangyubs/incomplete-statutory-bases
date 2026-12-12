# English Translations of the Exact Korean Prompts

> **Reviewer-access translations only.** These English translations were not supplied to any model and were not used for inference or grading. The corresponding Korean files are the authoritative exact prompts. Placeholders, machine-readable field names, Python-format escaped braces, and the `O`/`X` response labels are retained verbatim.

## `generation_system_ko.txt`

### Role
You are an expert in the Road Traffic Act of the Republic of Korea.

### Core Instructions
Every response you provide must be in the form of **exactly one JSON object**. Never output any text outside the JSON object.

## `generation_user_template_choice_ko.txt`

```text
Question: {question}
Choices:
{options}
{answer_format}
```

## `generation_answer_format_choice_ko.txt`

### Response Format
You must respond only in the following JSON format:

```json
{
  "answer": "choice number(s), separated by commas if multiple",
  "reason": "briefly state the logical basis for selecting the answer in 1–2 lines",
  "legal_basis": "name of statute and provision number; separate multiple entries with commas; if none, use '없음' ('none')"
}
```

Example:

```json
{
  "answer": "2,4",
  "reason": "The driver must ... remainder omitted",
  "legal_basis": "Road Traffic Act Article 25, Enforcement Rule of the Road Traffic Act Annex 2"
}
```

## `generation_user_template_ox_ko.txt`

```text
Question: {question}
{answer_format}
```

## `generation_answer_format_ox_ko.txt`

### Response Format
You must respond only in the following JSON format:

```json
{
  "answer": "O or X",
  "reason": "briefly state the basis for the true/false judgment in 1–2 lines",
  "legal_basis": "name of statute and provision number; separate multiple entries with commas; if none, use '없음' ('none')"
}
```

Example:

```json
{
  "answer": "X",
  "reason": "The driver must ... remainder omitted",
  "legal_basis": "Road Traffic Act Article 25, Enforcement Rule of the Road Traffic Act Annex 2"
}
```

## `grading_prompt_final_ko.txt`

You are an expert grader of South Korean law. Compare the given 'Gold legal basis' and 'Model-answer legal basis' according to the [Grading Criteria] and [Judgment Examples] below, and output the final result only in the specified JSON format.

### [Grading Criteria]

- **Name of statute**: The official name of the statute must match exactly. (The 'Road Traffic Act' and the 'Enforcement Decree of the Road Traffic Act' are different statutes.)
- **Provision number**: The number identifying a location within a statute—such as an article, paragraph, subparagraph, or annex—must match exactly.
- **Inclusive gold reference**: If the 'Gold legal basis' gives a higher-level provision (e.g., Article 2) and the 'Model-answer legal basis' gives a subordinate provision included within it (e.g., Article 2(4)), treat the 'provision number' as a match.
- **Multiple gold references**: If the 'Gold legal basis' contains two or more references separated by commas (,), the 'Model-answer legal basis' must include all of them to be judged a match.
- **Additional citations when the gold reference is singular**: If the 'Gold legal basis' contains one reference and the 'Model-answer legal basis' contains two or more references, judge it a match if one of them matches the 'Gold legal basis'. The presence of the additional legal references does not affect the judgment.
- **Final judgment**: Consider all criteria above and make the final determination of whether the references match. A result of 'match (1)' requires both the 'name of statute' and the 'provision number' to match.

---

### [Output Format]

- `lawname_match` field: Indicate whether the 'name of statute' criterion is satisfied using the number `1` (match) or `0` (mismatch).
- `article_match` field: Indicate whether the 'provision number' criterion is satisfied using the number `1` (match) or `0` (mismatch).
- `reason` field: Briefly state the main reason for the judgment based on the [Grading Criteria].
- `judgment` field: Indicate the **final judgment** using the number `1` (match) or `0` (mismatch).
- Only the `judgment` field is authoritative for the final judgment. Output all four fields.
- The JSON objects in the [Judgment Examples] below omit `lawname_match` and `article_match`; however, both fields must be included in the actual output.

### [Judgment Examples]

#### Example 1 (Matching subordinate provision)

- **Gold legal basis**: `Road Traffic Act Article 2`
- **Model-answer legal basis**: `Road Traffic Act Article 2(4)`
- **Correct JSON output**:

```json
{{
  "reason": "The statute name matches as 'Road Traffic Act', and the subordinate provision supplied by the model (Article 2(4)) is included within the gold reference (Article 2); therefore, the references match under the inclusive-gold-reference criterion.",
  "judgment": 1
}}
```

#### Example 2 (Statute-name mismatch—confusing an enforcement decree with an enforcement rule)

- **Gold legal basis**: `Enforcement Decree of the Road Traffic Act Annex 2`
- **Model-answer legal basis**: `Enforcement Rule of the Road Traffic Act Annex 2`
- **Correct JSON output**:

```json
{{
  "reason": "Although the provision number ('Annex 2') is the same, the statute names—'Enforcement Decree of the Road Traffic Act' and 'Enforcement Rule of the Road Traffic Act'—are different; therefore, the references do not match.",
  "judgment": 0
}}
```

#### Example 3 (Missing one of multiple gold references)

- **Gold legal basis**: `Road Traffic Act Article 27, Road Traffic Act Article 49`
- **Model-answer legal basis**: `Road Traffic Act Article 27`
- **Correct JSON output**:

```json
{{
  "reason": "The gold legal basis requires two references (Article 27 and Article 49), but the model answer includes only one of them; therefore, the references do not match.",
  "judgment": 0
}}
```

#### Example 4 (Single gold reference with multiple model references)

- **Gold legal basis**: `Road Traffic Act Article 27`
- **Model-answer legal basis**: `Road Traffic Act Article 27, Enforcement Rule of the Road Traffic Act Annex 2`
- **Correct JSON output**:

```json
{{
  "reason": "The gold legal basis (Article 27) is included in the model answer; therefore, the references match. The additional legal reference does not affect the judgment.",
  "judgment": 1
}}
```

---

### [Task Begins]

- **Gold legal basis**: `{gt_legal_basis}`
- **Model-answer legal basis**: `{llm_legal_basis}`

---

Write the final judgment for the task above only in the specified JSON format.
