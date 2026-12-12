# Instructions for Reviewing Statutory-Basis Annotations

Thank you for agreeing to conduct this review. This document contains all instructions needed to complete the task.

## 1. Overview

Items in the official driver-license written-examination question bank are accompanied by provisions that we annotated as the "statutory basis for the correct answer" (the **Cited Provisions** column in the sheet). Your sole task is to **independently determine** whether each annotation is valid. To preserve the independence of the review, we do not disclose how the items were selected; this can be explained after the review is complete.

- Materials: one of the two files assigned to you, either `expert_subset_90.csv` (90 items) or `expert_subset_60.csv` (60 items)
- Images for image-based items: the `expert_images/` folder (filename = item number)

## 2. Decision Procedure: Two Questions per Item

For each item, examine the **question, options, and correct answer**, and then make the following decisions in order.

**Q1. Can the correct answer to this item be derived from the provisions in the Cited Provisions column alone?**

- **Yes**: enter `Yes` in the Q1 column, leave Q2 blank, and proceed to the next item.
- **No**: enter `No` in the Q1 column and continue to Q2.

**Q2. (Only when Q1 is No) Are the cited provisions nevertheless related to the topic of the item?**

- **Yes**: enter `Yes` in the Q2 column (the provisions are relevant but insufficient to derive the correct answer).
- **No**: enter `No` in the Q2 column (the provisions are irrelevant or incorrect).

### Detailed Decision Criteria

- **Scope of review = correct options only**: Determine only whether the cited provisions support the content of the correct option or options. For example, if option 4 is correct, decide whether the provisions govern option 4; you do not need to identify statutory support showing why the other options are incorrect. For items with two correct answers, review both correct options.
- **Negatively worded items** (e.g., "Which is not correct?" or "Which does not apply?"): The keyed option contains an incorrect statement. Mark Q1 as Yes if the cited provisions establish that the statement is incorrect.
- "Can be derived" means that the elements determining the correct answer, such as a numerical threshold, duty, prohibition, penalty, period, or exception, are **directly prescribed** by the cited provisions.
- **Differences in citation format are acceptable**: Mark Q1 as Yes when the substance is the same despite differences such as citing an article rather than an article and paragraph, using an abbreviated rather than official statute name, or formatting an appended table differently.
- If **multiple provisions** are cited, they must collectively cover **all** elements needed to determine the correct answer for Q1 to be Yes.

## 3. Examples

| | Situation | Decision |
|---|---|---|
| Example 1 | An item asks for the threshold for punishment for drunk driving (correct answer: blood alcohol concentration of at least 0.03%), and the cited provision, Article 44(4) of the Road Traffic Act, directly states that threshold. | Q1 = **Yes** |
| Example 2 | An item asks for the number of penalty points imposed for a traffic-signal violation, but the only cited provision is Article 5 of the Road Traffic Act, which establishes the general duty to obey traffic signals. The provision is relevant, but the number of penalty points is prescribed in Appended Table 28 under Article 91 of the Enforcement Rule. | Q1 = **No**, Q2 = **Yes** |
| Example 3 | An item concerns locations where stopping or parking is prohibited, but the cited provision is unrelated, confuses the Enforcement Decree with the Enforcement Rule, or does not exist. | Q1 = **No**, Q2 = **No** |

## 4. Applicable Law

- Apply the **law currently in force**, using the Korean Law Information Center (https://www.law.go.kr).
- Enter the date of your review in the **Review Date** column (e.g., `2026-07-22`).
- If you determine that a statutory amendment has changed the correct answer itself, record that observation in the **Notes** column separately from your Q1 and Q2 decisions.

## 5. Optional Fields and Special Item Types

- **Suggested Provision (optional)**: If Q1 is No and you know the provision that directly supplies the correct basis, you may enter it. This is optional; completing Q1 and, when applicable, Q2 is sufficient.
- **Image items** (type = photo/illustration or traffic sign): Open the file identified in the **Image File** column from the `expert_images/` folder and consider it together with the item.
- **Video items** (type = video; no more than three items): Review the question text, correct answer, and cited provisions without the video. If a decision is not possible, enter `Cannot determine` in the Notes column.
- For any other ambiguous item, enter your best decision and explain the reason in the Notes column.

## 6. Completing and Returning the Review

1. Open the CSV file in Excel; it has been saved to prevent Korean characters from being corrupted.
2. For every item, complete Q1, Q2 when applicable, and the Review Date. Suggested Provision and Notes are optional.
3. When finished, save the completed file as an **Excel workbook (`.xlsx`)** and return it. Re-saving it as CSV may corrupt Korean characters.

Please contact the requester with any questions. Thank you.
