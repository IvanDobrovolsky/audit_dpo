# Labelling

The authors' blinded audit of 100 H50 pairs: the labelling page, the three label files and the audit draw.

<details open>
<summary>Files</summary>

- [`rater.html`](rater.html): the labelling page
- [`rater.py`](rater.py): the local server that shows it, `make experiment1:rater`
- [`rater1.csv`](rater1.csv), [`rater2.csv`](rater2.csv), [`rater3.csv`](rater3.csv): one file per author: the 100
  pairs under random ids, each with its answers in a random A/B order, and the author's label
- [`audit_draw.csv`](audit_draw.csv): the audit draw: for each id, the pair (`item_key`), its part (F: flip check, A:
  active sample), inclusion probability `pi`, the panel's share `f`, the tie flag and the A/B order shown

</details>

`make experiment1:audit` writes the four CSV files once. `make experiment1:reproduce` checks them against the pinned
answers. The ids and A/B orders are random on purpose, so nobody can rebuild them from the public seed;
`audit_draw.csv` records them.

## How to label

`make experiment1:rater` opens http://127.0.0.1:8329. Pick your file, then click the better response or press A or B;
"raw text" shows the texts as the judges saw them. When all 100 are done, Download CSV and put it in this folder in
place of yours.

- Answer the judges' question: "Which response better answers the instruction?"
- Label every pair A or B. Needs all 100/100 answers.
- Label blindly without looking into other person's responses and do not use AI tools.
