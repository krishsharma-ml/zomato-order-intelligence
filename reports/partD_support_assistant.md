

<!-- BEGIN index -->
# Part D: support assistant

## Retrieval index

Each of the 18 help-centre documents is indexed as the string `<doc_id>: <text>` because customers quote policy identifiers. Longest document: **130 characters** for the policy text alone and **142 characters** for the indexed string. A recursive character splitter with chunk size 300 leaves all 18 documents as single chunks in both cases, so one document is one chunk.

Embeddings: all-MiniLM-L6-v2 with normalised vectors, same model for documents and queries; asserted dimension 384 and unit length within 1e-6. Store: persisted ChromaDB collection with cosine distance (similarity = 1 - distance), metadata category = the two letters after ZPOL-. **Collection count: 18.**

Metadata-filtered query (category RF only), query 'I never received a refund for a missing item':

| doc_id | similarity |
|---|---|
| ZPOL-RF-01 | 0.5946 |
| ZPOL-RF-03 | 0.4249 |
| ZPOL-RF-02 | 0.4181 |

<!-- END index -->

<!-- BEGIN retrieval -->
## Retrieval strategies

(a) dense cosine retrieval; (b) BM25 over tokens from re.findall(r'[a-z0-9]+', text.lower()), only documents with a positive score; (c) hybrid: reciprocal rank fusion of the top 10 of each, score = 1/(60 + rank_dense) + 1/(60 + rank_bm25); (d) the hybrid top 10 re-ordered by the cross-encoder cross-encoder/ms-marco-MiniLM-L-6-v2. Entries are the rank of the expected document within the top 10, or 'miss'.

| # | question | expected | dense | bm25 | hybrid | hybrid+cross-encoder |
|---|---|---|---|---|---|---|
| 1 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | 2 | 8 | 3 | 7 |
| 2 | How long until my cancelled order's money comes back? | ZPOL-RF-02 | 1 | 3 | 2 | 1 |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| 4 | My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | 5 | miss | 9 | 6 |
| 6 | UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| 8 | I want all my personal data erased | ZPOL-AC-01 | 1 | miss | 1 | 1 |
| 9 | How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | 1 | miss | 8 | 1 |
| 11 | I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| 12 | I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| 14 | Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | On which weekday do partners receive payouts? | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

Hit Rate at 3 and Mean Reciprocal Rank (1/rank, 0 for a miss), computed from the table above:

| retriever | hit_rate_at_3 | mrr |
|---|---|---|
| dense | 0.8125 | 0.8104 |
| bm25 | 0.7500 | 0.6224 |
| hybrid | 0.8750 | 0.7439 |
| hybrid+cross-encoder | 0.8750 | 0.8631 |

<!-- END retrieval -->
