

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

<!-- BEGIN threshold -->

## Grounded answers and the similarity-threshold guardrail

answer(question) retrieves with the best retriever from the comparison (hybrid + cross-encoder), builds the augmented prompt in prompts/rag_answer.txt and generates with Qwen2.5-0.5B-Instruct (greedy decoding). Before generating, if the top dense cosine similarity (1 - distance) is below the threshold, it returns exactly: `I don't have information about that. Please contact support.`

Sweep over the 16 golden questions and the 8 out-of-scope questions (data/oos_questions.json; 4 near-domain, 4 far-domain). Combined rate = (golden answered + out-of-scope refused) / 24.

| threshold | golden_answered | golden_answered_share | oos_refused | oos_refused_share | combined_rate |
|---|---|---|---|---|---|
| 0.2500 | 16/16 | 1.0000 | 4/8 | 0.5000 | 0.8333 |
| 0.3000 | 16/16 | 1.0000 | 4/8 | 0.5000 | 0.8333 |
| 0.3500 | 13/16 | 0.8125 | 5/8 | 0.6250 | 0.7500 |
| 0.4000 | 12/16 | 0.7500 | 7/8 | 0.8750 | 0.7917 |
| 0.4500 | 11/16 | 0.6875 | 7/8 | 0.8750 | 0.7500 |
| 0.5000 | 6/16 | 0.3750 | 7/8 | 0.8750 | 0.5417 |

Chosen threshold: **0.25** (highest combined rate; the lowest threshold wins ties).

Top dense similarity of each out-of-scope question:

| question | type | top_dense_similarity |
|---|---|---|
| Do you deliver to London? | near-domain | 0.3789 |
| What is the phone number of your head office? | near-domain | 0.3537 |
| How do I become a delivery rider for the app? | near-domain | 0.5180 |
| Which restaurants serve Italian food near me? | near-domain | 0.3371 |
| What is the capital of France? | far-domain | 0.1180 |
| Who won the cricket world cup in 2011? | far-domain | 0.0653 |
| How do I bake a chocolate cake? | far-domain | 0.0913 |
| Explain how photosynthesis works. | far-domain | 0.0208 |

<!-- END threshold -->

## My notes on the index and retrieval

### Chunking
The longest policy text is 130 characters and the longest indexed string ("<doc_id>: <text>") is 142 characters. A splitter with chunk size 300 keeps all 18 documents as one chunk, so every document is one chunk. I did not split them because each policy is one short, complete rule and splitting would cut a rule away from its policy id or from its conditions.

### Which retriever is best
Hybrid and hybrid with the cross-encoder both reach a Hit Rate at 3 of 0.875, better than dense which is 0.8125 and BM25 0.75. The cross-encoder version has the best MRR (0.863), so I use it for the assistant. One surprise is that the plain hybrid has a lower MRR (0.744) than dense alone (0.810) because the weak BM25 results pull some correct answers down the list.

### Failure analysis 1: missing exact term (Q13)
For "What does ZPOL-GC-04 say?" dense put the right policy at rank 10, because meaning-based search cannot match an identifier. BM25 put it at rank 1 because my tokeniser turns ZPOL-GC-04 into zpol, gc and 04, which appear in the indexed string. The hybrid fixed it (rank 2) and the cross-encoder made it rank 1.

### Failure analysis 2: vocabulary mismatch no retriever fixes (Q5)
For "The delivery partner is not picking up calls" the right policy says "the rider cannot be reached". The question uses different words, so BM25 found nothing useful and the best result was rank 5 from dense. No retriever got it into the top 3. A query rewrite (delivery partner -> rider, not picking up calls -> cannot be reached) or a synonym list would fix it.

### Extra observation (Q10 and Q1)
For Q10 BM25 missed because "complain" does not match "complaints" without stemming, but dense and the cross-encoder fixed it. The cross-encoder is not always better: for Q1 it moved the right policy from rank 3 to rank 7, probably because it was trained on web passages and not on this kind of policy text.


## My notes on the answers and the threshold

### Choosing the threshold
I tested six thresholds from 0.25 to 0.50. At 0.25 and 0.30 all 16 real questions were answered, but only 4 of the 8 out-of-scope questions were refused, so the combined rate was 0.833 for both. At 0.40 the assistant refused 7 of 8 out-of-scope questions but also refused 4 real questions, so the combined rate was 0.792. At 0.50 it refused 10 of the 16 real questions, so the rate fell to 0.542. I chose 0.25, because it has the highest combined rate and the rule says to take the lower threshold when two are tied.

### Why too high or too low is harmful
If the threshold is too low, the assistant answers questions that the policies do not cover, and it can make up an answer that a customer will trust. If it is too high, it refuses real policy questions and sends customers to support for no reason, so the assistant becomes useless.

### What the demo showed
The far-domain questions (capital of France, cake, cricket) were easy to refuse because their similarity was only 0.02 to 0.12. The near-domain questions were harder, with similarities of 0.34 to 0.52, which overlap with real questions (the lowest real question was 0.308). For "Do you deliver to London?" the similarity was 0.379, so at 0.25 it was not refused, and the model replied that it does not deliver outside India, which is not written in any policy. So the threshold guardrail alone cannot stop every invented answer.

I also saw a mistake in the generation step. For the cash question, retrieval found the right policy (ZPOL-PY-02, which says cash on delivery is not available above INR 3,000), but the small Qwen 0.5B model answered "Yes, you can pay cash". So retrieval worked and the model failed. I will check this kind of error in the judge and the failure table. A better fix would be a larger model or a stricter prompt that quotes the policy.


