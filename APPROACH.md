\# Approach: Conversational SHL Assessment Recommender



\## 1. Architecture \& Design Choices

The service is built as a stateless FastAPI application (`app/main.py`) exposing `GET /health` and `POST /chat`, packaged in a lightweight `python:3.11-slim` Docker container listening on `0.0.0.0:$PORT`. Strict Pydantic models enforce the required response schema (`reply`, `recommendations` capped at 10 items, and `end\_of\_conversation`).



To prevent URL or product-name hallucinations, the agent uses \*\*ID-locked grounding\*\*: at startup, `app/catalog.py` loads all 377 Individual Test Solutions from `data/shl\_product\_catalog.json` into an in-memory dictionary indexed by integer IDs (`0`–`376`). The LLM outputs only integer IDs, and Python resolves the exact `name`, `link` (mapped to `url`), and `test\_type` codes (`A`, `B`, `C`, `D`, `E`, `K`, `P`, `S`) directly from the catalog.



\## 2. Retrieval Setup

Because the catalog contains 377 items, an in-memory hybrid lexical/semantic retriever provides sub-50ms search latency without external vector-store startup overhead:

\- \*\*Document representation:\*\* Each assessment is indexed using weighted product names, catalog `keys`, `job\_levels`, and full descriptions via `TfidfVectorizer(ngram\_range=(1, 2), sublinear\_tf=True)`.

\- \*\*Multi-facet query decomposition:\*\* `azure\_ai/Microsoft-Decision-1` extracts 1 to 3 focused search queries stripped of conversational filler (e.g., separating technical skills from behavioral requirements), plus target `test\_type` codes and `job\_levels`.

\- \*\*Round-robin interleaving \& boosting:\*\* Exact product names and alphanumeric codes (such as `OPQ32r` or `Java`) receive score boosts, and ranked lists across sub-queries are interleaved round-robin so both hard-skill (`K`) and behavioral (`P`/`C`/`B`) tests surface in the top 5 for `Recall@5`.



\## 3. Prompt Design \& Conversational Control

A two-stage pipeline handles multi-turn state across the 8-turn cap:

1\. \*\*Routing \& Intent Classification (`azure\_ai/Microsoft-Decision-1`):\*\* Classifies each turn into `clarify`, `recommend`, `refine`, `compare`, `refuse`, or `complete`. Vague Turn 1 queries trigger clarification (`recommendations: \[]`), while turns >= 5 trigger recommendation delivery so the agent does not stall near the 8-turn cap.

2\. \*\*Grounded Synthesis (`claude-haiku-5.5`):\*\* Generates concise replies and ranked candidate IDs strictly from the top retrieved catalog entries, preserving prior recommendations during refinements and answering comparisons solely from catalog metadata.



\## 4. What Didn't Work \& Iterative Improvements

\- \*\*Initial single-query TF-IDF pollution:\*\* Searching raw user turns caused conversational words like \*"hiring"\* to surface HR recruiter tests (\*Interviewing and Hiring Concepts\*) ahead of role-specific assessments. Adding a domain stopword filter removed this false positive.

\- \*\*Single-facet bias on hybrid roles:\*\* Queries like \*"Java developer who works with stakeholders"\* initially returned only technical (`K`) tests. Splitting queries into technical and behavioral facets and interleaving top results improved top-5 coverage across `K` and `P` categories.



\## 5. Evaluation \& Tools Used

\- \*\*Evaluation:\*\* Validated schema compliance, container configuration, and latency (`<1s` per turn) using `scripts/validate\_submission.sh` and multi-turn replay tests modeled on `sample\_cases/C1.md`–`C10.md` (covering vague turns, JD parsing, refinements, comparisons, and refusals).

\- \*\*AI Tools Used:\*\* Used an AI coding assistant to scaffold the FastAPI boilerplate, refine TF-IDF query decomposition, and draft this documentation, verifying all code and catalog mappings manually.

