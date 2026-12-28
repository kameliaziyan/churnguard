# ChurnGuard

ChurnGuard helps a Customer Success manager **find customers who may leave, understand why, and prepare a retention email that a human must approve**.

It is a full-stack portfolio project, developed with Claude Code. All customer data is synthetic.

**Built with:** Python, FastAPI, SQLAlchemy, PostgreSQL + pgvector, pandas, scikit-learn, React, Docker

## What it does

- **Dashboard:** shows the customers with the highest churn risk and the reasons.
- **Agent:** answers questions about customers and company policy.
- **Drafts:** a person approves or rejects each email draft. The app never sends emails.

Example questions for the agent:

1. "Which customers are at highest churn risk this month, and why?"
2. "What changed for customer Acme in the last 30 days?"
3. "What retention action fits this customer according to company policy?"
4. "Draft an email to this customer, but do not send it without my approval."

## How it works

```mermaid
flowchart LR
    CSV[Customer data] --> ETL[Clean data and build features]
    ETL --> DB[(PostgreSQL + pgvector)]
    DB <--> ML[Churn model]
    DOCS[Policy documents] --> RAG[Split and embed]
    RAG --> DB

    UI[React] <--> API[FastAPI]
    API <--> DB
    API <--> AGENT[Agent loop]
    AGENT <--> LLM[OpenAI or mock]
    AGENT <--> TOOLS[6 tools]
    TOOLS <--> DB
```

When you ask a question:

1. The app finds which customer you mean.
2. The LLM (or the mock) chooses a tool, for example "get customer profile" or "search the policy documents".
3. The code checks the input, runs the tool and returns the result.
4. Steps 2 and 3 repeat until there is an answer, with a limit of 6 steps.
5. You see the answer with its evidence and sources.

## Run it

You need Docker (with Compose), Python 3.12, Node.js 22.12 or newer, and `make`.

```bash
make install     # install the packages
make setup       # start the database, create the data, train the model, index the documents
make backend     # terminal 1: API on http://localhost:8000/docs
make frontend    # terminal 2: app on http://localhost:5173
```

Run `make help` to see all commands.

## Mock mode and OpenAI mode

By default the app runs in **mock mode**: free, offline, and no API key needed.
Keyword rules replace the LLM, so questions should be similar to the examples above.

To use a real LLM, copy `.env.example` to `.env`, set `OPENAI_API_KEY`, run `make index` and restart the backend.
In this mode the model chooses the tools and writes the answers, and customer data
from tool results is sent to OpenAI.

**Not tested yet:** OpenAI mode was tested only against a fake server, not the real API.

## Results

**Churn model:** random forest, tested with 5-fold cross-validation. The same customer is never in both the training and the test data.

| Metric | Value |
|---|---|
| ROC-AUC | 0.825 |
| Precision for "high risk" | 34% |
| Recall for "high risk" | 51% |

Only 6% of the rows are customers who left, so the "high risk" list is about five times better than a random choice. It still misses about half of them.

The data is synthetic, and I adjusted the simulation once during development to make the timing of churn more realistic. These numbers show that the pipeline works. They do not predict results for a real company.

**Agent:** all 30 test questions pass in mock mode. The questions and the keyword rules were written together, so this shows that nothing is broken, not that the mock understands free language.

## Design decisions

- **The LLM does not write SQL.** It can only choose from six fixed tools, and the code checks every input.
- **A human approves every draft.** This does not depend on the prompt: there is no code that sends email.
- **Read-only access.** Every tool except the one that saves drafts uses a database session that cannot change data.
- **No data from the future.** The features for a date use only events from before that date, so the model cannot cheat.
- **The risk score is a ranking.** A score of 0.80 does not mean an 80% chance of leaving.

## Limitations

- There is no login, so do not put the app on the public internet.
- There are no database migrations. A real project would use Alembic.

## Project structure

```
backend/app/
  etl/        clean the data and build features
  ml/         train the model, predict and explain
  rag/        split, embed and search the policy documents
  services/   database queries
  tools/      the six agent tools
  agent/      the agent loop, safety checks, mock and OpenAI
  api/        REST endpoints
backend/tests/
frontend/src/
data/         data generator and policy documents
evals/        test questions for the agent
```

## Tests

`make test` runs 121 automated tests, and `make evals` runs the 30 agent questions.