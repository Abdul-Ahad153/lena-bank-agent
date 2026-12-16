# Lena: an agentic onboarding assistant for a business bank

Lena opens business current accounts and processes working-capital loans through one chat. An open-weight LLM decides what to do next by calling tools. Plain Python code does the validation, credit maths and compliance checks, and a human officer decides the exceptions.

![A completed working-capital loan, with the journey on the left, the chat in the middle and the agent trace on the right](docs/loan-journey.png)

> **This is a proof of concept.** Trellis Business Bank, its customers, the registries (GSTN, MCA21, CKYC, UIDAI) and core banking are all simulated. No real bank or government system is contacted. Don't enter real Aadhaar, PAN or bank details.

## Try it in two minutes (no GPU, no API key)

Without an LLM connected, the built-in workflow planner drives the conversation, so you can see every journey on an ordinary laptop.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python lena_server.py --backend scripted
```

Open http://localhost:8000, click **Talk to Lena** and start a case. **Autopilot** is on by default: it plays the customer and the bank officer, and finishes a case in about a minute. Turn it off to play the customer yourself.

## What it handles

| | Current account | Working-capital loan |
| --- | --- | --- |
| **Sample customer** | Kaveri Precision Components, Coimbatore | Brightleaf Organics LLP, Hyderabad |
| **Collect** | Business lookup by GSTIN or PAN, documents | Account Aggregator consent, GST returns, financial statements |
| **Check** | CKYC, Aadhaar eKYC, video KYC, sanctions and PEP screening, risk rating | Cash-flow analysis, 12 credit policy rules, limit assessment |
| **Finish** | Services, e-signature, account opened | Offer, Key Facts Statement with APR, e-signature, limit live |

You can also start a blank chat and describe any business in your own words.

Each scenario can be run with a twist that breaks the happy path:

- **PEP match:** a possible politically exposed person goes to a Compliance officer.
- **Past loan delay:** a policy rule fails and the case goes to a credit officer.
- **Stale document:** an out-of-date document is rejected and requested again.

## How it works

```mermaid
flowchart LR
    U[Customer message] --> P[Planner computes<br/>next best step]
    P -->|hint| L[LLM picks a tool<br/>or replies]
    L --> G{Tool allowed<br/>at this stage?}
    G -->|yes| T[Run tool]
    G -->|no| L
    T -->|result| L
    T --> W[Show widget<br/>or reply]
    L -.->|error or stall| F[Planner runs<br/>the step itself]
    F --> W
    T -->|exception| O[Bank officer<br/>decides]
    T --> A[(Hash-chained<br/>audit log)]
```

The design question was how to let a small local model run a regulated process without trusting it with the regulated parts.

- **The LLM never does the maths.** Ratios, limits, pricing and APR come from deterministic functions. The model calls them and explains the result.
- **Tools are scoped by stage.** There are 31 tools, but the model only sees the few that make sense at the current step. A call to anything else is refused.
- **Stages complete on facts.** Exit criteria are checked in code, so the model cannot talk its way past KYC.
- **There is always a fallback.** If the model errors, stalls or replies without acting, the planner runs the next step.
- **People decide exceptions.** Compliance and credit escalations wait in an ops console for an officer.
- **Aadhaar numbers are not kept.** They go through a dedicated widget, are checked with the Verhoeff algorithm, and only the last four digits stay in the case.
- **The audit log is tamper-evident.** Each row stores the SHA-256 of the previous hash plus its own contents, so editing an old row breaks the chain.

## Run it with a real LLM

### Google Colab (free T4 works, larger GPUs get larger models)

1. Upload [`Lena_Bank_Agent_Colab.ipynb`](Lena_Bank_Agent_Colab.ipynb) to [Colab](https://colab.research.google.com).
2. Choose **Runtime → Change runtime type → GPU**.
3. Run the cells in order. They install Ollama, pull the models, start the server and print a link.

The notebook picks models by GPU memory:

| GPU memory | LLM | Vision model |
| --- | --- | --- |
| 70 GB or more | `qwen3:32b` | `qwen2.5vl:7b` |
| 20 GB or more | `qwen3:14b` | `qwen2.5vl:7b` |
| 14 GB or more | `qwen3:8b` | `qwen2.5vl:3b` |
| 7 GB or more | `qwen3:4b` | `qwen2.5vl:3b` |

The link is public by default. Set `DEMO_PASSCODE` in Step 1 before sharing it.

### Local Ollama

```bash
ollama pull qwen3:8b
ollama pull qwen2.5vl:3b
python lena_server.py --backend ollama
```

### Any OpenAI-compatible API

Set these, then run `python lena_server.py --backend openai`:

```bash
export LENA_OPENAI_BASE_URL="https://your-provider/v1"
export LENA_OPENAI_API_KEY="your-key"
export LENA_OPENAI_MODEL="your-model"
export LENA_OPENAI_VLM_MODEL="your-vision-model"
```

Every setting in the `CONFIG` class can be overridden the same way, as `LENA_<FIELD>`.

## Testing

```bash
python lena_server.py --smoke
```

This runs offline in about 10 seconds. It completes 7 scenarios in each of 3 modes, 21 full journeys in total:

| Mode | What it proves |
| --- | --- |
| `scripted` | The workflow completes with no LLM |
| `mock` | The full tool-calling loop works |
| `chaos` | Journeys still finish when the model times out, calls forbidden tools, sends bad arguments or talks without acting |

It also checks the GSTIN, PAN and Aadhaar validators, including 300 single-digit errors and 300 adjacent-digit swaps, plus rejected OTPs and mistyped IDs. The mock modes test the guardrails, not how well a particular LLM performs.

## Project layout

```
lena_server.py                 Back end in 12 sections: validators, sandbox registries,
                               document AI, credit engine, tools, workflow, agent loop, API
lena_static/index.html         Website, chat workspace, agent trace and ops console
Lena_Bank_Agent_Colab.ipynb    Builds and runs the same app on a Colab GPU
docs/                          Screenshots
```

`lena_server.py` and `index.html` are generated from the notebook's cells. If you change one, change the other.

**Stack:** Python, FastAPI, SQLite, Ollama (Qwen3 and Qwen2.5-VL), PyMuPDF, vanilla JavaScript.

## Limitations

- Sessions live in memory, so a server restart ends any open case.
- The only access control is one shared passcode, and it is off by default. The ops console has no separate officer login.
- Rates, fees and credit rules are illustrative, not a lender's actual policy.
- With no vision model connected, sample documents use their known values instead of being read.

<details>
<summary>More screenshots</summary>

![The bank website](docs/website.png)
![A completed current account](docs/account-journey.png)

</details>
