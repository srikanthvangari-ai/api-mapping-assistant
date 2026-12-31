# API mapping assistant

Describe an integration in one sentence. The assistant finds the two APIs, suggests how their fields match, tests the result, and writes the code after you approve it.

![Mapping page with suggested matches between a web shop order and a parcel shipment](docs/mapping-page.png)

**Demo, 65 seconds.** It runs with the small trained model, without the optional AI model.

https://github.com/user-attachments/assets/7528dd93-697d-4868-97a5-edfe1fa564b0

## The problem

Connecting two business systems is mostly field mapping: `lines[].pieces` in one system is `items[].orderQuantity` in the other, and a price in cents must become a price in francs. Teams do this by hand in spreadsheets, for every new connection, although most of it repeats earlier work.

## Who can use it

| Situation | What the assistant does |
| --- | --- |
| An integration team connects a new partner or application | Prepares the first mapping, so the specialist reviews instead of starting from zero |
| A pre-sales engineer prepares a demo with the customer's own APIs | Turns two API descriptions into a working sample |
| A company replaces its ERP or CRM | Suggests the new mapping for each existing connection |
| A team wants to keep its mapping knowledge | Learns from every mapping that a person approves |

## How it works

```mermaid
flowchart LR
    U[Request in plain words] --> S[Search]
    V[(API descriptions in Qdrant)] --> S
    S --> M[Trained matching model]
    L[(Approved mappings)] --> M
    A[AI model, optional] -.fills open fields.-> R
    M --> R[Person reviews]
    R --> C[Check with a sample message]
    C -->|valid| P[Python integration]
    R -->|approved| L
```

1. **Search.** The request is compared with all API operations in a vector database.
2. **Match.** A small model, trained on earlier mappings, scores every pair of fields.
3. **Fill gaps.** If an AI model is configured, it proposes matches for the fields that are still open.
4. **Review.** A person corrects matches, sets fixed values and translates choices such as `express` to `EXP`.
5. **Check.** A sample message is converted and tested against the target API's own schema.
6. **Export.** The result is one Python file that runs on its own. It contains no AI, so the same input always gives the same output.

## Try it

**In the browser, nothing to install.** [![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/srikanthvangari-ai/api-mapping-assistant)

You need a free GitHub account. Select Create codespace and wait about two minutes. If you are asked, trust the folder. The project then starts by itself, and the message "Open in Browser" leads to the page.

**On your own computer.** Needs Python 3.11 or newer.

```
python -m venv .venv
.venv\Scripts\activate            (Windows)
source .venv/bin/activate         (Mac or Linux)
pip install -r requirements.txt
python -m app.main serve
```

Open http://127.0.0.1:8090, choose "Find the APIs", then "Suggest the mapping". Type `ZRH-1` for the one open field, and download the code.

With Docker:

```
docker build -t api-mapping-assistant .
docker run --rm -p 127.0.0.1:8090:8090 api-mapping-assistant
```

An AI model is optional. Copy `.env.example` to `.env` to use Mistral, another service with an OpenAI-style chat API, or Ollama on your own computer.

## Results

`python -m evals.run` tests 11 integrations with 96 target fields. Each one is tested with a model that never saw an example for that target API.

| Method | Matching fields found | Wrong suggestions |
| --- | --- | --- |
| Compare field names only | 31 of 86 | 13 |
| Trained model | 77 of 86 | 1 |

| Finding the APIs from a sentence | Both APIs right |
| --- | --- |
| Search by text only | 13 of 18 |
| Search by text and matching fields | 14 of 18 |

The API descriptions are made up and all have a clear sentence for each field. Real descriptions are often thinner, so expect lower numbers until the model has seen some of your own mappings.

## Use it with your own APIs

1. Put your OpenAPI files in `specs/`, one YAML file for each system.
2. Restart, map one connection on the page and approve it.
3. Run `python -m app.main train` to learn from everything approved so far.
4. Restart. The next connection starts from what you taught it.

| To change | Edit |
| --- | --- |
| How values are converted, for example a new unit | `app/convert.py`, and `CHANGES` and `choose_change` in `app/mapping.py` |
| Which clues the model uses | `CLUES` and `clues` in `app/matcher.py` |
| The kind of code that is exported | `export` in `app/mapping.py` |

## Read more

[How it works and why](docs/design.md) explains the design decisions, the trained model and the limits.

This is a personal project. All systems and data are made up.
