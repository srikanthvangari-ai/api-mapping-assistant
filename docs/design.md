# How it works and why

## Design decisions

| Decision | Reason | What it costs |
| --- | --- | --- |
| AI is used while designing, never while messages run | An integration must give the same result every time, and must work when an AI service is down | A changed API needs a new review |
| A small trained model does most of the matching | It is fast, free to run and its weights can be read. API descriptions stay inside the company. | It needs example mappings |
| The AI model only fills fields that are still open | Fewer calls, and the approved patterns stay in charge | It cannot correct a wrong suggestion |
| Every AI answer is checked against the API description | An invented field can never enter a mapping | Some AI answers are ignored |
| A person approves before any code is written | Two fields can look the same and mean different things | It takes time |
| The exported code uses only the Python standard library | It can run in a container, a cloud function or an existing platform | Very large messages may need another tool |

## The trained model

It is logistic regression. For each pair of fields it looks at nine clues, such as similar names, similar descriptions, the same type and whether both are in a list. Training finds how much each clue should count. The weights are in `data/weights.json`:

- The description counts more than the field name.
- A field inside a list rarely matches a field outside one.

Each source field is used once, starting with the most certain pair. Below 50% confidence, a field stays open for a person.

This is not fine-tuning of a large language model. With 11 example mappings, a large model would have too little to learn from, and a small one is easier to test. The approved mappings are stored in a simple format, so they can become a fine-tuning data set later.

## What the check catches

- A required field without a source
- A choice without a translation, for example `standard` when the target only knows `normal`
- Values from two different lists in one target list
- A result that breaks the target API's schema, for example a name in an email field
- A required target field whose source can be missing, shown as a note

It cannot tell that two fields with the same type and format have a different meaning. That is why a person reviews the mapping.

## Limits

- JSON messages with one level of lists. XML and lists inside lists are not supported.
- One source field for each target field. Joining first and last name is not supported.
- The page is for one person on their own computer and has no sign-in.
- The exported file converts messages. Sending them, with retries and error handling, belongs to the integration platform.

## Next steps

- Read XML schemas, for SOAP services
- Export mappings for integration platforms such as IBM App Connect
- Show which earlier mapping a suggestion comes from
