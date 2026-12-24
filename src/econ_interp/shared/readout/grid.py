"""Next-token grid measurement, including the atomic two-step SEU turn."""
from econ_interp.shared.guards import Blocked
from econ_interp.shared.models.adapters import tokenize
from econ_interp.shared.readout.choice import batch_score
from econ_interp.shared.readout.teacher_forced import encode_candidates
from econ_interp.shared.response_protocol import GRID_PROTOCOL, empty_prefill, validate_ce_tokens, annotate_ce_readout


def is_grid(row):
    return row.get("response_protocol") == GRID_PROTOCOL and (
        "option_ids" in row or row.get("response_format") == "single_token_amount_code")


def prepare(tokenizer, row, config, *, history=None):
    encoding = tokenize(tokenizer, row, config, assistant_prefill=empty_prefill(row), history=history)
    menus = encode_candidates(tokenizer, encoding["text"], row["candidates"], config.leading_space) if row["candidates"] else []
    validate_ce_tokens(tokenizer, row, encoding, menus)
    if is_grid(row):
        encoding["answer_menu"] = True
        if row.get("response_format") == "single_token_amount_code":
            encoding["label_ids"] = [m["input_ids"][-1] for m in menus]
    if row.get("grid_branches"):
        encoding["grid_branches"] = []
        for branch in row["grid_branches"]:
            branch_history = append_answer(history or [], row, branch["first_label"])
            current = tokenize(tokenizer, branch, config, assistant_prefill=None, history=branch_history)
            encoding["grid_branches"].append({**current, "answer_menu": True, "prompt_id": branch["id"]})
    return encoding, menus


def maximum_length(encoding, menus):
    return max([len(encoding["input_ids"]), *(len(m["input_ids"]) for m in menus),
                *(len(b["input_ids"]) for b in encoding.get("grid_branches", []))])


def append_answer(history, row, answer):
    return [*history, {"role": "user", "content": row["body"].removesuffix("\nAnswer:")},
            {"role": "assistant", "content": answer}]


def next_history(history, row, response):
    if not row.get("grid_branches"):
        return append_answer(history, row, response)
    answers = response.split()
    branch = next((b for b in row["grid_branches"] if answers and b["first_label"] == answers[0]), None)
    if len(answers) != 2 or branch is None or answers[1] not in branch["labels"]:
        raise Blocked("Invalid committed two-step response")
    return append_answer(append_answer(history, row, answers[0]), branch, answers[1])


def score_batch(model, rows, encodings, menus, pad, device, batch_size=1, *, branch_batches=None):
    """Return one canonical distribution per rendered presentation."""
    if batch_size < 1 or not (len(rows) == len(encodings) == len(menus)) or not all(map(is_grid, rows)):
        raise ValueError("Complete declared grid batch required")
    results = []
    for start in range(0, len(rows), batch_size):
        results.extend(batch_score(model, encodings[start:start+batch_size], pad, device))
    branches = [(i, b) for i, enc in enumerate(encodings) for b in enc.get("grid_branches", [])]
    if branch_batches is None:
        branch_batches = (branches[i:i+batch_size] for i in range(0, len(branches), batch_size))
    scored = [[] for _ in rows]
    for batch in branch_batches:
        for (i, _), value in zip(batch, batch_score(model, [enc for _, enc in batch], pad, device)):
            scored[i].append(value)
    return [_result(row, enc, menu, root, children)
            for row, enc, menu, root, children in zip(rows, encodings, menus, results, scored)]


def _result(row, encoding, menus, first, children):
    if row.get("response_format") == "single_token_amount_code":
        token_logprobs = first["label_log_probabilities"]
        result = annotate_ce_readout({"candidates": row["candidates"], "trajectory_ids": [m["id"] for m in menus],
            "summed_log_probabilities": token_logprobs, "token_log_probabilities": [[p] for p in token_logprobs],
            "probabilities": first["conditional_probabilities"]}, row)
        return {**result, "steps": [{**first, "prompt_id": row["id"], "labels": row["candidates"],
                                     "label_options": [m["candidate"] for m in menus]}]}

    first_step = {**first, "prompt_id": row["id"], "labels": row["labels"], "label_options": row["label_options"]}
    steps = [first_step]
    if "grid_branches" in row:
        if not len(children) == len(row["grid_branches"]) == 11:
            raise Blocked("SEU readout requires every first-step branch")
        by_option = {}
        answers = {}
        for i, (branch, result, enc) in enumerate(zip(row["grid_branches"], children, encoding["grid_branches"])):
            if enc["prompt_id"] != branch["id"]:
                raise Blocked("SEU branch encoding does not bind its prompt")
            steps.append({**result, "prompt_id": branch["id"], "first_label": branch["first_label"],
                          "labels": branch["labels"], "label_options": branch["label_options"]})
            for option, label, conditional in zip(branch["label_options"], branch["labels"], result["conditional_probabilities"]):
                by_option[option] = first["conditional_probabilities"][i] * conditional
                answers[option] = f"{branch['first_label']} {label}"
    else:
        by_option = dict(zip(row["label_options"], first["conditional_probabilities"]))
        answers = dict(zip(row["label_options"], row["labels"]))
    if set(by_option) != set(row["option_ids"]):
        raise Blocked("Incomplete menu option mapping")
    return {"option_ids": row["option_ids"], "probabilities": [by_option[v] for v in row["option_ids"]],
            "letter_answers": [answers[v] for v in row["option_ids"]], "steps": steps}
