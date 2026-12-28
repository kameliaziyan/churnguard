"""Text templates of the mock LLM. Every number in an answer comes from a tool result."""

from app.agent.guardrails import insufficient_answer
from app.agent.mock_rules import choose_action, is_our_topic, needs_customer, simplify
from app.agent.schemas import AgentAnswer, Source

ACTION_LABELS = {
    "check_in_call": "Schedule a check-in call",
    "training_session": "Offer a free training session",
    "support_escalation": "Start a support escalation",
    "payment_assistance": "Offer payment assistance",
    "renewal_offer": "Prepare a renewal conversation",
}


def write_answer(question: str, context: dict, results: dict) -> AgentAnswer:
    """`results` contains the result of every tool that ran. They tell us which template to use."""
    if not results:
        return answer_without_tools(question, context)
    if "draft_retention_action" in results:
        return draft_answer(results)
    if "get_high_risk_customers" in results:
        return high_risk_answer(results["get_high_risk_customers"]["customers"])
    if "search_knowledge_base" in results and "predict_churn" in results:
        return action_answer(question, results)
    if "search_knowledge_base" in results:
        return policy_answer(results["search_knowledge_base"]["results"])
    return customer_answer(results)


# --- Helpers ---


def answered(summary: str, evidence: list[str], sources: list[Source], action: str | None) -> AgentAnswer:
    return AgentAnswer(
        status="answered", summary=summary, evidence=evidence, sources=sources, recommended_action=action
    )


def insufficient(reason: str) -> AgentAnswer:
    return insufficient_answer(f"I don't have enough data to answer this. {reason}")


def get_sources(chunks: list[dict]) -> list[Source]:
    return [Source(title=chunk["title"], section=chunk["section"]) for chunk in chunks]


def get_reasons(prediction: dict) -> list[str]:
    return [factor["description"] for factor in prediction["factors"]]


# --- One function per type of answer ---


def answer_without_tools(question: str, context: dict) -> AgentAnswer:
    text = simplify(question)
    if context["unknown_customer"]:
        return insufficient(f"I can't find a customer called '{context['unknown_customer']}'.")
    if context["candidates"]:
        names = ", ".join(candidate["name"] for candidate in context["candidates"])
        return insufficient(f"Your question matches several customers: {names}. Please ask about one of them.")
    if needs_customer(text, context):
        return insufficient("Which customer do you mean? Please add the name or select a customer.")
    if not is_our_topic(text, context):
        return out_of_scope_answer()
    return insufficient(
        "Offline mock mode did not understand the question. Try asking about the risk, recent changes, plan, "
        "policy, retention action or an email draft."
    )


def out_of_scope_answer() -> AgentAnswer:
    return AgentAnswer(
        status="out_of_scope",
        summary="That is outside of what I can help with. I can find customers at risk of churn, explain what "
        "changed, look up retention policy, and prepare email drafts for your approval.",
        evidence=[],
        sources=[],
        recommended_action=None,
    )


def high_risk_answer(customers: list[dict]) -> AgentAnswer:
    if not customers:
        return insufficient("No active customer is above the requested risk score.")

    evidence = []
    for customer in customers:
        reasons = "; ".join(get_reasons(customer)[:3])
        facts = f"risk {customer['risk_score']:.2f}, {customer['mrr']:.0f} EUR/month"
        evidence.append(f"{customer['name']} ({facts}): {reasons}")

    names = ", ".join(customer["name"] for customer in customers)
    summary = f"The {len(customers)} customers with the highest churn risk right now are: {names}."
    action = f"Start with {customers[0]['name']}: ask me which retention action fits."
    return answered(summary, evidence, sources=[], action=action)


def policy_answer(chunks: list[dict]) -> AgentAnswer:
    if not chunks:
        return insufficient("The playbooks do not cover this topic.")

    evidence = []
    for chunk in chunks:
        evidence.append(f"{chunk['title']} / {chunk['section']} (similarity {chunk['score']:.2f})")

    best = chunks[0]  # the search returns the best match first
    summary = f'{best["title"]}, section "{best["section"]}": {best["content"]}'
    return answered(summary, evidence, get_sources(chunks), action=None)


def action_answer(question: str, results: dict) -> AgentAnswer:
    prediction = results["predict_churn"]
    chunks = results["search_knowledge_base"]["results"]
    action = ACTION_LABELS[choose_action(simplify(question), results["get_customer_profile"])]

    summary = (
        f"{action} fits {prediction['name']} best. "
        f"The churn risk is {prediction['risk_level']} ({prediction['risk_score']:.2f})."
    )
    if chunks:
        summary += f" The playbook says: {chunks[0]['content']}"
    next_step = f"{action}. Ask me to draft the email if you agree."
    return answered(summary, get_reasons(prediction), get_sources(chunks), next_step)


def draft_answer(results: dict) -> AgentAnswer:
    draft = results["draft_retention_action"]
    prediction = results["predict_churn"]
    chunks = results["search_knowledge_base"]["results"]

    summary = (
        f'I saved draft #{draft["draft_id"]} for {draft["customer_name"]} with the subject "{draft["subject"]}". '
        "It is pending your approval. Nothing has been sent."
    )
    evidence = [f"Churn risk is {prediction['risk_level']} ({prediction['risk_score']:.2f})"]
    evidence.extend(get_reasons(prediction))
    next_step = f"Review draft #{draft['draft_id']} in the Drafts view and approve or reject it."
    return answered(summary, evidence, get_sources(chunks), next_step)


def customer_answer(results: dict) -> AgentAnswer:
    """The question may need trends, prediction and profile together. Each one adds its part."""
    sentences = []
    evidence = []
    action = None

    if "get_customer_trends" in results:
        trends = results["get_customer_trends"]
        sentences.append(describe_trends(trends))
        evidence.extend(list_changes(trends))

    if "predict_churn" in results:
        prediction = results["predict_churn"]
        name = prediction["name"]
        sentences.append(f"{name} has a {prediction['risk_level']} churn risk ({prediction['risk_score']:.2f}).")
        evidence.extend(get_reasons(prediction))
        if prediction["risk_level"] != "low":
            action = f"Ask me which retention action fits {name}."

    if "get_customer_profile" in results:
        profile = results["get_customer_profile"]
        sentences.append(describe_profile(profile))
        evidence.extend(list_contract_facts(profile))

    return answered(" ".join(sentences), evidence, sources=[], action=action)


def describe_trends(trends: dict) -> str:
    parts = []
    for change in trends["changes"]:
        if change["current"] != change["previous"]:
            metric = change["metric"].replace("_", " ")
            parts.append(f"{metric} went from {change['previous']} to {change['current']}")
    changes = ", ".join(parts) or "nothing changed"

    days = trends["days"]
    text = f"{trends['name']}: In the last {days} days compared with the {days} days before, {changes}."
    if not trends["comparison_is_reliable"]:
        text += " The customer joined during the earlier period, so this comparison is not reliable."
    return text


def list_changes(trends: dict) -> list[str]:
    lines = []
    for change in trends["changes"]:
        if change["current"] == change["previous"]:
            continue
        metric = change["metric"].replace("_", " ").capitalize()
        line = f"{metric}: {change['previous']} -> {change['current']}"
        if change["change_pct"] is not None:
            line += f" ({change['change_pct']:+.0f}%)"
        lines.append(line)
    return lines


def describe_profile(profile: dict) -> str:
    text = (
        f"{profile['name']} is a {profile['industry']} company in {profile['country']} on the {profile['plan']} "
        f"plan with {profile['seats']} seats, paying {profile['mrr']:.0f} EUR per month. "
        f"The contact is {profile['contact_name']}."
    )
    if profile["churned"]:
        text += f" This customer churned on {profile['churn_date']}."
    return text


def list_contract_facts(profile: dict) -> list[str]:
    metrics = profile["metrics"]
    if metrics is None:  # the customer has churned
        return []
    return [
        f"Contract renews in {metrics['days_to_renewal']} days",
        f"{metrics['active_users_30d']} of {profile['seats']} seats active in the last 30 days",
    ]
