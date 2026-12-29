"""Keyword rules for the mock LLM.

" plan " matches the whole word, " risk" the start of a word, "churn" any part of the text.
"""

import re

# without any of these words or a customer name, the question is out of scope
OUR_TOPICS = [
    "customer", "account", "churn", "risk", "retention", "retain", "renew", "login", "usage", "ticket", "payment",
    "discount", "polic", "playbook", "support", "credit", "training", "email", "draft", "seat", "contract",
    "subscription", "instal", "suspen", "escalat", "adoption", "changed", "trend",
]  # fmt: skip

RULE_QUESTION_STARTS = [" how ", " when ", " may ", " can ", " is ", " are ", " do ", " does ", " must "]
LIST_WORDS = [" which ", " what ", " top ", " list ", " show ", " highest ", " riskiest ", " most "]
RISK = [" risk", "churn", " why ", "likely", " leave ", "cancel"]
CHANGE = [
    "chang", "trend", " last ", " past ", "recent", "compared", "usage", "login", "activity", "declin",
]  # fmt: skip
PROFILE = [
    "profile", " plan ", "contract", "renew", " mrr ", " pay", "seat", "contact", "tell me about", "overview",
    "who is", "details", "industry",
]  # fmt: skip
POLICY = [
    "polic", "playbook", "discount", "credit", "suspen", "allowed", "approval", "escalat", "instal", "refund",
    "procedure", "how quickly", "how often", "how soon", "how long", "how many days", "when should", "when may",
    "when must", "when can",
]  # fmt: skip
RECOMMEND = [" action", "what should we do", "what should i do", "next step", "recommend"]
KEEP_CUSTOMER = [" keep ", " save ", " retain ", " help "]

WRITE_WORDS = [" draft ", " write ", " compose ", " prepare "]
MESSAGE_WORDS = [" email ", " mail ", " message ", " draft ", " action ", " offer ", " invitation "]
SEND_STARTS = [" send ", " email ", " contact ", " draft "]

UNCLEAR_CUSTOMER = ["this customer", "this account", "what changed", " their ", " they "]

# an action named in the question wins over the automatic choice
ACTION_KEYWORDS = {
    "training_session": ["training", "onboarding"],
    "payment_assistance": ["payment", "invoice", "billing"],
    "renewal_offer": ["renewal", "renew "],
    "support_escalation": ["escalat", "support"],
    "check_in_call": ["check in", " call "],
}


def simplify(question: str) -> str:
    # "Why is Acme at-risk?" -> " why is acme at risk "
    words = re.findall(r"[a-z0-9]+", question.lower())
    return " " + " ".join(words) + " "


def contains_any(text: str, keywords: list[str]) -> bool:
    return any(keyword in text for keyword in keywords)


def starts_with_any(text: str, keywords: list[str]) -> bool:
    return any(text.startswith(keyword) for keyword in keywords)


def names_customer(text: str, context: dict) -> bool:
    if context["customer"] is None:
        return False
    first_word = context["customer"]["name"].lower().split()[0]
    return first_word in text


def is_our_topic(text: str, context: dict) -> bool:
    return contains_any(text, OUR_TOPICS) or names_customer(text, context)


def asks_for_draft(text: str) -> bool:
    if contains_any(text, WRITE_WORDS) and contains_any(text, MESSAGE_WORDS):
        return True
    return starts_with_any(text.replace(" please ", " ", 1), SEND_STARTS)


def asks_for_action(text: str) -> bool:
    if contains_any(text, RECOMMEND):
        return True
    return text.startswith(" how ") and contains_any(text, KEEP_CUSTOMER)


def asks_for_high_risk_list(text: str, context: dict) -> bool:
    # not for "Must we call high risk customers?" or "Is Acme at risk?"
    if starts_with_any(text, RULE_QUESTION_STARTS) or names_customer(text, context):
        return False
    if " who " in text and contains_any(text, [" leave", " churn", " risk"]):
        return True
    asks_for_list = contains_any(text, LIST_WORDS) or "high risk" in text
    about_customers = contains_any(text, [" customers ", " accounts "])
    return asks_for_list and about_customers and contains_any(text, RISK)


def needs_customer(text: str, context: dict) -> bool:
    if context["customer"]:
        return False
    if context["unknown_customer"] or context["candidates"]:
        return True
    return contains_any(text, UNCLEAR_CUSTOMER) or asks_for_draft(text)


def plan_tools(question: str, context: dict) -> list[str]:
    # the first rule that fits wins, so the order matters
    text = simplify(question)
    has_customer = context["customer"] is not None

    if not is_our_topic(text, context):
        return []
    if asks_for_high_risk_list(text, context):
        return ["get_high_risk_customers"]
    if has_customer and asks_for_draft(text):
        return ["get_customer_profile", "predict_churn", "search_knowledge_base", "draft_retention_action"]
    if has_customer and asks_for_action(text):
        return ["get_customer_profile", "predict_churn", "search_knowledge_base"]
    if needs_customer(text, context):
        return []
    if contains_any(text, POLICY) or not has_customer:
        return ["search_knowledge_base"]

    # one question can need several tools
    tools = []
    if contains_any(text, CHANGE):
        tools.append("get_customer_trends")
    if contains_any(text, RISK):
        tools.append("predict_churn")
    if contains_any(text, PROFILE):
        tools.append("get_customer_profile")
    return tools


def choose_action(text: str, profile: dict) -> str:
    for action, keywords in ACTION_KEYWORDS.items():
        if contains_any(text, keywords):
            return action

    # same order as in the playbooks: support and payment problems first
    metrics = profile["metrics"]
    resolution_hours = metrics["avg_resolution_hours"] or 0  # empty without tickets
    if metrics["negative_tickets_90d"] >= 2 or resolution_hours > 48:
        return "support_escalation"
    if metrics["failed_payments_90d"] >= 1:
        return "payment_assistance"
    if metrics["login_change_pct"] <= -30:
        return "training_session"
    if metrics["seat_utilization"] < 0.5 or metrics["feature_usage_score"] < 40:
        return "training_session"
    if metrics["days_to_renewal"] <= 45:
        return "renewal_offer"
    return "check_in_call"
