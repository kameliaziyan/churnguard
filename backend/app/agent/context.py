"""Find out which customer a question is about, before the LLM is called.

Tools need a customer id, but people write names. Normal code does this lookup, because it is more
reliable than an LLM.
"""

import re
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Customer


@dataclass
class CustomerRef:
    id: int
    name: str


@dataclass
class QuestionContext:
    customer: CustomerRef | None = None
    candidates: list[CustomerRef] = field(default_factory=list)  # the question names several customers
    unknown_customer: str | None = None  # looks like a customer, but is not in the database


def resolve_context(session: Session, question: str, selected_customer_id: int | None) -> QuestionContext:
    """A customer named in the question wins over the customer selected in the UI."""
    customers = load_customers(session)

    matches = find_by_name(customers, question)
    if len(matches) == 1:
        return QuestionContext(customer=matches[0])
    if len(matches) > 1:
        return QuestionContext(candidates=matches[:5])

    # "customer 12" or "customer #12"
    number = re.search(r"\bcustomer\s*(?:id|number)?\s*#?\s*(\d+)\b", question, re.IGNORECASE)
    if number:
        return context_for_id(customers, int(number[1]))

    # "customer Globex": the capital letter shows that this is a name, but we did not find it.
    # Say so, instead of silently answering about the selected customer.
    unknown_name = re.search(r"\b[Cc]ustomer\s+([A-Z]\w+)", question)
    if unknown_name:
        return QuestionContext(unknown_customer=unknown_name[1])

    if selected_customer_id is not None:
        return context_for_id(customers, selected_customer_id)
    return QuestionContext()


def load_customers(session: Session) -> list[CustomerRef]:
    rows = session.execute(select(Customer.id, Customer.name)).all()
    return [CustomerRef(row.id, row.name) for row in rows]


def find_by_name(customers: list[CustomerRef], question: str) -> list[CustomerRef]:
    question = question.lower()
    full_matches = [customer for customer in customers if customer.name.lower() in question]
    if full_matches:
        return full_matches

    # The first word is enough: "Acme" finds "Acme Corp".
    words = re.findall(r"\w+", question)
    return [customer for customer in customers if first_word(customer.name) in words]


def first_word(name: str) -> str:
    return name.lower().split()[0]


def context_for_id(customers: list[CustomerRef], customer_id: int) -> QuestionContext:
    for customer in customers:
        if customer.id == customer_id:
            return QuestionContext(customer=customer)
    return QuestionContext(unknown_customer=str(customer_id))
