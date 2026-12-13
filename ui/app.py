"""Streamlit chat client for the shopping assistant API.

A thin client: it signs in, sends messages, shows the turn's progress and approval requests
as they stream in, and renders the answer with product cards next to the cart. Each new answer
can be rated with thumbs and a comment.

Run with `streamlit run ui/app.py`; `UI__API_BASE_URL` says where the API is.
"""

import re
from collections.abc import Iterator
from datetime import UTC

import httpx
import streamlit as st
from pydantic import TypeAdapter

from shopassist.agents.events import (
    AgentStep,
    AnswerCompleted,
    ApprovalRequired,
    CartView,
    ChatMessage,
    ErrorEvent,
    Event,
    PendingApproval,
    ProductCard,
    StreamEvent,
    ToolCalled,
    TurnStarted,
)
from shopassist.config import Settings

EVENTS: TypeAdapter[StreamEvent] = TypeAdapter(Event)
# A turn may run for 60 s, and heartbeats arrive every 15 s while it does.
TIMEOUT = httpx.Timeout(10.0, read=90.0)
CARDS_PER_ROW = 3
_DOLLAR_OR_CODE = re.compile(r"(```[\s\S]*?```|`[^`\n]*`|\\\$)|\$")


class SignedOutError(Exception):
    """The API rejected the token (expired, or the server's key changed)."""


class APIError(Exception):
    def __init__(self, response: httpx.Response) -> None:
        super().__init__(_problem_detail(response))
        self.status = response.status_code


@st.cache_resource
def api() -> httpx.Client:
    return httpx.Client(base_url=Settings().ui.api_base_url, timeout=TIMEOUT)


def main() -> None:
    st.set_page_config(page_title="Shopping assistant", page_icon="🛒")
    try:
        if "token" in st.session_state:
            if st.sidebar.button("Sign out"):
                st.session_state.clear()
                st.query_params.clear()
                st.rerun()
            chat()
        else:
            sign_in()
    except SignedOutError:
        # Forget everything, as the next sign-in may be someone else. The thread stays in the
        # URL, so the same shopper gets it back; anyone else gets a 404 and a new thread.
        st.session_state.clear()
        st.rerun()
    except APIError as exc:
        st.error(str(exc))
    except httpx.HTTPError:  # the API is down, or the connection dropped mid-turn
        st.error("Can't reach the shopping assistant right now. Please try again.")


def sign_in() -> None:
    st.title("Shopping assistant")
    with st.form("sign_in"):
        username = st.text_input("Username", help="3-32 characters: a-z, 0-9, _ or -")
        password = st.text_input("Password", type="password", help="8 characters or more")
        access_code = st.text_input("Access code", type="password")
        if not st.form_submit_button("Sign in"):
            return
    body = {"username": username, "password": password, "access_code": access_code}
    response = api().post("/v1/auth/token", json=body)
    if response.is_error:
        st.error(_problem_detail(response))
        return
    token = response.json()
    st.session_state.token = token["access_token"]
    st.session_state.feedback_enabled = token.get("feedback_enabled", False)
    st.rerun()


def chat() -> None:
    if "thread_id" not in st.session_state:
        open_thread(st.query_params.get("thread"))
    # Every widget click reruns this script, but only a turn changes the cart (stream_turn).
    if "cart" not in st.session_state:
        st.session_state.cart = CartView.model_validate(call("GET", "/v1/cart").json())
    with st.sidebar:
        show_cart(st.session_state.cart)
        if st.button("New conversation"):
            open_thread(None)
            st.rerun()
    st.title("Shopping assistant")
    for message in st.session_state.history:
        with st.chat_message(message["role"]):
            st.markdown(escape_dollars(message["text"]))
            show_products(message.get("products", []))
            if trace_id := message.get("trace_id"):
                feedback_controls(trace_id)
    pending: PendingApproval | None = st.session_state.pending
    if pending:
        submitted = st.session_state.pop("submitted_approval", None)
        if submitted is not None and submitted[0] == pending.interrupt_id:
            thread = st.session_state.thread_id
            try:
                stream_turn(f"/v1/threads/{thread}/approvals/{pending.interrupt_id}", submitted[1])
            except APIError:
                # For example 409 approval_stale after another tab answered: sync with the server.
                st.session_state.pending = pending_approval(thread)
                raise
            st.rerun()
        approval_form(pending)
        # Keep chat_input mounted (disabled) so Streamlit stays in bottom-pinned chat mode.
        st.chat_input("Approve or reject above to continue", disabled=True)
    elif text := st.chat_input("Ask about products, your cart or stock"):
        with st.chat_message("user"):
            st.markdown(escape_dollars(text))
        stream_turn(
            f"/v1/threads/{st.session_state.thread_id}/messages", {"text": text}, user_text=text
        )
        st.rerun()


def open_thread(thread_id: str | None) -> None:
    """Continue a thread (after a page reload, from the URL), or start a new one."""
    history: list[dict[str, object]] = []
    pending = None
    if thread_id:
        try:
            history, pending = thread_state(thread_id)
        except APIError as exc:
            if exc.status not in {httpx.codes.NOT_FOUND, httpx.codes.UNPROCESSABLE_ENTITY}:
                raise
            thread_id = None  # invalid, gone, or someone else's: start afresh
    if not thread_id:
        thread_id = call("POST", "/v1/threads").json()["thread_id"]
    st.session_state.thread_id = thread_id
    st.session_state.history = history
    st.session_state.pending = pending
    st.query_params["thread"] = thread_id


def thread_state(thread_id: str) -> tuple[list[dict[str, object]], PendingApproval | None]:
    """The thread's messages as chat history, and the approval its turn waits on, if any.

    Past answers come back without their product cards, which the server doesn't keep.
    """
    body = call("GET", f"/v1/threads/{thread_id}").json()
    history = [ChatMessage.model_validate(m).model_dump() for m in body["messages"]]
    pending = body["pending_approval"]
    return history, PendingApproval.model_validate(pending) if pending else None


def pending_approval(thread_id: str) -> PendingApproval | None:
    return thread_state(thread_id)[1]


def stream_turn(path: str, body: dict[str, object], *, user_text: str | None = None) -> None:
    """Send a message or approval and follow the turn until it answers or needs approval."""
    # However the turn ends (an error, a dropped connection), the next run fetches the cart
    # again, unless `answer.completed` brings it.
    st.session_state.pop("cart", None)
    trace_id: str | None = None
    with st.status("Working…") as status:
        for event in stream_events(path, body):
            match event:
                case TurnStarted(trace_id=trace_id):
                    if user_text is not None:
                        st.session_state.history.append({"role": "user", "text": user_text})
                case AgentStep(agent=agent, status="started"):
                    status.write("Checking products…" if agent == "qna" else "Checking your cart…")
                case ToolCalled(summary=summary):
                    status.write(f"{summary}…")
                case ApprovalRequired(interrupt_id=interrupt_id, turn_id=turn_id, actions=actions):
                    st.session_state.pending = PendingApproval(
                        interrupt_id=interrupt_id, turn_id=turn_id, actions=actions
                    )
                    status.update(label="Waiting for your approval", state="complete")
                case AnswerCompleted(answer=answer, products=products, cart=cart):
                    st.session_state.pending = None
                    st.session_state.cart = cart
                    st.session_state.history.append(
                        {
                            "role": "assistant",
                            "text": answer,
                            "products": products,
                            "trace_id": trace_id if st.session_state.feedback_enabled else None,
                        }
                    )
                    status.update(label="Done", state="complete")
                case ErrorEvent(message=message):
                    # The turn may have failed before or after it used the approval; ask.
                    st.session_state.pending = pending_approval(st.session_state.thread_id)
                    st.session_state.history.append({"role": "assistant", "text": message})
                    status.update(label="Failed", state="error")


def stream_events(path: str, body: dict[str, object]) -> Iterator[StreamEvent]:
    """Parse the server-sent events of a turn; each `data:` line holds one whole event."""
    with api().stream("POST", path, json=body, headers=_auth()) as response:
        if response.is_error:
            response.read()
            _raise_for_problem(response)
        for line in response.iter_lines():
            if line.startswith("data: "):
                yield EVENTS.validate_json(line.removeprefix("data: "))


@st.fragment
def approval_form(pending: PendingApproval) -> None:
    """Ask for a decision on every proposed action; rerun only this fragment while picking."""
    st.info("The assistant needs your approval to continue.")
    decisions = []
    for action in pending.actions:
        key = f"{pending.interrupt_id}-{action.action_id}"
        st.markdown(f"**{escape_dollars(action.description)}**")
        choice = st.radio(
            "Decision", ["Approve", "Reject"], index=None, key=f"choice-{key}", horizontal=True
        )
        if choice is None:
            continue
        comment = None
        if choice == "Reject":
            comment = st.text_input("Reason (optional)", key=f"comment-{key}", max_chars=2000)
        decisions.append(
            {
                "action_id": action.action_id,
                "approved": choice == "Approve",
                "comment": comment or None,
            }
        )
    if st.button("Send", disabled=len(decisions) != len(pending.actions)):
        st.session_state.submitted_approval = (pending.interrupt_id, {"decisions": decisions})
        st.rerun(scope="app")


def show_products(products: list[ProductCard]) -> None:
    for start in range(0, len(products), CARDS_PER_ROW):
        row = products[start : start + CARDS_PER_ROW]
        for column, product in zip(st.columns(CARDS_PER_ROW), row, strict=False):
            with column.container(border=True):
                if product.image_url:
                    st.image(product.image_url)
                st.markdown(f"**{escape_dollars(product.title)}**")
                price = (
                    f"${product.price:.2f}" if product.price is not None else "price unavailable"
                )
                rating = f" · ★ {product.avg_rating:.1f}" if product.avg_rating is not None else ""
                st.caption(escape_dollars(price + rating))


def feedback_controls(trace_id: str) -> None:
    """Thumbs and an optional comment for one answer, sent to `POST /v1/feedback`."""
    # st.feedback returns the current choice on every rerun, so remember what was sent.
    sent_key = f"thumbs-sent-{trace_id}"
    score = st.feedback("thumbs", key=f"thumbs-{trace_id}")
    if score is not None and score != st.session_state.get(sent_key):
        send_feedback(trace_id, score=score)
        st.session_state[sent_key] = score
    with (
        st.popover("Comment"),
        st.form(f"comment-{trace_id}", clear_on_submit=True, border=False),
    ):
        comment = st.text_area("What could be better?", max_chars=2000)
        if st.form_submit_button("Send") and comment.strip():
            send_feedback(trace_id, comment=comment)
            st.toast("Thanks for the feedback!")


def send_feedback(trace_id: str, *, score: int | None = None, comment: str | None = None) -> None:
    call("POST", "/v1/feedback", json={"trace_id": trace_id, "score": score, "comment": comment})


def show_cart(cart: CartView) -> None:
    st.header("Your cart")
    if not cart.items:
        st.caption("Empty")
    else:
        for item in cart.items:
            title = escape_dollars(item.title)
            st.markdown(f"{item.quantity} × {title}  \n\\${item.unit_price:.2f} each")
        st.markdown(f"**Total: \\${cart.total:.2f}**")
    if cart.reservations:
        st.divider()
        st.subheader("Reserved")
        for hold in cart.reservations:
            title = escape_dollars(hold.title)
            until = hold.expires_at.astimezone(UTC).strftime("%H:%M UTC")
            st.markdown(f"{hold.quantity} × {title}  \n{hold.warehouse_id} · until {until}")


def call(method: str, path: str, json: dict[str, object] | None = None) -> httpx.Response:
    response = api().request(method, path, json=json, headers=_auth())
    _raise_for_problem(response)
    return response


def _auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {st.session_state.token}"}


def _raise_for_problem(response: httpx.Response) -> None:
    if response.status_code == httpx.codes.UNAUTHORIZED:
        raise SignedOutError
    if response.is_error:
        raise APIError(response)


def _problem_detail(response: httpx.Response) -> str:
    try:
        detail: str = response.json()["detail"]
    except ValueError, KeyError:
        return f"The assistant's server answered {response.status_code}."
    return detail


def escape_dollars(text: str) -> str:
    """Escape bare `$` so Streamlit's markdown renderer doesn't pair prices into KaTeX math."""
    return _DOLLAR_OR_CODE.sub(lambda m: m.group(1) or r"\$", text)


if __name__ == "__main__":
    main()
