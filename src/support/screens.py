import httpx
import streamlit as st

BACKEND = "http://127.0.0.1:8003"


def api(method, path, token=None, **body):
    headers = {"authorization": f"Bearer {token}"}
    answer = httpx.request(method, BACKEND + path, json=body or None, headers=headers, timeout=600)
    if answer.is_error:
        st.error(answer.json()["detail"])
        st.stop()
    return answer.json()


def log_in(who):
    return api("POST", "/login", who=who)["token"]


def customer_page():
    st.title("Customer support")
    names = {c["id"]: c["name"] for c in api("GET", "/customers")}
    who = st.sidebar.selectbox(
        "Log in as",
        names,
        index=None,
        format_func=lambda i: f"{i} {names[i]}",
        placeholder="Pick a customer",
    )
    if who is None:
        st.info("Pick a customer on the left to start a chat.")
        return
    if st.session_state.get("who") != who:
        start_chat(who)

    token = st.session_state.token
    path = f"/chats/{st.session_state.chat_id}"
    chat = st.session_state.chat
    waiting = chat["waiting"]["type"] if chat["waiting"] else None

    st.sidebar.subheader("Your orders")
    for order in api("GET", "/orders", token):
        st.sidebar.caption(
            f"{order['id']} {order['product']}, ₹{order['amount']:,}, {order['status']}"
        )
    if st.sidebar.button("End chat", disabled=waiting is not None or not chat["messages"]):
        with st.spinner("Saving notes for next time..."):
            api("POST", f"{path}/end", token)
        start_chat(who)
        st.rerun()

    for message in chat["messages"]:
        with st.chat_message("user" if message["from"] == "customer" else "assistant"):
            st.write(message["text"])

    if waiting == "confirm":
        with st.chat_message("assistant"):
            st.write(chat["waiting"]["question"])
            with st.container(horizontal=True):
                yes = st.button("Yes, cancel it", type="primary")
                no = st.button("No, keep it")
        if yes or no:
            with st.spinner("One moment..."):
                st.session_state.chat = api("POST", f"{path}/confirm", token, yes=yes)
            st.rerun()
    elif waiting == "manager":
        wait_for_manager(path, token)

    text = st.chat_input("How can we help?", disabled=waiting is not None)
    if text:
        st.chat_message("user").write(text)
        with st.spinner("Looking into it..."):
            st.session_state.chat = api("POST", f"{path}/messages", token, text=text)
        st.rerun()


def start_chat(who):
    token = log_in(who)
    st.session_state.who = who
    st.session_state.token = token
    st.session_state.chat_id = api("POST", "/chats", token)["chat_id"]
    st.session_state.chat = {"messages": [], "waiting": None}


@st.fragment(run_every=5)
def wait_for_manager(path, token):
    st.info("Waiting for a manager to decide. You'll see the answer here.")
    chat = api("GET", path, token)
    if chat != st.session_state.chat:
        st.session_state.chat = chat
        st.rerun()


def manager_page():
    st.title("Refunds to decide")
    if "manager_token" not in st.session_state:
        st.session_state.manager_token = log_in("manager")
    show_refunds(st.session_state.manager_token)


@st.fragment(run_every=5)
def show_refunds(token):
    refunds = api("GET", "/refunds", token)
    if not refunds:
        st.info("Nothing is waiting.")
    for refund in refunds:
        with st.container(border=True):
            st.subheader(f"₹{refund['amount']:,} to {refund['customer']}")
            delivered = f" on {refund['delivered_on']}" if refund["delivered_on"] else ""
            st.write(
                f"Order {refund['order_id']}, {refund['product']}, "
                f"{refund['order_status']}{delivered}. Reason: {refund['reason']}."
            )
            st.caption(f"Policy: {refund['policy']['body']}")
            reason = st.text_input("Reason, if you reject it", key=f"reason-{refund['id']}")
            with st.container(horizontal=True):
                approve = st.button("Approve", key=f"approve-{refund['id']}", type="primary")
                reject = st.button("Reject", key=f"reject-{refund['id']}")
            if approve or reject:
                api("POST", f"/refunds/{refund['id']}", token, approve=approve, reason=reason)
                st.rerun(scope="fragment")


st.navigation(
    [
        st.Page(customer_page, title="Customer", url_path="customer", default=True),
        st.Page(manager_page, title="Manager", url_path="manager"),
    ]
).run()
