"""
app.py — PEAS Funder Fit Assessment prototype.

Pipeline: funder priorities in -> retrieve relevant PEAS evidence (Chroma)
-> structured, grounded recommendation (OpenAI) -> on-screen report + PDF export.

Run with: streamlit run app.py
Requires: OPENAI_API_KEY set in a local .env file (see .env.example).

Session model: every "Analyze Fit" run is appended to st.session_state["history"]
(a list of {funder_name, result, chunks, outreach}). st.session_state["current_index"]
points at whichever entry is currently displayed — either the one just generated, or
one picked from the history list. This is the single source of truth for what's on
screen, rather than several loosely-related session keys that could drift out of sync.

"New session" resets the input form (funder name, URL, PDF uploader, priorities text)
and clears current_index, but does NOT touch history — past assessments stay available.
Widget keys for the input form include a "form_id" counter that increments on New
Session, which forces Streamlit to instantiate fresh widgets (this matters especially
for the file uploader — simply clearing session_state does not reset an uploaded file,
only swapping the widget's key does).

History also persists to a local JSON file (session_history.json), since
st.session_state alone is wiped on a page refresh. Clicking a history entry
restores BOTH the result view and the input form. Each entry has a delete
(✕) button — deleting correctly re-points current_index when the deleted
entry shifts the positions of everything after it.

The History sidebar section is rendered via a container created early (to
keep its visual position near the top of the sidebar) but filled in late in
the script, after Analyze Fit processing — otherwise a freshly created entry
wouldn't appear (or be deletable) until the next unrelated interaction.
"""

import os
import json
import streamlit as st
from dotenv import load_dotenv

from rag import get_openai_client, build_or_load_collection, retrieve_relevant_chunks
from analysis import run_assessment, AVAILABLE_MODELS, DEFAULT_MODEL
from pdf_report import generate_pdf, generate_outreach_pdf
from funder_fetch import fetch_funder_page_text
from funder_pdf import extract_relevant_priorities
from outreach import generate_outreach

load_dotenv()

st.set_page_config(page_title="PEAS Funder Fit Assessment", page_icon="🎓", layout="wide")

HISTORY_FILE = os.path.join(os.path.dirname(__file__), "session_history.json")


def load_history_from_disk():
    """History persisted to a local file survives a page refresh (which wipes
    st.session_state, since that lives only in the live browser connection).
    Falls back to an empty list if the file is missing or corrupted — a bad
    history file should never crash the app."""
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_history_to_disk():
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(st.session_state["history"], f)
    except Exception:
        pass  # persistence is a nice-to-have; never let a save failure break the UI


def get_api_key():
    """Reads the key from a local .env (via os.environ) first, falling back to
    Streamlit Cloud's secrets manager — so the same code works unmodified both
    locally and once deployed, without needing a .env file in either case."""
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key
    try:
        return st.secrets["OPENAI_API_KEY"]
    except Exception:
        return None

# ---------- Session state defaults ----------
if "history" not in st.session_state:
    st.session_state["history"] = load_history_from_disk()
st.session_state.setdefault("current_index", None)
st.session_state.setdefault("form_id", 0)
st.session_state.setdefault("funder_priorities_text", "")

REC_DISPLAY = {
    "Pursue": "🟢 Pursue",
    "Pursue with Caveats": "🟡 Pursue with Caveats",
    "Do Not Pursue": "🔴 Do Not Pursue",
}


def start_new_session():
    """Reset the input form for a new assessment. History is untouched."""
    st.session_state["form_id"] += 1
    st.session_state["funder_priorities_text"] = ""
    st.session_state["current_index"] = None


def load_history_entry_into_form(real_index):
    """Restore BOTH the result view and the input form to match a past
    assessment — funder name, URL (if stored), and priorities text. Without
    this, clicking a history entry only changed which result was shown below,
    while the form above kept showing whatever was last typed — confusing,
    since it looked like nothing happened."""
    entry = st.session_state["history"][real_index]
    fid = st.session_state["form_id"]
    st.session_state[f"funder_name_input_{fid}"] = entry.get("funder_name", "")
    st.session_state[f"funder_url_input_{fid}"] = entry.get("funder_url", "")
    st.session_state["funder_priorities_text"] = entry.get("funder_priorities_snapshot", "")
    st.session_state["current_index"] = real_index


def delete_history_entry(real_index):
    """Remove a history entry and keep current_index pointing at the right
    thing afterward — deleting shifts every later index down by one, so a
    naive delete-without-adjusting would silently make current_index point
    at the wrong entry (or a now out-of-range one)."""
    st.session_state["history"].pop(real_index)
    current = st.session_state["current_index"]
    if current is not None:
        if current == real_index:
            st.session_state["current_index"] = None
        elif current > real_index:
            st.session_state["current_index"] = current - 1
    save_history_to_disk()


# form_id must be read before the sidebar, since history clicks need it to
# target the currently-active form widgets.
form_id = st.session_state["form_id"]

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### Session")
    st.button("➕ New session", on_click=start_new_session, use_container_width=True,
               help="Clears the form for a new assessment. Past assessments stay in history below.")

    st.markdown("---")
    st.markdown("### History")
    # This container is created here so History keeps its visual position near the
    # top of the sidebar, but it's filled in further down the script (after the
    # Analyze Fit logic runs) — see render_history_sidebar() below. Filling it here
    # instead would show stale data: a script run that just appended a new
    # assessment wouldn't reflect that new entry in the sidebar until the *next*
    # interaction, since this point in the script executes before that append does.
    history_container = st.container()

    st.markdown("---")
    st.markdown("### Model")
    model_choice_label = st.selectbox(
        "Analysis model",
        options=list(AVAILABLE_MODELS.keys()),
        index=0,
        help="Swap models to compare quality, speed, and cost. All options here support "
             "strict structured JSON output, so the schema stays reliable either way."
    )
    selected_model = AVAILABLE_MODELS[model_choice_label]
    st.markdown("---")
    st.markdown(
        "**How this works**\n\n"
        "1. PEAS's Annual Report, Candidate Pack, and Partnership Pitch Deck are chunked "
        "and embedded once into a local vector store.\n"
        "2. Paste in any funder's priorities/guidelines below.\n"
        "3. The tool retrieves only the PEAS evidence relevant to *that* funder, "
        "and asks the model to produce a grounded, structured recommendation — "
        "citing which document each factor came from, and flagging assumptions "
        "explicitly rather than blending them into the text."
    )
    st.markdown("---")
    rebuild = st.button("Rebuild knowledge base", help="Re-chunk and re-embed the PEAS source documents.")


def render_history_sidebar():
    """Renders into history_container, which was positioned near the top of the
    sidebar but is deliberately filled late in the script — see the comment above
    history_container's creation for why."""
    with history_container:
        if not st.session_state["history"]:
            st.caption("No assessments yet this session.")
        else:
            for i, entry in enumerate(reversed(st.session_state["history"])):
                real_index = len(st.session_state["history"]) - 1 - i
                rec = entry["result"].get("recommendation", "N/A")
                score = entry["result"].get("fit_score")
                label = f"{entry['funder_name']}"
                sub = f"{rec}" + (f" · {score}/10" if score is not None else "")
                is_current = st.session_state["current_index"] == real_index
                row_col, del_col = st.columns([5, 1])
                with row_col:
                    st.button(
                        f"{'▸ ' if is_current else ''}{label}\n{sub}",
                        key=f"history_btn_{real_index}",
                        use_container_width=True,
                        on_click=load_history_entry_into_form,
                        args=(real_index,),
                    )
                with del_col:
                    st.button(
                        "✕",
                        key=f"history_del_{real_index}",
                        help=f"Delete {entry['funder_name']} from history",
                        on_click=delete_history_entry,
                        args=(real_index,),
                    )


api_key = get_api_key()


if not api_key:
    st.error(
        "No OPENAI_API_KEY found. Locally: create a `.env` file (copy `.env.example`) — see the "
        "README. On Streamlit Cloud: add it under your app's Settings → Secrets."
    )
    st.stop()

client = get_openai_client(api_key)

# ---------- Build / load knowledge base ----------
with st.spinner("Loading PEAS knowledge base..."):
    collection = build_or_load_collection(client, force_rebuild=rebuild)

# ---------- Main UI: input form ----------
st.title("PEAS Funder Fit Assessment")
st.caption(
    "Prototype — assesses fit between PEAS and a prospective funder, grounded in PEAS's own "
    "source materials and the funder's stated priorities."
)

col1, col2 = st.columns([1, 1])
with col1:
    funder_name = st.text_input(
        "Funder name", placeholder="e.g. The Waterloo Foundation", key=f"funder_name_input_{form_id}"
    )
with col2:
    st.write("")

url_col, btn_col = st.columns([4, 1])
with url_col:
    funder_url = st.text_input(
        "Funder website / guidelines URL (optional)",
        placeholder="e.g. https://waterloofoundation.org.uk/worlddevelopmentapplications/",
        key=f"funder_url_input_{form_id}",
    )
with btn_col:
    st.write("")
    st.write("")
    fetch_clicked = st.button("Fetch page text", use_container_width=True)

if fetch_clicked:
    if not funder_url.strip():
        st.error("Enter a URL to fetch.")
    else:
        with st.spinner(f"Fetching {funder_url.strip()}..."):
            try:
                fetched_text = fetch_funder_page_text(funder_url.strip())
                st.session_state["funder_priorities_text"] = fetched_text
                st.success(
                    "Page text pulled in below — review it before analyzing. "
                    "Scraped pages can include noise (nav, footer leftovers) or miss "
                    "content on JS-heavy sites, so a quick check is worth it."
                )
            except Exception as e:
                st.error(
                    f"Couldn't fetch that page ({e}). Paste the guidelines text manually below instead."
                )

uploaded_pdf = st.file_uploader(
    "Or upload a funder profile PDF (optional)",
    type=["pdf"],
    key=f"funder_pdf_uploader_{form_id}",
    help="E.g. a funder's annual report, guidelines document, or strategy PDF. "
         "Large PDFs are automatically chunked, and only the sections most relevant to "
         "funding priorities/eligibility are pulled into the box below for review."
)
if uploaded_pdf is not None:
    if st.button("Extract text from PDF"):
        with st.spinner(f"Reading {uploaded_pdf.name}..."):
            try:
                extraction = extract_relevant_priorities(client, uploaded_pdf.read())
                st.session_state["funder_priorities_text"] = extraction["text"]
                if extraction["filtered"]:
                    st.success(
                        f"This PDF was long ({extraction['total_chunks']} chunks), so it was "
                        f"chunked and the {extraction['chunks_used']} sections most relevant to "
                        f"funding priorities were pulled in below. Review before analyzing — "
                        f"if something important looks missing, paste it in manually."
                    )
                else:
                    st.success("Text extracted below — review before analyzing.")
            except Exception as e:
                st.error(f"Couldn't extract text from that PDF ({e}). Paste manually below instead.")

funder_priorities = st.text_area(
    "Funder's published priorities / guidelines",
    height=220,
    placeholder=(
        "Paste the funder's stated priorities, eligibility criteria, or guidelines here, "
        "or use Fetch page text / Extract text from PDF above."
    ),
    key="funder_priorities_text",
)

top_k = st.slider("PEAS evidence chunks to retrieve", min_value=4, max_value=15, value=8)

run_clicked = st.button("Analyze Fit", type="primary", use_container_width=False)

if run_clicked:
    if not funder_name.strip():
        st.error("Enter a funder name.")
    elif not funder_priorities.strip():
        st.error("Paste in the funder's priorities or guidelines.")
    else:
        with st.spinner(f"Retrieving relevant PEAS evidence for {funder_name}..."):
            chunks = retrieve_relevant_chunks(client, collection, funder_priorities, top_k=top_k)

        with st.spinner(f"Analyzing fit with {model_choice_label}..."):
            result = run_assessment(client, funder_name, funder_priorities, chunks, model=selected_model)

        st.session_state["history"].append({
            "funder_name": funder_name.strip(),
            "funder_url": funder_url.strip(),
            "result": result,
            "chunks": chunks,
            "outreach": None,
            "funder_priorities_snapshot": funder_priorities,
        })
        st.session_state["current_index"] = len(st.session_state["history"]) - 1
        save_history_to_disk()

# Render the History sidebar container now — after any Analyze Fit processing
# above has had a chance to run, so a freshly created entry (and its delete
# button) is visible immediately, not one interaction later.
render_history_sidebar()

# ---------- Render currently selected result ----------
idx = st.session_state["current_index"]
if idx is not None and 0 <= idx < len(st.session_state["history"]):
    entry = st.session_state["history"][idx]
    result = entry["result"]
    chunks = entry["chunks"]

    rec = result.get("recommendation", "N/A")
    rec_display = REC_DISPLAY.get(rec, rec)

    st.markdown("---")
    score = result.get("fit_score")
    if score is not None:
        score_col, rec_col = st.columns([1, 3])
        with score_col:
            st.metric("Fit Score", f"{score}/10")
        with rec_col:
            st.subheader(rec_display)
    else:
        st.subheader(rec_display)
    st.caption(f"Generated with: {result.get('_model_used', 'unknown model')}")
    st.write(result.get("recommendation_summary", ""))

    st.markdown("#### Key Factors")
    for f in result.get("key_factors", []):
        with st.container(border=True):
            st.markdown(f"**{f.get('factor', '')}**")
            st.write(f.get("explanation", ""))
            st.caption(f"Grounded in: {f.get('grounded_in', '')}")

    gaps = result.get("gaps_and_risks", [])
    if gaps:
        st.markdown("#### Gaps & Risks")
        for g in gaps:
            st.markdown(f"- {g}")

    assumptions = result.get("assumptions_made", [])
    if assumptions:
        st.markdown("#### Assumptions Made")
        for a in assumptions:
            st.markdown(f"- {a}")

    sources = result.get("_sources_used", [])
    if sources:
        with st.expander("PEAS sources referenced"):
            for s in sources:
                st.markdown(f"- {s}")

    with st.expander("Retrieved PEAS evidence (raw chunks used for this assessment)"):
        for c in chunks:
            st.markdown(f"**{c['source_description']}** (distance: {c['distance']:.3f})")
            st.text(c["text"][:600] + ("..." if len(c["text"]) > 600 else ""))
            st.markdown("---")

    # PDF export
    pdf_bytes = generate_pdf(result)
    safe_funder = "".join(ch if ch.isalnum() else "_" for ch in result.get("funder_name", "funder"))
    st.download_button(
        label="⬇ Download PDF report",
        data=pdf_bytes,
        file_name=f"PEAS_Funder_Fit_{safe_funder}.pdf",
        mime="application/pdf",
        type="primary",
        key=f"download_report_{idx}",
    )

    # ---------- Outreach draft ----------
    st.markdown("---")
    st.markdown("#### Outreach Draft")

    if rec == "Do Not Pursue":
        st.info(
            "No outreach draft offered — the assessment above recommends not pursuing this "
            "funder, so drafting outreach here wouldn't reflect the assessment's own conclusion. "
            "Review the gaps and risks above, or try a different funder."
        )
    else:
        st.caption(
            "Generate an initial outreach email to this funder, grounded in the assessment above — "
            "not a generic template, references the specific factors already identified."
        )
        if st.button("Generate outreach draft", key=f"gen_outreach_{idx}"):
            with st.spinner("Drafting outreach email..."):
                outreach = generate_outreach(
                    client, result, entry.get("funder_priorities_snapshot", ""), model=selected_model
                )
            entry["outreach"] = outreach
            save_history_to_disk()

        if entry.get("outreach"):
            outreach = entry["outreach"]
            with st.container(border=True):
                st.markdown(f"**Subject:** {outreach.get('subject_line', '')}")
                st.write(outreach.get("email_body", ""))

            outreach_pdf_bytes = generate_outreach_pdf(
                outreach.get("subject_line", ""),
                outreach.get("email_body", ""),
                result.get("funder_name", "funder"),
            )
            st.download_button(
                label="⬇ Download outreach draft (PDF)",
                data=outreach_pdf_bytes,
                file_name=f"PEAS_Outreach_{safe_funder}.pdf",
                mime="application/pdf",
                key=f"download_outreach_{idx}",
            )
else:
    st.info("Fill in the form above and click **Analyze Fit** to run your first assessment.")