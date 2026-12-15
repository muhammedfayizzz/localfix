import streamlit as st
import pandas as pd
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from supabase import create_client
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq

st.set_page_config(page_title="LocalFix", page_icon="🔧", layout="centered")

IST = timezone(timedelta(hours=5, minutes=30))  # Kerala time

# ---------- Text in English / Malayalam ----------
TEXT = {
    "en": {
        "tagline": "Trusted local workers, near you",
        "customer": "I need a service", "worker": "I offer a service",
        "name": "Your name", "email": "Email", "password": "Password (min 8 characters)",
        "signin": "Sign in", "signup": "Create account",
        "signout": "Sign out", "services": "Choose a service",
        "admin_home": "Admin panel (coming later)",
    },
    "ml": {
        "tagline": "നിങ്ങളുടെ അടുത്തുള്ള വിശ്വസ്ത പണിക്കാർ",
        "customer": "എനിക്ക് സേവനം വേണം", "worker": "ഞാൻ സേവനം നൽകുന്നു",
        "name": "നിങ്ങളുടെ പേര്", "email": "ഇമെയിൽ", "password": "പാസ്‌വേഡ് (കുറഞ്ഞത് 8 അക്ഷരം)",
        "signin": "ലോഗിൻ", "signup": "അക്കൗണ്ട് ഉണ്ടാക്കുക",
        "signout": "പുറത്തുകടക്കുക", "services": "ഒരു സേവനം തിരഞ്ഞെടുക്കുക",
        "admin_home": "അഡ്മിൻ പാനൽ (പിന്നീട്)",
    },
}
STATUS = {
    "en": {"requested": "Requested", "accepted": "Accepted", "on_the_way": "On the way",
           "in_progress": "In progress", "completed": "Completed",
           "cancelled": "Cancelled", "rejected": "Rejected"},
    "ml": {"requested": "അഭ്യർത്ഥിച്ചു", "accepted": "സ്വീകരിച്ചു", "on_the_way": "വരുന്നു",
           "in_progress": "ജോലി നടക്കുന്നു", "completed": "പൂർത്തിയായി",
           "cancelled": "റദ്ദാക്കി", "rejected": "നിരസിച്ചു"},
}
ICON = {"requested": "🟡", "accepted": "🟢", "on_the_way": "🚗", "in_progress": "🛠️",
        "completed": "✅", "cancelled": "⚪", "rejected": "🔴"}

lang = st.sidebar.radio("Language / ഭാഷ", ["en", "ml"],
                        format_func=lambda x: "English" if x == "en" else "മലയാളം")
t = TEXT[lang]

# ---------- Supabase client: one per user session (never shared between users) ----------
if "sb" not in st.session_state:
    st.session_state.sb = create_client(st.secrets["SUPABASE_URL"],
                                        st.secrets["SUPABASE_ANON_KEY"])
sb = st.session_state.sb
st.session_state.setdefault("profile", None)


# ---------- Small helpers ----------
def load_profile(user_id):
    """Read this user's row from the profiles table (created automatically at sign-up)."""
    return sb.table("profiles").select("*").eq("id", user_id).single().execute().data


def fmt_time(iso):
    """Show a database timestamp in Kerala time."""
    return datetime.fromisoformat(iso).astimezone(IST).strftime("%d %b %Y, %I:%M %p")


def service_label(row):
    s = row.get("services") or {}
    name = s.get("name_ml") if lang == "ml" else s.get("name_en")
    return f"{s.get('icon', '')} {name or ''}"


def status_label(status):
    return f"{ICON[status]} {STATUS[lang][status]}"


def update_booking(booking_id, fields):
    """Change a booking. The database decides if the change is allowed."""
    try:
        sb.table("bookings").update(fields).eq("id", booking_id).execute()
        return True
    except Exception as e:
        st.error(f"Could not update: {e}")
        return False


# ---------- Customer screens ----------
def customer_view():
    tab_find, tab_mine = st.tabs(["🔍 Find workers", "📋 My bookings"])

    # ----- Tab 1: choose service -> see workers -> book -----
    with tab_find:
        st.subheader(t["services"])
        services = (sb.table("services").select("*").eq("is_active", True)
                      .order("sort_order").execute().data)
        if not services:
            st.info("No services found.")
            return
        names = {s["id"]: f"{s['icon']} {s['name_ml'] if lang == 'ml' else s['name_en']}"
                 for s in services}
        service_id = st.selectbox("Service", list(names.keys()), format_func=lambda i: names[i])

        # Default location: Angamaly. Change these numbers for another town.
        c1, c2 = st.columns(2)
        lat = c1.number_input("Your latitude", value=10.1960, format="%.4f")
        lng = c2.number_input("Your longitude", value=76.3880, format="%.4f")
        radius = st.slider("Search radius (km)", 1, 50, 10)

        try:
            workers = sb.rpc("find_workers", {
                "p_service": service_id, "p_lat": lat, "p_lng": lng, "p_radius_km": radius,
            }).execute().data
        except Exception as e:
            st.error(f"Could not search for workers: {e}")
            workers = []

        if not workers:
            st.info("No available workers found nearby. Try a bigger radius.")
        else:
            df = pd.DataFrame(workers).rename(columns={"lng": "lon"})
            st.map(df[["lat", "lon"]])
            for w in workers:
                with st.container(border=True):
                    st.markdown(f"**{w['full_name']}** · ⭐ {float(w['rating_avg']):.1f} "
                                f"({w['rating_count']}) · 📍 {w['distance_km']:.1f} km")
                    st.caption(f"{w['bio'] or ''} · {w['experience_years'] or 0} yrs · "
                               f"₹{float(w['rate_amount']):.0f} ({w['rate_type']})")

                    with st.expander("Book this worker"):
                        with st.form(f"form_{w['worker_id']}"):
                            problem = st.text_area("Describe the problem")
                            urgency = st.selectbox("Urgency", ["low", "normal", "high", "emergency"],
                                                   index=1)
                            address = st.text_input("Your address / landmark")
                            d = st.date_input("Date", value=datetime.now(IST).date(),
                                              min_value=datetime.now(IST).date())
                            tm = st.time_input("Time", value=time(10, 0))
                            submitted = st.form_submit_button("Send request", type="primary")
                        if submitted:
                            when = datetime.combine(d, tm, tzinfo=IST)
                            if not problem.strip() or not address.strip():
                                st.error("Please fill in the problem and your address.")
                            elif when < datetime.now(IST):
                                st.error("Please choose a time in the future.")
                            else:
                                try:
                                    sb.table("bookings").insert({
                                        "customer_id": profile["id"],
                                        "worker_id": w["worker_id"],
                                        "service_id": service_id,
                                        "problem_description": problem.strip(),
                                        "urgency": urgency,
                                        "address": address.strip(),
                                        "location": f"SRID=4326;POINT({lng} {lat})",
                                        "scheduled_at": when.isoformat(),
                                    }).execute()
                                    st.success("Request sent! Track it in the 'My bookings' tab.")
                                except Exception as e:
                                    st.error(f"Could not create booking: {e}")

    # ----- Tab 2: my bookings and their status -----
    with tab_mine:
        if st.button("🔄 Refresh", key="refresh_customer"):
            st.rerun()
        try:
            rows = (sb.table("bookings")
                      .select("*, services!bookings_service_id_fkey(name_en,name_ml,icon), "
                              "workers(profiles(full_name))")
                      .eq("customer_id", profile["id"])
                      .order("created_at", desc=True).execute().data)
        except Exception as e:
            st.error(f"Could not load bookings: {e}")
            rows = []
        if not rows:
            st.info("You have no bookings yet.")
        for r in rows:
            worker_name = ((r.get("workers") or {}).get("profiles") or {}).get("full_name", "")
            with st.container(border=True):
                st.markdown(f"**{service_label(r)}** with **{worker_name}**")
                st.write(status_label(r["status"]))
                st.caption(f"🕒 {fmt_time(r['scheduled_at'])} · 📍 {r['address']}")
                st.write(r["problem_description"])
                if r["status"] == "completed" and r.get("final_amount") is not None:
                    st.success(f"Amount: ₹{float(r['final_amount']):.0f} · pay cash to the worker")
                if r["status"] in ("requested", "accepted", "on_the_way"):
                    if st.button("Cancel booking", key=f"cancel_{r['id']}"):
                        if update_booking(r["id"], {"status": "cancelled",
                                                    "cancellation_reason": "Cancelled by customer"}):
                            st.rerun()


# ---------- Worker onboarding (first-time profile setup) ----------
def worker_onboarding():
    st.subheader("Set up your worker profile")
    st.caption("Customers will see you only after an admin verifies your ID proof.")

    services = (sb.table("services").select("*").eq("is_active", True)
                  .order("sort_order").execute().data)
    names = {s["id"]: f"{s['icon']} {s['name_ml'] if lang == 'ml' else s['name_en']}"
             for s in services}

    chosen = st.multiselect("Services you offer", list(names.keys()),
                            format_func=lambda i: names[i])

    # One rate row per chosen service
    rates = {}
    for sid in chosen:
        c1, c2 = st.columns(2)
        rtype = c1.selectbox(f"Rate type · {names[sid]}", ["fixed", "hourly"], key=f"rt_{sid}")
        amount = c2.number_input(f"Rate in ₹ · {names[sid]}", min_value=0.0, value=300.0,
                                 step=50.0, key=f"ra_{sid}")
        rates[sid] = (rtype, amount)

    bio = st.text_area("About you (skills, experience)", max_chars=500)
    years = st.number_input("Years of experience", min_value=0, max_value=60, value=1)

    # Default location: Angamaly. Change these numbers for another town.
    c1, c2 = st.columns(2)
    lat = c1.number_input("Your base latitude", value=10.1960, format="%.4f", key="ob_lat")
    lng = c2.number_input("Your base longitude", value=76.3880, format="%.4f", key="ob_lng")
    radius = st.slider("How far will you travel? (km)", 1, 50, 10)

    proof = st.file_uploader("ID proof (Aadhaar / Voter ID / Driving licence)",
                             type=["jpg", "jpeg", "png", "pdf"])
    st.caption("Stored privately. Only you and the admin can open it.")

    if st.button("Submit profile", type="primary"):
        if not chosen:
            st.error("Please choose at least one service.")
            return
        if not bio.strip():
            st.error("Please write a short description about yourself.")
            return
        if proof is None:
            st.error("Please upload an ID proof.")
            return
        if proof.size > 5 * 1024 * 1024:
            st.error("The ID file is too large. Maximum is 5 MB.")
            return
        try:
            # 1) upload the ID proof into the private bucket: <user id>/<timestamp>.<ext>
            ext = proof.name.rsplit(".", 1)[-1].lower()
            path = f"{profile['id']}/id-{int(datetime.now().timestamp())}.{ext}"
            sb.storage.from_("id-proofs").upload(
                path=path, file=proof.getvalue(), file_options={"content-type": proof.type})

            # 2) create the worker row (starts as 'pending' verification)
            sb.table("workers").insert({
                "id": profile["id"],
                "bio": bio.strip(),
                "experience_years": int(years),
                "base_location": f"SRID=4326;POINT({lng} {lat})",
                "service_radius_km": radius,
                "id_proof_path": path,
            }).execute()

            # 3) save the services and rates
            sb.table("worker_services").insert([
                {"worker_id": profile["id"], "service_id": sid,
                 "rate_type": rt, "rate_amount": amt}
                for sid, (rt, amt) in rates.items()
            ]).execute()

            st.success("Profile submitted! An admin will verify you soon.")
            st.rerun()
        except Exception as e:
            st.error(f"Could not save your profile: {e}")


# ---------- Worker screens ----------
def worker_view():
    me = sb.table("workers").select("*").eq("id", profile["id"]).execute().data
    if not me:
        worker_onboarding()
        return
    me = me[0]

    if me["verification"] != "verified":
        st.warning("Your profile is waiting for admin verification. Customers cannot find you yet.")

    available = st.toggle("I'm available for new jobs", value=me["is_available"])
    if available != me["is_available"]:
        try:
            sb.table("workers").update({"is_available": available}).eq("id", profile["id"]).execute()
            st.rerun()
        except Exception as e:
            st.error(f"Could not change availability: {e}")

    if st.button("🔄 Refresh", key="refresh_worker"):
        st.rerun()

    try:
        rows = (sb.table("bookings")
                  .select("*, services!bookings_service_id_fkey(name_en,name_ml,icon), "
                          "profiles!bookings_customer_id_fkey(full_name)")
                  .eq("worker_id", profile["id"])
                  .order("created_at", desc=True).execute().data)
    except Exception as e:
        st.error(f"Could not load jobs: {e}")
        return

    active = [r for r in rows if r["status"] in ("requested", "accepted", "on_the_way", "in_progress")]
    history = [r for r in rows if r not in active]

    st.subheader("Jobs")
    if not active:
        st.info("No active jobs right now.")
    for r in active:
        customer = (r.get("profiles") or {}).get("full_name", "")
        with st.container(border=True):
            st.markdown(f"**{service_label(r)}** for **{customer}**")
            st.write(status_label(r["status"]))
            st.caption(f"🕒 {fmt_time(r['scheduled_at'])} · 📍 {r['address']} · urgency: {r['urgency']}")
            st.write(r["problem_description"])

            bid = r["id"]
            if r["status"] == "requested":
                a, b = st.columns(2)
                if a.button("✅ Accept", key=f"acc_{bid}", type="primary"):
                    if update_booking(bid, {"status": "accepted"}):
                        st.rerun()
                if b.button("❌ Reject", key=f"rej_{bid}"):
                    if update_booking(bid, {"status": "rejected"}):
                        st.rerun()
            elif r["status"] == "accepted":
                if st.button("🚗 I'm on the way", key=f"way_{bid}", type="primary"):
                    if update_booking(bid, {"status": "on_the_way"}):
                        st.rerun()
            elif r["status"] == "on_the_way":
                if st.button("🛠️ Start job", key=f"start_{bid}", type="primary"):
                    if update_booking(bid, {"status": "in_progress"}):
                        st.rerun()
            elif r["status"] == "in_progress":
                amount = st.number_input("Final amount (₹)", min_value=0.0, step=50.0,
                                         key=f"amt_{bid}")
                if st.button("✅ Complete & cash received", key=f"done_{bid}", type="primary"):
                    if update_booking(bid, {"status": "completed", "final_amount": amount,
                                            "payment_status": "paid"}):
                        st.rerun()

    with st.expander(f"History ({len(history)})"):
        for r in history:
            st.write(f"{status_label(r['status'])} · {service_label(r)} · {fmt_time(r['scheduled_at'])}"
                     + (f" · ₹{float(r['final_amount']):.0f}" if r.get("final_amount") is not None else ""))

# ---------- Admin screens ----------
def set_verification(worker_id, value):
    """Ask the database to change verification. Only admins are allowed."""
    try:
        sb.rpc("admin_set_verification",
               {"p_worker": worker_id, "p_value": value}).execute()
        return True
    except Exception as e:
        st.error(f"Could not update: {e}")
        return False

def show_id_proof(path):
    """Show the private ID proof using a link that expires in 5 minutes."""
    try:
        res = sb.storage.from_("id-proofs").create_signed_url(path, 300)
        url = res.get("signedURL") or res.get("signedUrl")
        if path.lower().endswith(".pdf"):
            st.markdown(f"[📄 Open ID proof (PDF)]({url})")
        else:
            st.image(url, width=400)
    except Exception as e:
        st.error(f"Could not open the ID proof: {e}")


def admin_view():
    st.subheader("🛡️ Admin panel · Verify workers")
    if st.button("🔄 Refresh", key="refresh_admin"):
        st.rerun()

    try:
        services = sb.table("services").select("id,name_en,icon").execute().data
        svc = {s["id"]: f"{s['icon']} {s['name_en']}" for s in services}
        workers = (sb.table("workers")
                     .select("*, profiles(full_name), "
                             "worker_services(service_id,rate_type,rate_amount)")
                     .execute().data)
    except Exception as e:
        st.error(f"Could not load workers: {e}")
        return

    groups = {
        "pending": [w for w in workers if w["verification"] == "pending"],
        "verified": [w for w in workers if w["verification"] == "verified"],
        "rejected": [w for w in workers if w["verification"] == "rejected"],
    }
    tab_p, tab_v, tab_r = st.tabs([f"⏳ Pending ({len(groups['pending'])})",
                                   f"✅ Verified ({len(groups['verified'])})",
                                   f"❌ Rejected ({len(groups['rejected'])})"])

    for tab, key in ((tab_p, "pending"), (tab_v, "verified"), (tab_r, "rejected")):
        with tab:
            if not groups[key]:
                st.info("No workers here.")
            for w in groups[key]:
                name = (w.get("profiles") or {}).get("full_name", "Unknown")
                with st.container(border=True):
                    st.markdown(f"**{name}** · {w['experience_years'] or 0} yrs · "
                                f"travels up to {w['service_radius_km']} km")
                    st.write(w["bio"] or "")
                    for ws in w.get("worker_services") or []:
                        st.caption(f"{svc.get(ws['service_id'], '')} · "
                                   f"₹{float(ws['rate_amount']):.0f} ({ws['rate_type']})")

                    if w.get("id_proof_path") and st.checkbox("Show ID proof", key=f"idp_{w['id']}"):
                        show_id_proof(w["id_proof_path"])

                    a, b = st.columns(2)
                    if key in ("pending", "rejected"):
                        if a.button("✅ Approve", key=f"ap_{w['id']}", type="primary"):
                            if set_verification(w["id"], "verified"):
                                st.rerun()
                    if key == "pending":
                        if b.button("❌ Reject", key=f"rj_{w['id']}"):
                            if set_verification(w["id"], "rejected"):
                                st.rerun()
                    if key == "verified":
                        if a.button("⛔ Revoke", key=f"rv_{w['id']}"):
                            if set_verification(w["id"], "rejected"):
                                st.rerun()
  # ---------- Help assistant (RAG) ----------
@st.cache_resource
def load_kb():
    """Read the files in /kb, split into sections, and index them for searching."""
    chunks = []
    for f in sorted(Path("kb").glob("*.md")):
        for part in f.read_text(encoding="utf-8").split("\n\n"):
            part = part.strip()
            if len(part) > 40:
                chunks.append(part)
    if not chunks:
        return [], None, None
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vec.fit_transform(chunks)
    return chunks, vec, matrix


def retrieve(query, k=3):
    chunks, vec, matrix = load_kb()
    if not chunks:
        return []
    scores = cosine_similarity(vec.transform([query]), matrix)[0]
    top = scores.argsort()[::-1][:k]
    return [chunks[i] for i in top if scores[i] > 0.05]


@st.cache_resource
def get_groq():
    return Groq(api_key=st.secrets["GROQ_API_KEY"])


def ai_text(prompt, system=None):
    """Send one request to Groq and return the text reply."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    r = get_groq().chat.completions.create(
        model=st.secrets.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
        messages=messages, temperature=0.2)
    return r.choices[0].message.content.strip()


def ask_assistant(question):
    # 1) Turn the question (English or Malayalam) into a short English search query
    query = ai_text(
        question,
        system="Rewrite the user's question as a short English search query "
               "(max 12 words). Output only the query.")
    # 2) RETRIEVE the best matching paragraphs from the kb files
    docs = retrieve(query, k=3)
    if not docs:
        return "Sorry, I could not find this in our help guide. Please contact the LocalFix admin."
    # 3) GENERATE the answer from those paragraphs only
    system = (
        "You are the help assistant of LocalFix, a Kerala app that connects customers "
        "with local workers (plumber, electrician, carpenter, mechanic). "
        "Answer ONLY from the reference text below. If the answer is not there, say you "
        "are not sure and suggest contacting the LocalFix admin. For repair tips give only "
        "simple, safe steps, and always advise booking a professional for electrical, gas "
        "or serious problems. Reply in the same language the user wrote in (English or "
        "Malayalam). Keep the answer short.\n\nREFERENCE TEXT:\n" + "\n\n".join(docs))
    return ai_text(f"Question: {question}", system=system)


def help_view():
    st.subheader("💬 Help assistant")
    st.caption("Ask about bookings, payments or simple fixes, in English or മലയാളം. "
               "In an emergency, call a professional.")
    st.session_state.setdefault("chat", [])
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.write(m["content"])

    question = st.chat_input("Type your question")
    if question:
        with st.chat_message("user"):
            st.write(question)
        try:
            with st.spinner("Thinking..."):
                answer = ask_assistant(question)
        except Exception:
            # If the AI is unavailable, show the matching paragraphs instead
            found = retrieve(question, k=2)
            answer = "\n\n".join(found) if found else \
                "Sorry, the assistant is not available right now."
        with st.chat_message("assistant"):
            st.write(answer)
        st.session_state.chat += [{"role": "user", "content": question},
                                  {"role": "assistant", "content": answer}]                              
# =====================================================================
st.title("🔧 LocalFix")

# ---------- LOGIN / SIGN UP ----------
if st.session_state.profile is None:
    st.caption(t["tagline"])
    tab_in, tab_up = st.tabs([t["signin"], t["signup"]])

    with tab_in:
        email = st.text_input(t["email"], key="in_email")
        pw = st.text_input(t["password"], type="password", key="in_pw")
        if st.button(t["signin"], type="primary", disabled=not (email and pw)):
            try:
                res = sb.auth.sign_in_with_password({"email": email, "password": pw})
                st.session_state.profile = load_profile(res.user.id)
                st.rerun()
            except Exception as e:
                st.error(f"Could not sign in: {e}")

    with tab_up:
        role = st.radio("", ["customer", "worker"], format_func=lambda r: t[r], horizontal=True)
        name = st.text_input(t["name"], key="up_name")
        email2 = st.text_input(t["email"], key="up_email")
        pw2 = st.text_input(t["password"], type="password", key="up_pw")
        if st.button(t["signup"], type="primary",
                     disabled=not (name and email2 and len(pw2) >= 8)):
            try:
                res = sb.auth.sign_up({
                    "email": email2, "password": pw2,
                    "options": {"data": {"role": role, "full_name": name}},
                })
                if res.session is None:
                    st.warning("Account created, but email confirmation is still ON in Supabase. "
                               "Turn off 'Confirm email' and try again.")
                else:
                    st.session_state.profile = load_profile(res.user.id)
                    st.rerun()
            except Exception as e:
                st.error(f"Could not create account: {e}")
    st.stop()   # nothing below this line is shown to logged-out users

# ---------- LOGGED IN: show a screen based on role ----------
profile = st.session_state.profile
st.sidebar.write(f"👤 {profile['full_name']} ({profile['role']})")
if st.sidebar.button(t["signout"]):
    sb.auth.sign_out()
    st.session_state.clear()
    st.rerun()

page = st.sidebar.radio("Menu", ["🏠 Home", "💬 Help"])
if page == "💬 Help":
    help_view()
elif profile["role"] == "customer":
    customer_view()
elif profile["role"] == "worker":
    worker_view()
elif profile["role"] == "admin":
    admin_view()
