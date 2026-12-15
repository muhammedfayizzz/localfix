import streamlit as st
from supabase import create_client

st.set_page_config(page_title="LocalFix", page_icon="🔧", layout="centered")

# ---------- Text in English / Malayalam ----------
TEXT = {
    "en": {
        "tagline": "Trusted local workers, near you",
        "customer": "I need a service", "worker": "I offer a service",
        "name": "Your name", "email": "Email", "password": "Password (min 8 characters)",
        "signin": "Sign in", "signup": "Create account",
        "signout": "Sign out", "services": "Choose a service",
        "workers_home": "Worker dashboard (coming next)",
        "admin_home": "Admin panel (coming later)",
    },
    "ml": {
        "tagline": "നിങ്ങളുടെ അടുത്തുള്ള വിശ്വസ്ത പണിക്കാർ",
        "customer": "എനിക്ക് സേവനം വേണം", "worker": "ഞാൻ സേവനം നൽകുന്നു",
        "name": "നിങ്ങളുടെ പേര്", "email": "ഇമെയിൽ", "password": "പാസ്‌വേഡ് (കുറഞ്ഞത് 8 അക്ഷരം)",
        "signin": "ലോഗിൻ", "signup": "അക്കൗണ്ട് ഉണ്ടാക്കുക",
        "signout": "പുറത്തുകടക്കുക", "services": "ഒരു സേവനം തിരഞ്ഞെടുക്കുക",
        "workers_home": "വർക്കർ ഡാഷ്ബോർഡ് (ഉടൻ)",
        "admin_home": "അഡ്മിൻ പാനൽ (പിന്നീട്)",
    },
}
lang = st.sidebar.radio("Language / ഭാഷ", ["en", "ml"],
                        format_func=lambda x: "English" if x == "en" else "മലയാളം")
t = TEXT[lang]

# ---------- Supabase client: one per user session (never shared between users) ----------
if "sb" not in st.session_state:
    st.session_state.sb = create_client(st.secrets["SUPABASE_URL"],
                                        st.secrets["SUPABASE_ANON_KEY"])
sb = st.session_state.sb
st.session_state.setdefault("profile", None)


def load_profile(user_id):
    """Read this user's row from the profiles table (created automatically at sign-up)."""
    return sb.table("profiles").select("*").eq("id", user_id).single().execute().data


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

if profile["role"] == "customer":
    st.subheader(t["services"])
    services = (sb.table("services").select("*").eq("is_active", True)
                  .order("sort_order").execute().data)
    if not services:
        st.info("No services found.")
    for s in services:
        label = f"{s['icon']} {s['name_ml'] if lang == 'ml' else s['name_en']}"
        if st.button(label, key=s["id"], use_container_width=True):
            st.session_state.selected_service = s["id"]
            st.success(f"Selected: {label}")   # next step: show nearby workers
elif profile["role"] == "worker":
    st.subheader(t["workers_home"])
else:
    st.subheader(t["admin_home"])
