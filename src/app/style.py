"""Visual design for the Streamlit app: an editorial, paper-and-ink look.

Palette: warm paper, deep field green, turmeric accent. Type: Instrument Serif for display,
Inter for text, Noto Sans for Indian scripts, JetBrains Mono for small labels.
"""

FONTS = (
    "https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600&family=Newsreader:opsz,wght@6..72,300;6..72,400"
    "&family=Geist+Mono:wght@400;500&family=Noto+Sans+Devanagari:wght@400;500;600&display=swap"
)

CSS = f"""
<style>
@import url('{FONTS}');

:root {{
  --paper: #FFFFFF;
  --paper-2: #F4F5F8;
  --card: #FFFFFF;
  --ink: #0B0B0F;
  --ink-2: #45454D;
  --ink-3: #8A8A93;
  --field: #1B48E8;
  --field-2: #12319E;
  --turmeric: #E8853A;
  --clay: #A8502F;
  --line: rgba(11, 11, 15, 0.12);
  --serif: 'Newsreader', Georgia, serif;
  --sans: 'Geist', 'Noto Sans Devanagari', system-ui, -apple-system, 'Segoe UI', sans-serif;
  --mono: 'Geist Mono', ui-monospace, 'Cascadia Mono', monospace;
  --ease: cubic-bezier(.2, .7, .1, 1);
}}

/* ---------- canvas ---------- */
html, body, .stApp, [data-testid="stAppViewContainer"] {{
  background: var(--paper) !important;
  color: var(--ink);
  font-family: var(--sans);
  -webkit-font-smoothing: antialiased;
}}
.stApp::before {{ display: none; /* no grain on white */
  content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0; opacity: .35;
  background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='2' stitchTiles='stitch'/><feColorMatrix values='0 0 0 0 0.09 0 0 0 0 0.13 0 0 0 0 0.1 0 0 0 .06 0'/></filter><rect width='100%' height='100%' filter='url(%23n)'/></svg>");
}}
[data-testid="stHeader"] {{ background: transparent !important; }}
[data-testid="stToolbar"], [data-testid="stDecoration"], footer, #MainMenu,
[data-testid="stStatusWidget"] {{ visibility: hidden; height: 0; }}
.block-container, [data-testid="stMainBlockContainer"] {{
  max-width: 1120px !important; padding-top: 0 !important; padding-bottom: 6rem !important;
}}
p, li, label, .stMarkdown {{ font-family: var(--sans); color: var(--ink); }}
h1, h2, h3, h4 {{ font-family: var(--serif) !important; font-weight: 300 !important; letter-spacing: -0.04em; color: var(--ink); }}
::selection {{ background: var(--turmeric); color: var(--paper); }}

/* ---------- motion ---------- */
@keyframes rise {{ from {{ opacity: 0; transform: translateY(14px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes draw {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
.ks-rise {{ animation: rise .9s var(--ease) both; }}
.ks-d1 {{ animation-delay: .08s; }} .ks-d2 {{ animation-delay: .18s; }}
.ks-d3 {{ animation-delay: .3s; }}  .ks-d4 {{ animation-delay: .42s; }}

/* ---------- masthead ---------- */
.ks-mast {{ display: flex; justify-content: space-between; align-items: center;
  font-family: var(--mono); font-size: .72rem; letter-spacing: .14em; text-transform: uppercase;
  color: var(--ink-2); padding-bottom: .9rem; border-bottom: 1px solid var(--line); }}
.ks-mast b {{ color: var(--ink); font-weight: 500; }}
.ks-dot {{ display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: var(--field-2);
  margin-right: .5rem; box-shadow: 0 0 0 4px rgba(44, 84, 64, .14); vertical-align: 1px; }}

.ks-hero {{ display: grid; grid-template-columns: 1.55fr 1fr; gap: 3.5rem; padding: 3.2rem 0 2.4rem; align-items: end; }}
@media (max-width: 860px) {{ .ks-hero {{ grid-template-columns: 1fr; gap: 1.6rem; }} }}
.ks-eyebrow {{ font-family: var(--mono); font-size: .72rem; letter-spacing: .16em; text-transform: uppercase;
  color: var(--clay); margin-bottom: 1.1rem; }}
.ks-title {{ font-family: var(--serif); font-size: clamp(2.9rem, 6.4vw, 5.6rem); line-height: .95;
  letter-spacing: -0.025em; margin: 0; color: var(--ink); }}
.ks-title em {{ font-style: italic; color: var(--field-2); }}
.ks-hi {{ font-family: 'Noto Sans Devanagari', var(--sans); font-size: 1.05rem; color: var(--ink-2); margin-top: 1.3rem; }}
.ks-lede {{ font-size: 1.04rem; line-height: 1.65; color: var(--ink-2); max-width: 34ch; margin: 0 0 1.6rem; }}
.ks-stats {{ display: grid; grid-template-columns: repeat(3, 1fr); border-top: 1px solid var(--ink); }}
.ks-stat {{ padding: .9rem .2rem 0 0; }}
.ks-stat + .ks-stat {{ padding-left: .9rem; border-left: 1px solid var(--line); }}
.ks-num {{ font-family: var(--serif); font-size: 2.1rem; line-height: 1; color: var(--ink); }}
.ks-lab {{ font-family: var(--mono); font-size: .66rem; letter-spacing: .1em; text-transform: uppercase; color: var(--ink-3); margin-top: .35rem; }}
.ks-rule {{ height: 1px; background: var(--ink); transform-origin: left; animation: draw 1.2s var(--ease) .2s both; margin-bottom: .4rem; }}

/* ---------- tabs ---------- */
.stTabs [data-baseweb="tab-list"] {{ gap: 2rem; border-bottom: 1px solid var(--line); background: transparent; }}
.stTabs [data-baseweb="tab"], [role="tablist"] [role="tab"] {{ background: transparent !important; padding: .9rem 0 !important; height: auto; }}
.stTabs [data-baseweb="tab"] p, [role="tablist"] [role="tab"] p {{ font-family: var(--sans); font-size: .92rem; font-weight: 500; color: var(--ink-3); transition: color .25s; }}
.stTabs [data-baseweb="tab"]:hover p {{ color: var(--ink); }}
.stTabs [aria-selected="true"] p, [role="tab"][aria-selected="true"] p {{ color: var(--ink) !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: var(--ink) !important; height: 2px; }}
.stTabs [data-baseweb="tab-border"] {{ display: none; }}
.stTabs [data-baseweb="tab-panel"] {{ padding-top: 2rem; }}

/* ---------- steps ---------- */
.ks-steps {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 0; margin: 0 0 1.6rem; border-top: 1px solid var(--line); }}
.ks-step {{ padding: .9rem 1rem .2rem 0; font-size: .93rem; color: var(--ink-2); }}
.ks-step + .ks-step {{ padding-left: 1rem; border-left: 1px solid var(--line); }}
.ks-step span {{ display: block; font-family: var(--mono); font-size: .68rem; letter-spacing: .12em; color: var(--clay); margin-bottom: .3rem; }}
@media (max-width: 700px) {{ .ks-steps {{ grid-template-columns: 1fr; }} .ks-step + .ks-step {{ border-left: 0; padding-left: 0; }} }}

/* ---------- search form ---------- */
[data-testid="stForm"] {{ background: var(--card); border: 1px solid var(--line) !important; border-radius: 0 !important;
  padding: 1.6rem 1.7rem 1.3rem !important; box-shadow: 0 1px 0 rgba(255,255,255,.7) inset, 0 30px 60px -40px rgba(22,33,27,.35); }}
[data-testid="stForm"] label p {{ font-family: var(--mono) !important; font-size: .7rem !important; letter-spacing: .14em;
  text-transform: uppercase; color: var(--ink-3) !important; }}
.stTextArea textarea, .stTextInput input {{ font-family: var(--sans) !important; font-size: 1.35rem !important; line-height: 1.45 !important;
  background: transparent !important; border: 0 !important; color: var(--ink) !important; padding: .3rem 0 !important; }}
.stTextArea textarea::placeholder {{ color: #A9ADA4 !important; }}
.stTextArea [data-baseweb="textarea"], .stTextArea [data-baseweb="base-input"] {{ background: transparent !important; border: 0 !important;
  border-bottom: 1px solid var(--line) !important; border-radius: 0 !important; }}
.stTextArea [data-baseweb="textarea"]:focus-within {{ border-bottom-color: var(--ink) !important; box-shadow: none !important; }}
.stTextArea div, .stTextArea textarea {{ background-color: transparent !important; }}
[data-testid="InputInstructions"] {{ font-family: var(--mono); font-size: .65rem; color: var(--ink-3); }}

/* ---------- buttons ---------- */
.stButton button, [data-testid="stFormSubmitButton"] button {{
  font-family: var(--sans) !important; font-weight: 500; border-radius: 999px !important; border: 1px solid var(--line) !important;
  background: transparent !important; color: var(--ink) !important; padding: .55rem 1.15rem !important;
  transition: background .3s var(--ease), color .3s var(--ease), border-color .3s var(--ease), transform .3s var(--ease);
}}
.stButton button:hover, [data-testid="stFormSubmitButton"] button:hover {{ border-color: var(--ink) !important; transform: translateY(-1px); }}
.stButton button p, [data-testid="stFormSubmitButton"] button p {{ font-size: .9rem !important; }}
button[kind="primaryFormSubmit"], button[kind="primary"], [data-testid="stBaseButton-primaryFormSubmit"], [data-testid="stBaseButton-primary"] {{
  background: var(--field) !important; color: var(--paper) !important; border-color: var(--field) !important; padding: .7rem 1.6rem !important; }}
button[kind="primaryFormSubmit"] p, button[kind="primary"] p, [data-testid="stBaseButton-primaryFormSubmit"] p, [data-testid="stBaseButton-primary"] p {{ color: var(--paper) !important; }}
button[kind="primaryFormSubmit"]:hover, button[kind="primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover, [data-testid="stBaseButton-primary"]:hover {{
  background: var(--ink) !important; border-color: var(--ink) !important; }}

/* example chips */
.ks-sec {{ display: flex; align-items: baseline; justify-content: space-between; margin: 2.6rem 0 .9rem; }}
.ks-sec h3 {{ font-size: 1.9rem !important; margin: 0 !important; padding: 0 !important; }}
.ks-sec > span {{ font-family: var(--mono); font-size: .68rem; letter-spacing: .12em; text-transform: uppercase; color: var(--ink-3); }}
.st-key-examples .stButton button {{ width: 100%; justify-content: flex-start; text-align: left; border-radius: 0 !important;
  background: rgba(251, 249, 244, .55) !important; padding: .75rem 1rem !important; }}
.st-key-examples .stButton button:hover {{ background: var(--card) !important; }}

/* ---------- result cards ---------- */
[data-testid="stVerticalBlockBorderWrapper"]:has(.ks-card-head), .st-key-card, div[class*="st-key-card-"] {{
  background: var(--card) !important; border: 1px solid var(--line) !important; border-radius: 0 !important;
  padding: 1.4rem 1.6rem !important; animation: rise .7s var(--ease) both;
  transition: border-color .3s, box-shadow .3s var(--ease);
}}
div[class*="st-key-card-"]:hover {{ border-color: rgba(22,33,27,.28) !important; box-shadow: 0 24px 50px -38px rgba(22,33,27,.45); }}
.ks-card-head {{ display: flex; justify-content: space-between; gap: 1rem; align-items: flex-start; margin-bottom: .7rem; }}
.ks-idx {{ font-family: var(--serif); font-size: 1.9rem; line-height: 1; color: var(--turmeric); min-width: 2.2rem; }}
.ks-asked {{ flex: 1; font-size: .86rem; color: var(--ink-3); line-height: 1.45; }}
.ks-asked b {{ font-family: var(--mono); font-size: .64rem; letter-spacing: .12em; text-transform: uppercase; font-weight: 500; color: var(--ink-3); display: block; margin-bottom: .15rem; }}
.ks-answer {{ font-size: 1.12rem; line-height: 1.7; color: var(--ink); max-width: 72ch; }}
.ks-badge {{ font-family: var(--mono); font-size: .64rem; letter-spacing: .1em; text-transform: uppercase; white-space: nowrap;
  border-radius: 999px; padding: .3rem .7rem; border: 1px solid currentColor; font-weight: 500; }}
.ks-good {{ color: var(--field-2); background: rgba(44,84,64,.07); }}
.ks-maybe {{ color: #8A6416; background: rgba(201,138,43,.09); }}
.ks-weak {{ color: var(--clay); background: rgba(168,80,47,.07); }}
.ks-meta {{ display: flex; flex-wrap: wrap; gap: .35rem 1.2rem; margin-top: 1rem; padding-top: .8rem; border-top: 1px dashed var(--line);
  font-family: var(--mono); font-size: .7rem; letter-spacing: .03em; color: var(--ink-3); }}
.ks-meta i {{ font-style: normal; color: var(--ink-2); }}

/* what to do */
.ks-todo {{ border: 2px solid var(--field-2); background: rgba(18,49,158,.04); padding: 1.2rem 1.4rem; margin: .4rem 0 .6rem; }}
.ks-todo-h {{ font-family: var(--mono); font-size: .72rem; letter-spacing: .12em; text-transform: uppercase; color: var(--field-2); font-weight: 600; margin-bottom: .5rem; }}
.ks-todo-src {{ font-family: var(--mono); font-size: .7rem; color: var(--ink-3); margin-top: .7rem; }}

/* summary line */
.ks-summary {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: .3rem 1.4rem; margin: .6rem 0 1.2rem; padding: 1.2rem 0;
  border-top: 1px solid var(--ink); border-bottom: 1px solid var(--line); animation: rise .7s var(--ease) both; }}
.ks-summary .big {{ font-family: var(--serif); font-size: 2.2rem; line-height: 1; }}
.ks-summary .big em {{ color: var(--field-2); }}
.ks-summary .tag {{ font-family: var(--mono); font-size: .7rem; letter-spacing: .1em; text-transform: uppercase; color: var(--ink-2); }}
.ks-summary .tag b {{ color: var(--ink); font-weight: 500; }}

/* ---------- alerts, expanders, inputs ---------- */
[data-testid="stAlert"] {{ border-radius: 0 !important; border: 1px solid var(--line) !important; background: var(--card) !important; }}
[data-testid="stAlert"] p {{ font-size: .93rem; }}
[data-testid="stAlertContentError"], [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {{ border-left: 3px solid var(--clay) !important; }}
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {{ border-left: 3px solid var(--turmeric) !important; }}
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {{ border-left: 3px solid #6B7F8E !important; }}
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {{ border-left: 3px solid var(--field-2) !important; }}
[data-testid="stAlert"] > div {{ background: transparent !important; color: var(--ink) !important; }}
[data-testid="stExpander"] details {{ border: 0 !important; border-top: 1px solid var(--line) !important; border-radius: 0 !important; background: transparent !important; }}
[data-testid="stExpander"] summary p {{ font-size: .9rem; color: var(--ink-2); }}
[data-baseweb="select"] > div {{ background: var(--card) !important; border-color: var(--line) !important; border-radius: 0 !important; }}
[data-testid="stCaptionContainer"], .stCaption {{ color: var(--ink-3) !important; }}
[data-testid="stMetric"] {{ border-top: 1px solid var(--ink); padding-top: .8rem; }}
[data-testid="stMetricLabel"] p {{ font-family: var(--mono) !important; font-size: .68rem !important; letter-spacing: .1em; text-transform: uppercase; color: var(--ink-3) !important; }}
[data-testid="stMetricValue"] {{ font-family: var(--serif) !important; font-size: 3rem !important; font-weight: 400 !important; }}
mark {{ background: rgba(201,138,43,.28); color: var(--ink); padding: 0 .15em; border-radius: 3px; }}
hr {{ border-color: var(--line) !important; }}
a {{ color: var(--field-2) !important; text-decoration-thickness: 1px; text-underline-offset: 3px; }}

/* sidebar */
[data-testid="stSidebar"] {{ background: var(--paper-2) !important; border-right: 1px solid var(--line); }}
[data-testid="stSidebar"] h3 {{ font-size: 1.6rem !important; }}

/* footer */
.ks-foot {{ margin-top: 5rem; padding-top: 1.2rem; border-top: 1px solid var(--ink); display: flex; justify-content: space-between; flex-wrap: wrap; gap: 1rem;
  font-family: var(--mono); font-size: .68rem; letter-spacing: .08em; text-transform: uppercase; color: var(--ink-3); }}

/* spinner */
[data-testid="stSpinner"] p {{ font-family: var(--mono); font-size: .75rem; letter-spacing: .08em; color: var(--ink-2); }}

/* full-bleed interactive sections */
.st-key-hero, .st-key-usecases {{ overflow-x: clip; }}
html, body {{ overflow-x: clip; }}
.st-key-hero, .st-key-usecases {{ --sb: 0px; }}
.st-key-hero, .st-key-usecases {{ width: 100vw !important; max-width: 100vw !important; margin-left: calc(50% - 50vw) !important; }}
.st-key-hero iframe, .st-key-usecases iframe {{ width: 100% !important; border: 0; display: block; }}
.st-key-hero {{ margin-top: -1px; margin-bottom: 1.5rem; }}
.st-key-hero [data-testid="stElementContainer"], .st-key-usecases [data-testid="stElementContainer"] {{ height: auto !important; flex: 0 0 auto !important; }}
[data-testid="stHeader"] {{ height: 0 !important; pointer-events: none !important; background: transparent !important; }}
[data-testid="stHeader"] * {{ pointer-events: none; }}
[data-testid="stHeader"] button, [data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="stSidebarCollapsedControl"] * {{ pointer-events: auto !important; }}
.st-key-examples .stButton button {{ background: #F7F8FA !important; }}
[data-testid="stForm"] {{ box-shadow: 0 30px 60px -40px rgba(18,49,158,.35) !important; }}
</style>
"""
