"""
Python AI Chatbot
=================
A general-purpose AI chatbot with user login, personalised welcome,
separate chat history for every user, and a terminal-style chat screen.

Run in the browser :  python app.py
Run in the terminal:  python app.py cli

Optional (for real AI answers on any topic):
    set ANTHROPIC_API_KEY=your_key_here        (Windows)
    export ANTHROPIC_API_KEY=your_key_here     (macOS / Linux)
Without a key, it answers general questions using Wikipedia (internet needed),
plus maths, date/time and a few built-in answers.
"""

import ast
import json
import operator
import os
import re
import sqlite3
import sys
import textwrap
import urllib.parse
import urllib.request
from datetime import datetime
from functools import wraps

from flask import (Flask, g, jsonify, redirect, render_template_string,
                   request, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATABASE = os.path.join(BASE_DIR, "chatbot.db")
MODEL = os.getenv("CHATBOT_MODEL", "claude-sonnet-5-5")
APP_TITLE = "PYTHON AI CHATBOT"
GOODBYE = "Thank you for using the chatbot!"
HISTORY_LIMIT = 10  # number of past messages sent to the AI for context

SYSTEM_PROMPT = (
    "You are a helpful, friendly AI assistant chatting with {name} in a "
    "plain-text terminal. Answer any topic clearly and accurately. "
    "Keep answers short (2 to 4 short sentences) unless more detail is "
    "requested. Use plain text only: no markdown, no asterisks, no "
    "headings. For lists, write one item per line as '1. item'."
)

app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "change-this-secret-key")


# --------------------------------------------------------------------------
# Database helpers
# --------------------------------------------------------------------------
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DATABASE)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_exc):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    with sqlite3.connect(DATABASE) as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                name          TEXT NOT NULL,
                email         TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS messages (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id    INTEGER NOT NULL,
                role       TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content    TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            );
            """
        )


# --------------------------------------------------------------------------
# AI engine
# --------------------------------------------------------------------------
OFFLINE_KNOWLEDGE = [
    (("hello", "hi", "hey", "good morning", "good evening"),
     "Hello! I am happy to help. Ask me anything."),
    (("how are you",),
     "I am doing great, thank you for asking! How can I help you?"),
    (("your name", "who are you"),
     "I am the Python AI Chatbot, here to answer your questions."),
    (("real-world", "real world", "applications of"),
     "1. AI chatbots\n2. Image generation\n3. Code generation"),
    (("generative ai",),
     "Generative AI is a type of artificial intelligence that creates new "
     "content such as text, images, audio and code."),
    (("thank you", "thanks"),
     "You are welcome! Ask me anything else."),
]

QUESTION_PREFIX = re.compile(
    r"^(what is|what are|what's|who is|who was|who are|tell me about|"
    r"explain|define|describe|meaning of|what do you mean by)\s+(a |an |the )?",
    re.IGNORECASE,
)


def _contains(text, phrase):
    return re.search(r"\b" + re.escape(phrase) + r"\b", text) is not None


def safe_math(expression):
    """Evaluate a simple arithmetic expression safely (no eval)."""
    operators = {
        ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv,
    }

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return operators[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = walk(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        raise ValueError("unsupported expression")

    return walk(ast.parse(expression, mode="eval"))


def math_answer(question):
    cleaned = re.sub(r"(?i)\b(what is|what's|calculate|solve|compute)\b", "", question)
    cleaned = cleaned.replace("x", "*").replace("^", "**").replace("=", "").replace("?", "").strip()
    if not re.fullmatch(r"[\d\s+\-*/().%]+", cleaned) or not re.search(r"\d", cleaned):
        return None
    try:
        result = safe_math(cleaned)
    except Exception:
        return None
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return f"The answer is {round(result, 6) if isinstance(result, float) else result}."


def time_answer(text):
    now = datetime.now()
    if _contains(text, "time"):
        return f"The current time is {now.strftime('%I:%M %p')}."
    if _contains(text, "date") or _contains(text, "today") or _contains(text, "day"):
        return f"Today is {now.strftime('%A, %d %B %Y')}."
    return None


def wikipedia_answer(question):
    """Free general-knowledge lookup (no API key needed, internet required)."""
    topic = QUESTION_PREFIX.sub("", question.strip().rstrip("?.! ")).strip()
    if not topic:
        return None
    headers = {"User-Agent": "PythonAIChatbot/1.0 (student project)"}

    def fetch(url):
        request_obj = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request_obj, timeout=6) as response:
            return json.loads(response.read().decode("utf-8"))

    try:
        search_url = ("https://en.wikipedia.org/w/api.php?action=query&list=search"
                      "&format=json&srlimit=1&srsearch=" + urllib.parse.quote(topic))
        hits = fetch(search_url)["query"]["search"]
        if not hits:
            return None
        title = hits[0]["title"]
        summary = fetch("https://en.wikipedia.org/api/rest_v1/page/summary/"
                        + urllib.parse.quote(title.replace(" ", "_")))
        extract = summary.get("extract", "").strip()
        if not extract:
            return None
        sentences = re.split(r"(?<=[.!?])\s+", extract)
        return " ".join(sentences[:3])
    except Exception:
        return None


def offline_reply(question):
    """Fallback used when no AI key is set: built-in answers, maths, time,
    then a Wikipedia lookup for general questions."""
    text = question.lower().strip()
    for keywords, answer in OFFLINE_KNOWLEDGE:
        if any(_contains(text, word) for word in keywords):
            return answer
    result = math_answer(question)
    if result:
        return result
    result = time_answer(text)
    if result:
        return result
    result = wikipedia_answer(question)
    if result:
        return result
    return ("Sorry, I could not find an answer to that. Please try "
            "rephrasing, or set ANTHROPIC_API_KEY for full AI answers.")


def get_ai_reply(history, user_name):
    """history: list of {'role': 'user'|'assistant', 'content': str}."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if api_key:
        try:
            import anthropic

            client = anthropic.Anthropic(api_key=api_key)
            response = client.messages.create(
                model=MODEL,
                max_tokens=500,
                system=SYSTEM_PROMPT.format(name=user_name),
                messages=history,
            )
            reply = "".join(
                block.text for block in response.content
                if getattr(block, "type", "") == "text"
            ).strip()
            if reply:
                return reply
        except Exception as exc:  # network error, invalid key, etc.
            print(f"[AI error] {exc}", file=sys.stderr)
            return "Sorry, I could not reach the AI service. Please try again."
    return offline_reply(history[-1]["content"])


# --------------------------------------------------------------------------
# Auth helpers
# --------------------------------------------------------------------------
def login_required(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapper


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.route("/")
def index():
    return redirect(url_for("chat" if "user_id" in session else "login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    error = None
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not name or not email or not password:
            error = "Please fill in all fields."
        elif len(password) < 6:
            error = "Password must be at least 6 characters."
        else:
            db = get_db()
            try:
                db.execute(
                    "INSERT INTO users (name, email, password_hash) "
                    "VALUES (?, ?, ?)",
                    (name, email, generate_password_hash(password)),
                )
                db.commit()
                return redirect(url_for("login", registered=1))
            except sqlite3.IntegrityError:
                error = "An account with this email already exists."
    return render_template_string(AUTH_PAGE, mode="register", error=error,
                                  notice=None, title=APP_TITLE)


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    notice = None
    if request.args.get("registered"):
        notice = "Account created. Please log in."
    if request.args.get("bye"):
        notice = GOODBYE
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = get_db().execute(
            "SELECT * FROM users WHERE email = ?", (email,)
        ).fetchone()
        if user and check_password_hash(user["password_hash"], password):
            session.clear()
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]
            return redirect(url_for("chat"))
        error = "Incorrect email or password."
    return render_template_string(AUTH_PAGE, mode="login", error=error,
                                  notice=notice, title=APP_TITLE)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login", bye=1))


@app.route("/chat")
@login_required
def chat():
    return render_template_string(CHAT_PAGE, account=session["user_name"],
                                  name=session.get("display_name"),
                                  title=APP_TITLE, goodbye=GOODBYE)


@app.route("/api/name", methods=["POST"])
@login_required
def api_name():
    payload = request.get_json(silent=True) or {}
    name = " ".join(str(payload.get("name", "")).split())[:40]
    if not name:
        return jsonify({"error": "Please enter your name."}), 400
    session["display_name"] = name
    return jsonify({"name": name})


@app.route("/api/history")
@login_required
def api_history():
    rows = get_db().execute(
        "SELECT role, content FROM messages WHERE user_id = ? ORDER BY id",
        (session["user_id"],),
    ).fetchall()
    return jsonify([dict(row) for row in rows])


@app.route("/api/chat", methods=["POST"])
@login_required
def api_chat():
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()
    if not message:
        return jsonify({"error": "Empty message."}), 400
    if not session.get("display_name"):
        return jsonify({"error": "Please enter your name first."}), 400

    if message.lower() == "exit":
        return jsonify({"reply": GOODBYE, "exit": True})

    db = get_db()
    user_id = session["user_id"]
    db.execute("INSERT INTO messages (user_id, role, content) VALUES (?, 'user', ?)",
               (user_id, message))
    db.commit()

    rows = db.execute(
        "SELECT role, content FROM messages WHERE user_id = ? "
        "ORDER BY id DESC LIMIT ?", (user_id, HISTORY_LIMIT),
    ).fetchall()
    history = [dict(r) for r in reversed(rows)]
    while history and history[0]["role"] != "user":
        history.pop(0)

    reply = get_ai_reply(history, session.get("display_name") or session["user_name"])
    db.execute("INSERT INTO messages (user_id, role, content) VALUES (?, 'assistant', ?)",
               (user_id, reply))
    db.commit()
    return jsonify({"reply": reply, "exit": False})


# --------------------------------------------------------------------------
# Terminal (CLI) mode: python app.py cli
# --------------------------------------------------------------------------
def run_cli():
    line = "=" * 40
    print(line)
    print(APP_TITLE.center(40).rstrip())
    print(line)
    name = input("\nEnter your name: ").strip() or "User"
    print(f"\nWelcome {name}!")
    print("Ask me anything. Type 'exit' to quit.\n")

    history = []
    while True:
        question = input(f"{name}: ").strip()
        if not question:
            continue
        if question.lower() == "exit":
            print(f"\n{GOODBYE}")
            break
        history.append({"role": "user", "content": question})
        reply = get_ai_reply(history[-HISTORY_LIMIT:], name)
        history.append({"role": "assistant", "content": reply})
        print("\nAI:")
        for paragraph in reply.splitlines():
            print(textwrap.fill(paragraph, width=40) if paragraph.strip() else "")
        print()


# --------------------------------------------------------------------------
# Page templates
# --------------------------------------------------------------------------
BASE_CSS = """
:root {
  --bg: #0b141c;
  --panel: #101c27;
  --line: #22384a;
  --text: #dbe5ee;
  --muted: #7f95a8;
  --accent: #5fd7a0;
  --error: #ff7b7b;
}
* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; }
body {
  background: var(--bg);
  color: var(--text);
  font-family: Consolas, "Cascadia Mono", "SF Mono", Menlo, monospace;
  font-size: 16px;
  line-height: 1.6;
}
a { color: var(--accent); }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
"""

AUTH_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ 'Create account' if mode == 'register' else 'Log in' }} | {{ title }}</title>
<style>
""" + BASE_CSS + """
body { display: flex; align-items: center; justify-content: center; padding: 24px; }
.card {
  width: 100%; max-width: 420px;
  background: var(--panel); border: 1px solid var(--line);
  border-radius: 6px; padding: 28px;
}
.rule { color: var(--muted); overflow: hidden; white-space: nowrap; }
h1 { font-size: 18px; text-align: center; margin: 4px 0; letter-spacing: 1px; }
.sub { text-align: center; color: var(--muted); margin: 0 0 22px; font-size: 14px; }
label { display: block; margin: 14px 0 4px; color: var(--muted); font-size: 14px; }
input {
  width: 100%; padding: 10px 12px;
  background: var(--bg); color: var(--text);
  border: 1px solid var(--line); border-radius: 4px;
  font: inherit;
}
input:focus { border-color: var(--accent); outline: none; }
button {
  width: 100%; margin-top: 22px; padding: 11px;
  background: var(--accent); color: #07261a;
  border: 0; border-radius: 4px; cursor: pointer;
  font: inherit; font-weight: 700;
}
button:hover { filter: brightness(1.08); }
.msg { margin: 0 0 14px; padding: 9px 12px; border-radius: 4px; font-size: 14px; }
.msg.error { border: 1px solid var(--error); color: var(--error); }
.msg.notice { border: 1px solid var(--accent); color: var(--accent); }
.switch { text-align: center; margin: 20px 0 0; font-size: 14px; color: var(--muted); }
</style>
</head>
<body>
<main class="card">
  <div class="rule">========================================</div>
  <h1>{{ title }}</h1>
  <div class="rule">========================================</div>
  <p class="sub">{{ 'Create your account' if mode == 'register' else 'Log in to start chatting' }}</p>

  {% if error %}<div class="msg error" role="alert">{{ error }}</div>{% endif %}
  {% if notice %}<div class="msg notice" role="status">{{ notice }}</div>{% endif %}

  <form method="post" autocomplete="on">
    {% if mode == 'register' %}
      <label for="name">Name</label>
      <input id="name" name="name" type="text" required autofocus>
    {% endif %}
    <label for="email">Email</label>
    <input id="email" name="email" type="email" required {{ '' if mode == 'register' else 'autofocus' }}>
    <label for="password">Password</label>
    <input id="password" name="password" type="password" minlength="6" required>
    <button type="submit">{{ 'Create account' if mode == 'register' else 'Log in' }}</button>
  </form>

  <p class="switch">
    {% if mode == 'register' %}
      Already have an account? <a href="{{ url_for('login') }}">Log in</a>
    {% else %}
      New here? <a href="{{ url_for('register') }}">Create an account</a>
    {% endif %}
  </p>
</main>
</body>
</html>
"""

CHAT_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title>
<style>
""" + BASE_CSS + """
body { display: flex; flex-direction: column; }
.topbar {
  display: flex; justify-content: space-between; align-items: center;
  padding: 10px 20px; border-bottom: 1px solid var(--line);
  background: var(--panel); font-size: 14px; color: var(--muted);
}
.topbar a {
  color: var(--text); text-decoration: none;
  border: 1px solid var(--line); border-radius: 4px; padding: 4px 12px;
}
.topbar a:hover { border-color: var(--accent); color: var(--accent); }
#screen { flex: 1; overflow-y: auto; padding: 22px 24px 12px; }
.inner { max-width: 760px; margin: 0 auto; }
.banner { color: var(--muted); white-space: pre; overflow-x: auto; }
.banner b { color: var(--text); font-weight: 400; }
.block { margin: 18px 0 0; white-space: pre-wrap; word-wrap: break-word; }
.who { color: var(--accent); }
.ai-label { color: var(--accent); }
.bye { color: var(--text); }
form.prompt {
  border-top: 1px solid var(--line); background: var(--panel); padding: 12px 24px;
}
.prompt .inner { display: flex; align-items: center; gap: 8px; }
.prompt label { color: var(--accent); white-space: nowrap; }
.prompt input {
  flex: 1; min-width: 0; background: transparent; color: var(--text);
  border: 0; font: inherit; padding: 6px 0;
}
.prompt input:focus { outline: none; }
.nameline { display: flex; align-items: center; gap: 8px; }
.nameline input { flex: 1; min-width: 0; background: transparent; color: var(--text); border: 0; font: inherit; padding: 0; }
.nameline input:focus { outline: none; }
form[hidden] { display: none; }
</style>
</head>
<body>
<div class="topbar">
  <span>Signed in as {{ account }}</span>
  <a href="{{ url_for('logout') }}">Logout</a>
</div>

<div id="screen" aria-live="polite">
  <div class="inner" id="log">
    <div class="banner">========================================
<b>            PYTHON AI CHATBOT</b>
========================================</div>
  </div>
</div>

<script>
let USER = {{ name|tojson }};
const GOODBYE = {{ goodbye|tojson }};
const log = document.getElementById("log");
const screen = document.getElementById("screen");

function addBlock(className, parts) {
  const div = document.createElement("div");
  div.className = "block " + className;
  parts.forEach(function (p) {
    const span = document.createElement("span");
    if (p.cls) span.className = p.cls;
    span.textContent = p.text;
    div.appendChild(span);
  });
  log.appendChild(div);
  screen.scrollTop = screen.scrollHeight;
  return div;
}

function addUser(text) {
  addBlock("user", [{ cls: "who", text: USER + ": " }, { text: text }]);
}

// Wrap long lines at about 40 characters to look like the terminal output.
function wrap(text, width) {
  return text.split("\\n").map(function (line) {
    const words = line.split(" ");
    const out = [];
    let current = "";
    words.forEach(function (w) {
      if ((current + " " + w).trim().length > width && current) {
        out.push(current);
        current = w;
      } else {
        current = (current + " " + w).trim();
      }
    });
    out.push(current);
    return out.join("\\n");
  }).join("\\n");
}

function addAI(text) {
  addBlock("ai", [{ cls: "ai-label", text: "AI:\\n" }, { text: wrap(text, 40) }]);
}

async function loadHistory() {
  try {
    const res = await fetch("/api/history");
    const items = await res.json();
    items.forEach(function (m) {
      if (m.role === "user") addUser(m.content); else addAI(m.content);
    });
  } catch (e) { /* history is optional */ }
}

// One inline prompt line, exactly like a terminal: "Label: [type here]".
function promptLine(labelText, maxLength, onSubmit) {
  const line = document.createElement("form");
  line.className = "block nameline";
  line.autocomplete = "off";
  const prompt = document.createElement("span");
  prompt.className = "who";
  prompt.textContent = labelText;
  const field = document.createElement("input");
  field.type = "text";
  field.maxLength = maxLength;
  field.setAttribute("aria-label", labelText);
  line.appendChild(prompt);
  line.appendChild(field);
  log.appendChild(line);
  screen.scrollTop = screen.scrollHeight;
  field.focus();
  line.addEventListener("submit", function (event) {
    event.preventDefault();
    const value = field.value.trim();
    if (value) onSubmit(value, field);
  });
}

// Step 1: "Enter your name:" appears at the top.
function askName() {
  promptLine("Enter your name:", 40, async function (value, field) {
    field.disabled = true;
    try {
      const res = await fetch("/api/name", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: value })
      });
      const data = await res.json();
      if (!res.ok) { field.disabled = false; field.focus(); return; }
      USER = data.name;
      field.replaceWith(document.createTextNode(USER));
      startChat();
    } catch (e) {
      field.disabled = false;
    }
  });
}

// Step 2: each question appears right after the previous answer.
function askQuestion() {
  promptLine(USER + ":", 1000, async function (text, field) {
    field.replaceWith(document.createTextNode(text));
    const pending = addBlock("ai", [{ cls: "ai-label", text: "AI:\\n" }, { text: "Thinking..." }]);
    const body = pending.lastChild;
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text })
      });
      const data = await res.json();
      if (data.exit) {
        pending.remove();
        addBlock("bye", [{ text: GOODBYE }]);
        setTimeout(function () { window.location.href = "/logout"; }, 1500);
        return;
      }
      body.textContent = wrap(data.reply || data.error || "No response.", 40);
    } catch (e) {
      body.textContent = "Connection problem. Please try again.";
    }
    askQuestion();
  });
}

function startChat() {
  addBlock("welcome", [{ text: "Welcome " + USER + "!\\nAsk me anything. Type 'exit' to quit." }]);
  loadHistory().then(askQuestion);
}

if (USER) { startChat(); } else { askName(); }
</script>
</body>
</html>
"""


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
if __name__ == "__main__":
    init_db()
    if len(sys.argv) > 1 and sys.argv[1].lower() == "cli":
        run_cli()
    else:
        print("Open http://127.0.0.1:5000 in your browser")
        app.run(host="127.0.0.1", port=5000, debug=False)