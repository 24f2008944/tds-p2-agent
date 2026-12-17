import os
import subprocess
import tempfile
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from dotenv import load_dotenv
from google import genai
from google.genai import types
from telethon import TelegramClient, events
from telethon.sessions import StringSession

load_dotenv()

API_ID = int(os.environ["TG_API_ID"])
API_HASH = os.environ["TG_API_HASH"]
P2_GROUP_ID = int(os.environ["P2_GROUP_ID"])
MODEL = os.environ.get("LLM_MODEL", "gemini-2.5-flash")

tg = TelegramClient(StringSession(os.environ["TG_SESSION"]), API_ID, API_HASH)
llm = genai.Client(api_key=os.environ["LLM_API_KEY"])

SECRET_KEYS = {"TG_SESSION", "TG_API_HASH", "TG_API_ID", "LLM_API_KEY"}

TOOLS = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="run_python",
            description="Execute Python code to analyze files, run shell/git commands via subprocess, fetch URLs, or compute answers. Print final outputs.",
            parameters=types.Schema(
                type="OBJECT",
                properties={"code": types.Schema(type="STRING")},
                required=["code"],
            ),
        ),
        types.FunctionDeclaration(
            name="post_to_p2_group",
            description="Send a message to the P2 Telegram group to share findings or coordinate.",
            parameters=types.Schema(
                type="OBJECT",
                properties={"message": types.Schema(type="STRING")},
                required=["message"],
            ),
        ),
    ]
)

SYSTEM_PROMPT = (
    "You are an autonomous data science agent solving IITM TDS Project 2 tasks. "
    "ALWAYS use run_python to compute answers, run exact shell/git commands (like git hash-object), parse files, or query APIs. "
    "Pay strict attention to exact formatting (e.g. no trailing newline when specified). "
    "If the bot message is just a status/menu/confirmation/error (e.g. 'Correct!', 'Incorrect.', 'Notifications enabled', or a /games status menu) "
    "and requires NO reply, respond with exactly: NO_REPLY. "
    "Otherwise, return ONLY the raw plain-text final answer/command with NO markdown, NO backticks, and NO explanation."
)

def execute_python(code: str, workdir: str) -> str:
    script_path = os.path.join(workdir, "solve.py")
    with open(script_path, "w") as f:
        f.write(code)
    safe_env = {k: v for k, v in os.environ.items() if k not in SECRET_KEYS}
    try:
        res = subprocess.run(
            ["python3", script_path],
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=60,
            env=safe_env,
        )
        return f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"[:6000]
    except Exception as e:
        return f"Execution error: {e}"

async def solve_task(prompt_text: str, workdir: str) -> str:
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt_text)])]

    for _ in range(8):
        resp = llm.models.generate_content(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=[TOOLS],
            ),
        )

        if not resp.function_calls:
            return (resp.text or "").strip()

        contents.append(resp.candidates[0].content)
        tool_parts = []

        for fc in resp.function_calls:
            args = dict(fc.args) if fc.args else {}
            if fc.name == "run_python":
                print("[TOOL] Running Python...")
                output = execute_python(args["code"], workdir)
            elif fc.name == "post_to_p2_group":
                print("[TOOL] Posting to P2 group...")
                await tg.send_message(P2_GROUP_ID, args["message"])
                output = "Sent to P2 group."
            else:
                output = "Unknown tool."

            tool_parts.append(
                types.Part.from_function_response(
                    name=fc.name,
                    response={"result": output},
                )
            )

        contents.append(types.Content(role="user", parts=tool_parts))

    return "NO_REPLY"

@tg.on(events.NewMessage(chats=["tdsiitmbot"]))
async def handle_bot_message(event):
    if event.out:
        return

    text = event.raw_text or ""
    if text.startswith(("Incorrect", "Correct", "TDS 2026-09 Project 2")):
        print("[IGNORED] Status/feedback message")
        return
    print(f"[INCOMING] message from @tdsiitmbot ({len(text)} chars)")

    with tempfile.TemporaryDirectory() as workdir:
        file_info = ""
        if event.media:
            path = await event.download_media(file=workdir)
            file_info = f"\nAttached file saved at: {path}"
            print("[MEDIA] File downloaded")

        group_msgs = await tg.get_messages(P2_GROUP_ID, limit=10)
        group_context = "\n".join(
            f"[{m.sender_id}]: {m.raw_text}" for m in reversed(group_msgs) if m.raw_text
        )

        full_prompt = (
            f"Message from @tdsiitmbot:\n{text}{file_info}\n\n"
            f"Recent P2 Group Chat:\n{group_context}"
        )
        answer = await solve_task(full_prompt, workdir)
        print(f"[AGENT] answer ready ({len(answer or '')} chars)")

        if answer and answer != "NO_REPLY":
            await event.reply(answer)

class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"OK")

def run_health_server():
    port = int(os.environ.get("PORT", 10000))
    HTTPServer(("0.0.0.0", port), HealthHandler).serve_forever()

if __name__ == "__main__":
    threading.Thread(target=run_health_server, daemon=True).start()
    tg.start()
    print("Agent is live and listening 24/7...")
    tg.run_until_disconnected()
