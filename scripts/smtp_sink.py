import asyncio, sys, time
from pathlib import Path
from aiosmtpd.controller import Controller
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
class H:
    async def handle_DATA(self, server, session, envelope):
        p = out / f"{int(time.time())}-{envelope.rcpt_tos[0]}.eml"; p.write_bytes(envelope.content); print("mail ->", p, flush=True); return "250 OK"
Controller(H(), hostname="127.0.0.1", port=1025).start(); print("sink up", flush=True)
asyncio.get_event_loop().run_forever()
