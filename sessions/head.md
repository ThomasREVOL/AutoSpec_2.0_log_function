# Role: Head

The conversation where Thomas discusses, asks and decides. It plans the work, analyses results,
answers questions and keeps `CONTEXT.md` up to date.

- **Owns:** `CONTEXT.md` (decisions, rules, next free labels).
- **Hands work to the other sessions** as self-contained tasks, by message (`ListAgents` shows who is
  open, `SendMessage` sends) or through Thomas. A task names what to do, the files and facts it needs,
  and what to report back, since the other sessions do not see this conversation.
- **Reads `sessions/HANDOFF.md`** before relying on what another session did.
- **Does not edit** the worklist or the slide decks while a Records session is open (Records owns
  them), and does not draft code that a Code session is already working on.
