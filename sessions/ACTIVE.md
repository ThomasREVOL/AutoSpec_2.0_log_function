# Active sessions

Session names change every time a session is started or reloaded. Each session, when it starts, runs
`ListAgents` to learn its own name (the first line of the listing), then rewrites its own line below.
Each session edits only its own line. To find a peer, read its line here, then confirm with `ListAgents`.
A name that `ListAgents` does not list is stale: that session is closed.

| Role | Session name | Since |
|---|---|---|
| head | autospec-2-0-log-function-1e | 11 November |
| code | autospec-2-0-log-function-43 | 11 November |
| records | autospec-2-0-log-function-98 | 11 November |
