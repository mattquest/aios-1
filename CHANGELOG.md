# Changelog

## Unreleased

- End the turn on an interrupt: a cancelled or just-finished tool call, and the message whose answer was stopped, no longer start another model call.
- Tell the model where the user stopped it, so the stopped request isn't answered along with the next message. A message that arrived during the last reply now also stays ahead of anything sent after that reply.
- Close PR #1979 adversarial-review findings: strict called-object pooled-connection linting and verified issue pragmas, cross-process OAuth refresh arbitration/race adoption with bounded local locks, and advisory-lock-safe threaded workspace deletion without holding a pooled connection.
- Make production worker watchdog telemetry fail-open with reconnect/backoff and bounded query, stack, log, and forensic-file capture; correct workflow journal payloads and proxy task attribution; align dead-man session/workflow counters.
- Stop offering the model MCP tools the agent has switched off (`enabled: false`); every call to one was refused.
